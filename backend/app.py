"""CogniVoice backend (FastAPI). Run: uvicorn app:app --port 8000"""
import os, subprocess, tempfile, warnings
import numpy as np, joblib, librosa, torch, whisper
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from transformers import AutoFeatureExtractor, WavLMModel
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(HERE, "cognivoice_model_v2.joblib"))
SR = 16000
DEV = "cuda" if torch.cuda.is_available() else "cpu"

bundle = joblib.load(MODEL_PATH)
clf, AC_COLS, CV = bundle["model"], bundle["ac_cols"], bundle["cv_metrics"]
LAYERS = bundle.get("layers", [6, 12])
THR = float(bundle.get("threshold", 0.0))
USE_AC = bundle.get("use_ac", True)

asr = whisper.load_model("base.en", device=DEV)
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
wm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(DEV).eval()
if DEV == "cuda":
    wm = wm.half()
txt_enc = SentenceTransformer("all-mpnet-base-v2", device=DEV)
PROMPT = "Umm, let me think, like, hmm... Okay, so, uh, here's what I'm, you know, thinking."

app = FastAPI(title="CogniVoice")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def to_wav16k(src, dst):
    r = subprocess.run(["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", str(SR), dst],
                       capture_output=True)
    if r.returncode != 0:
        raise HTTPException(400, "Audio decode failed (ffmpeg). Try wav/mp3/m4a.")


def acoustic(path):  # identical to training-time extraction
    y, sr = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    dur = len(y) / sr
    f = {"dur_trim": dur}
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    d1 = librosa.feature.delta(mfcc)
    for i in range(20):
        f[f"mfcc{i}_mean"] = mfcc[i].mean(); f[f"mfcc{i}_std"] = mfcc[i].std()
        f[f"dmfcc{i}_mean"] = d1[i].mean();  f[f"dmfcc{i}_std"] = d1[i].std()
    hop, frame = 256, 1024
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame, hop_length=hop)[0]
    cen = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    f.update(rms_mean=rms.mean(), rms_std=rms.std(), zcr_mean=zcr.mean(),
             cent_mean=cen.mean(), cent_std=cen.std())
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr, frame_length=frame, hop_length=hop)
    n = min(len(f0), len(rms))
    voiced = rms[:n] > 0.1 * rms.max()
    f0v = f0[:n][voiced]
    if len(f0v) > 10:
        f.update(f0_mean=f0v.mean(), f0_std=f0v.std(),
                 f0_range=np.percentile(f0v, 95) - np.percentile(f0v, 5))
    else:
        f.update(f0_mean=np.nan, f0_std=np.nan, f0_range=np.nan)
    f["voiced_ratio"] = voiced.mean()
    iv = librosa.effects.split(y, top_db=30, frame_length=frame, hop_length=hop)
    seg = (iv[:, 1] - iv[:, 0]) / sr
    gaps = (iv[1:, 0] - iv[:-1, 1]) / sr if len(iv) > 1 else np.array([])
    p = gaps[gaps > 0.25]
    f.update(speech_ratio=seg.sum() / dur, segs_per_sec=len(iv) / dur,
             pause_count=len(p), pause_rate=len(p) / dur,
             pause_mean=p.mean() if len(p) else 0, pause_max=p.max() if len(p) else 0,
             pause_ratio=p.sum() / dur, long_pause_count=(gaps > 0.5).sum())
    return f, y


def wavlm_emb(y, chunk=20):
    outs = []
    for s in range(0, len(y), chunk * SR):
        seg = y[s:s + chunk * SR]
        if len(seg) < 2 * SR:
            continue
        inp = fe(seg, sampling_rate=SR, return_tensors="pt").input_values.to(DEV)
        if DEV == "cuda":
            inp = inp.half()
        with torch.no_grad():
            hs = wm(inp, output_hidden_states=True).hidden_states
        outs.append(torch.stack([hs[i] for i in LAYERS]).float().mean(dim=2).reshape(-1).cpu().numpy())
    if not outs:
        raise HTTPException(400, "Audio too short. Please give at least ~10 seconds of speech.")
    return np.mean(outs, 0)


@app.get("/")
def index():
    p = os.path.join(HERE, "index.html")
    return FileResponse(p) if os.path.exists(p) else {"service": "CogniVoice API", "predict": "POST /predict"}


@app.get("/health")
def health():
    return {"ok": True, "device": DEV}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in" + os.path.splitext(file.filename or "a.webm")[1])
        with open(src, "wb") as fh:
            fh.write(await file.read())
        wav = os.path.join(td, "x.wav")
        to_wav16k(src, wav)
        feats, y = acoustic(wav)
        if feats["dur_trim"] < 8:
            raise HTTPException(400, "Need at least ~10 seconds of speech for a meaningful result.")
        y = y[: 180 * SR]
        text = asr.transcribe(wav, language="en", fp16=(DEV == "cuda"),
                              initial_prompt=PROMPT, condition_on_previous_text=False)["text"].strip()
        a = np.array([feats.get(c, np.nan) for c in AC_COLS], dtype=float)
        parts = [wavlm_emb(y), txt_enc.encode([text])[0]] + ([a] if USE_AC else [])
        X = np.hstack(parts).reshape(1, -1)
        score = float(clf.decision_function(X)[0]) - THR   # threshold-shifted score
        prob = float(1 / (1 + np.exp(-score)))
        words = max(len(text.split()), 1)
        return {
            "score": round(score, 3),
            "probability": round(prob, 3),
            "flag": "higher" if score > 0 else "lower",
            "transcript": text,
            "stats": {
                "duration_s": round(feats["dur_trim"], 1),
                "words_per_min": round(words / feats["dur_trim"] * 60, 1),
                "pause_rate_per_s": round(float(feats["pause_rate"]), 3),
                "speech_ratio": round(float(feats["speech_ratio"]), 3),
                "mean_pitch_hz": None if np.isnan(feats["f0_mean"]) else round(float(feats["f0_mean"]), 1),
            },
            "cv_metrics": {k: round(float(v), 3) for k, v in CV.items()},
        }
