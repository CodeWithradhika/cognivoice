<div align="center">

# CogniVoice — Speech-Based Early Cognitive Screening

**A research prototype that listens to 20–90 seconds of natural speech and flags acoustic + linguistic patterns associated with cognitive decline.**

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Backend](https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white)
![Frontend](https://img.shields.io/badge/frontend-HTML%20%7C%20CSS%20%7C%20JS-F7DF1E?logo=javascript&logoColor=black)
![ASR](https://img.shields.io/badge/ASR-Whisper%20base.en-412991)
![Audio](https://img.shields.io/badge/audio-WavLM-6A6CF2)
![Text](https://img.shields.io/badge/text-MPNet-9B7BF7)
![ROC-AUC](https://img.shields.io/badge/nested%20CV%20ROC--AUC-0.715-12A574)
![License](https://img.shields.io/badge/license-MIT-yellow)

[Live Demo](https://cognivoice-frontend.vercel.app) · [Architecture](docs/ARCHITECTURE.md) · [Report an issue](../../issues)

</div>

> **Medical disclaimer:** CogniVoice is a student research prototype. It is **not a medical device**, does not provide a diagnosis, and must not be used to make healthcare decisions.

> **Note on the live demo:** the backend runs on the author's machine behind a temporary tunnel, so the demo works only while it is switched on.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Dataset & Method](#dataset--method)
- [Benchmark Results](#benchmark-results)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Deployment](#deployment)
- [Ethics & Limitations](#ethics--limitations)
- [Roadmap](#roadmap)
- [Author](#author)
- [License](#license)

---

## Overview

Subtle changes in cognition are often noticed late. Speech is a non-invasive, low-cost signal: pauses, pitch, and word choice can all be measured. CogniVoice investigates whether a short sample of free speech can support **earlier, more accessible follow-up** — as an additional lens, never a replacement for clinical assessment.

Given an audio clip, the system:

1. Transcribes it with **Whisper**, keeping fillers such as "um" and "uh".
2. Encodes how the voice sounds with **WavLM** embeddings plus handcrafted acoustic features.
3. Encodes what is said with an **MPNet** sentence embedding of the transcript.
4. **Fuses** both streams in a class-balanced logistic regression and applies a tuned threshold.
5. Returns a screening flag, a risk score, the transcript, and interpretable speech statistics.

## System Architecture

```mermaid
flowchart LR
    A[Browser: upload or record audio] --> B[FastAPI /predict]
    B --> C[ffmpeg: 16 kHz mono WAV]
    C --> D[Whisper base.en transcript]
    C --> E[WavLM embeddings + MFCC / pitch / pause features]
    D --> F[MPNet text embedding]
    E --> G[Feature fusion]
    F --> G
    G --> H[Class-balanced Logistic Regression + tuned threshold]
    H --> I[Flag + risk score + transcript + speech stats]
```

More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Dataset & Method

| Item | Value |
|---|---|
| Source | DementiaNet public-figure interview audio |
| Clips | 455 (resampled to 16 kHz mono) |
| Speakers | 215 (84 dementia · 131 no dementia) |
| Splits | Speaker-grouped (no speaker appears in both train and test) |
| Leakage check | 0 speakers overlap between classes |

> Dataset use must follow its licence and citation requirements. These are **not clinical recordings**.

## Benchmark Results

All scores are speaker-grouped cross-validation (mean ± std), **not** a frozen held-out test set.

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Acoustic handcrafted · SVM | 0.643 ± 0.050 | 0.394 ± 0.060 | 0.408 ± 0.095 | 0.740 ± 0.071 | 0.393 ± 0.060 | 0.625 ± 0.050 |
| Linguistic · TF-IDF + LR | 0.641 ± 0.032 | 0.329 ± 0.046 | 0.239 ± 0.058 | 0.805 ± 0.042 | 0.273 ± 0.052 | 0.549 ± 0.053 |
| WavLM audio embeddings | 0.685 ± 0.038 | 0.454 ± 0.094 | 0.473 ± 0.082 | 0.771 ± 0.040 | 0.459 ± 0.074 | 0.666 ± 0.076 |
| MPNet text embeddings | 0.664 ± 0.054 | 0.429 ± 0.086 | 0.507 ± 0.096 | 0.729 ± 0.046 | 0.460 ± 0.080 | 0.662 ± 0.074 |
| WavLM + MPNet fusion | 0.714 ± 0.055 | 0.504 ± 0.100 | 0.476 ± 0.101 | 0.812 ± 0.047 | 0.485 ± 0.090 | 0.705 ± 0.073 |
| **Deployed model · nested CV** | 0.668 | 0.449 | 0.679 | 0.664 | 0.541 | **0.715** |

- Rows 1–2: 5-fold CV. Rows 3–5: 3 seeds × 5 folds. Final row: nested CV (model, layers and threshold chosen inside the training folds).
- Majority-class accuracy is **0.712**, so accuracy alone is misleading. A random forest looks accurate only because it predicts "no dementia" almost always (recall 0.02).
- The deployed model trades some accuracy for **higher recall (0.68)**, which matters more for a screening aid.

## Key Features

- **Two-stream fusion:** acoustic (WavLM) and linguistic (MPNet) signals combined.
- **Filler-preserving transcription** with Whisper base.en.
- **Interpretable speech stats:** words per minute, pause rate, speech ratio, mean pitch.
- **Honest reporting:** the UI shows the model's cross-validated metrics next to every result.
- **Privacy by design:** audio is processed in a temporary directory and deleted; nothing is stored.
- **Browser demo:** upload a file or record directly from the microphone.

## Project Structure

```text
cognivoice/
├── backend/
│   ├── app.py                       # FastAPI service: /health, /predict
│   ├── requirements.txt
│   ├── Dockerfile
│   └── cognivoice_model_v2.joblib   # trained fusion model bundle
├── frontend/
│   └── index.html                   # single-page site + live demo
├── docs/
│   └── ARCHITECTURE.md
├── LICENSE
├── .gitignore
└── README.md
```

## Quick Start

### Prerequisites

- Python 3.11
- [ffmpeg](https://ffmpeg.org/) available on your `PATH` (`brew install ffmpeg` on macOS)

### Run the backend

```bash
cd backend
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --port 8000
```

The first start downloads the Whisper, WavLM and MPNet weights. Check it with:

```bash
curl http://localhost:8000/health
# {"ok":true,"device":"cpu"}
```

### Run the frontend

```bash
cd frontend
python3 -m http.server 5500
```

Open <http://localhost:5500>. On `localhost` the page automatically talks to `http://localhost:8000`.

## API Reference

### `GET /health`

Returns `{"ok": true, "device": "cpu"}`.

### `POST /predict`

`multipart/form-data` with an audio `file` (wav, mp3, m4a, webm). At least ~10 seconds of speech is required.

```bash
curl -X POST http://localhost:8000/predict -F "file=@sample.wav"
```

Response shape:

```json
{
  "score": -3.2,
  "probability": 0.039,
  "flag": "lower",
  "transcript": "...",
  "stats": {
    "duration_s": 21.0,
    "words_per_min": 142.9,
    "pause_rate_per_s": 0.381,
    "speech_ratio": 0.744,
    "mean_pitch_hz": 174.8
  },
  "cv_metrics": { "ROC-AUC": 0.715, "Recall": 0.679, "Specificity": 0.664 }
}
```

`flag` is `"higher"` or `"lower"`. The score is class-balanced and **is not a diagnostic probability**. (Values above are illustrative.)

## Deployment

| Part | Where | Notes |
|---|---|---|
| Frontend | Vercel (root directory `frontend`) | Static page, no build step |
| Backend | Local machine or any Docker host | Heavy models (PyTorch, Whisper, WavLM); a `Dockerfile` is included |

Set `BACKEND_URL` in `frontend/index.html` to the public HTTPS URL of the backend (for example, a Cloudflare Tunnel URL). CORS is enabled on the API.

## Ethics & Limitations

- **Screening, never diagnosis.** Any output must be interpreted by qualified professionals alongside a full clinical assessment.
- **Weak signal.** ROC-AUC ≈ 0.71 on 215 speakers from public-figure interviews; topic and recording quality may confound results.
- **Bias is unmeasured.** Accent, language, age, device and background noise can change model behaviour. Subgroups are not yet evaluated.
- **Not clinically validated.** No frozen external test set has been run yet.
- **Privacy.** Audio is deleted after analysis. A real study would need consent and explicit retention controls.

## Roadmap

- [x] Feature foundation: acoustic and linguistic feature extraction
- [x] Baseline training with speaker-aware splits
- [x] Multimodal fusion with a tuned threshold
- [ ] Held-out evaluation on a frozen external test set
- [ ] Subgroup analysis and consented longitudinal research

## Author

**Radhika Khatri** — B.Tech, AI in Healthcare.

## License

Released under the [MIT License](LICENSE).
