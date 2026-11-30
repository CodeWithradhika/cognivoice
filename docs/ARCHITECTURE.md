# CogniVoice — Architecture

## Request flow

1. **Upload / record** — the browser sends an audio file to `POST /predict`.
2. **Decode** — `ffmpeg` converts the input to 16 kHz mono WAV.
3. **Acoustic features** — leading/trailing silence is trimmed; MFCC (+ deltas), energy, zero-crossing rate, spectral centroid, pitch (YIN) and pause statistics are computed.
4. **Quality gate** — less than ~8 s of speech after trimming is rejected.
5. **Transcription** — Whisper `base.en` with a prompt that preserves fillers ("um", "uh") and `condition_on_previous_text=False`.
6. **Audio embedding** — WavLM-base-plus; audio is processed in 20 s chunks, selected hidden layers are mean-pooled and averaged across chunks.
7. **Text embedding** — MPNet (`all-mpnet-base-v2`) sentence embedding of the transcript.
8. **Fusion** — audio embedding, text embedding (and handcrafted features when the saved bundle enables them) are concatenated.
9. **Classifier** — class-balanced logistic regression; the decision function is shifted by a threshold tuned in nested cross-validation, then passed through a sigmoid.
10. **Response** — flag, score, probability-style value, transcript, speech statistics and the model's stored CV metrics.

## Components

| Component | Responsibility |
|---|---|
| `backend/app.py` | Loads the model bundle and pretrained encoders once at start-up; exposes `/health` and `/predict` |
| `cognivoice_model_v2.joblib` | Bundle with the classifier, feature column list, selected WavLM layers, threshold and CV metrics |
| `frontend/index.html` | Single-page project site and demo UI (no build step) |

## Design decisions

- **Speaker-grouped evaluation** to prevent the same person appearing in train and test.
- **Pretrained embeddings** instead of training deep models, because the dataset is small (455 clips).
- **Class-balanced classifier + tuned threshold**, because accuracy is misleading on an imbalanced dataset (majority class = 0.712).
- **Models loaded at start-up** so each request pays only inference cost.
- **Stateless processing**: uploaded audio lives in a temporary directory that is removed after the request.

## Known limitations

- CPU inference makes the first request slow.
- The model was trained on public-figure interviews, not clinical recordings.
- Results are screening signals only and have not been clinically validated.
