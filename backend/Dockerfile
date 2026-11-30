FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
USER user
ENV HOME=/home/user
# models build time pe download -> cold start fast
RUN python -c "import whisper; whisper.load_model('base.en', device='cpu'); \
from transformers import WavLMModel, AutoFeatureExtractor; \
WavLMModel.from_pretrained('microsoft/wavlm-base-plus'); AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus'); \
from sentence_transformers import SentenceTransformer; SentenceTransformer('all-mpnet-base-v2')"
COPY --chown=user . /app
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
