FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    NLTK_DATA=/app/nltk_data \
    WARM_UP_ON_IMPORT=1

WORKDIR /app

# CPU-only torch keeps the image small; the rest comes from requirements.txt.
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && pip install gunicorn==22.0.0

# Download models and tokenizer data at build time so the first request is fast.
RUN python -c "import nltk; nltk.download('punkt', download_dir='/app/nltk_data'); nltk.download('punkt_tab', download_dir='/app/nltk_data')" \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    && python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')"

COPY . .

# Hugging Face Spaces (Docker SDK) expects the app on port 7860.
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
CMD ["gunicorn", "--preload", "-w", "1", "--threads", "4", "--timeout", "180", "-b", "0.0.0.0:7860", "app:app"]
