# ProxyMate: OpenAI-compatible security proxy with a built-in threat model.
# One self-contained image: the app, the dashboard and the DeBERTa threat model.
#
#   docker build -t proxymate .
#   docker run -p 8000:8000 --env-file .env proxymate
#
# Configuration comes from environment variables (see app/config.py), e.g. LLM_PROVIDER=azure,
# AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_NO_ADVISORY_WARNINGS=1

WORKDIR /srv

# CPU-only PyTorch first (the default wheel bundles ~2 GB of CUDA libraries the proxy doesn't use)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt sentencepiece protobuf

COPY app/ app/
COPY static/ static/
COPY policy.json .
COPY models/deberta-multilabel-v3/ models/deberta-multilabel-v3/

# Event log lives in the container (reset on restart, fine for demos)
ENV ML_MODEL_PATH=/srv/models/deberta-multilabel-v3 \
    DB_PATH=/tmp/proxymate.db

RUN useradd --create-home proxymate && chown -R proxymate /srv
USER proxymate

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
