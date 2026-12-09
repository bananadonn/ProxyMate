import os
from pathlib import Path

from dotenv import load_dotenv

# Secrets live in ProxyMate/.env (git-ignored). Real environment variables win over it.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Which LLM the proxy forwards allowed prompts to: "ollama" (local) or "azure"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
# LLM replies can take a while, especially on CPU
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
# On Azure the `model` parameter is the deployment name, not the model name
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "")

DB_PATH = os.getenv("DB_PATH", "proxymate.db")

# API keys for apps calling the proxy, "app-name:key,other-app:key2". Apps send them the way the
# OpenAI SDK does (Authorization: Bearer <key>), and the app name is logged with every event.
# Empty = no authentication (local development only).
PROXY_API_KEYS = {
    key.strip(): name.strip()
    for name, _, key in (entry.partition(":") for entry in os.getenv("PROXY_API_KEYS", "").split(","))
    if key.strip()
}

# Store full request/response text in the events table (handy for development;
# turn off when prompts may contain sensitive data).
LOG_CONTENT = os.getenv("LOG_CONTENT", "1") == "1"
LOG_CONTENT_MAX_CHARS = int(os.getenv("LOG_CONTENT_MAX_CHARS", "20000"))

# Fine-tuned multi-label threat model (a folder from train_multilabel.py, loaded by app/ml_detection.py).
# Score cut-offs per threat live in policy.json "ml", not here.
ML_MODEL_PATH = os.getenv("ML_MODEL_PATH") or str(
    Path(__file__).resolve().parent.parent / "models" / "deberta-multilabel-v3"
)
