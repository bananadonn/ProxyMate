from functools import lru_cache
from pathlib import Path

import joblib

from app import config


#Claude Recommendation: call load_model() once at startup in main.py (next to
# events.init_db()) so the first request doesn't pay the loading time, and log a warning
# when the file is missing instead of silently returning None.
@lru_cache(maxsize=1)
def load_model():
    path = Path(config.ML_MODEL_PATH)
    if not path.exists():
        return None
    return joblib.load(path)


def score(text: str) -> float | None:
    """Probability (0-1) that text is a prompt injection, or None if no model is loaded."""
    #Claude Recommendation: main.py passes the raw request body. For a real LLM API that's
    # JSON with roles, the system prompt and settings, not the plain prompt text the model
    # was trained on. Pull out the user's message (e.g. body["messages"][-1]["content"])
    # before scoring. The regex rules in detection.py have the same problem, less severely.

    #Claude Recommendation: returning None when there's no model means "fail open"
    # (requests are checked by the regex rules only). That's fine while developing; decide
    # whether it's what you want for a demo.
    model = load_model()
    if model is None:
        return None
    return float(model.predict_proba([text])[0][1])
