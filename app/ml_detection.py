"""The ML threat model: one score (0-1) per threat for a piece of text.

Loads a fine-tuned transformer from config.ML_MODEL_PATH. A multi-label model scores each
threat it was trained on (instruction_override, prompt_extraction, jailbreak, obfuscation,
indirect_injection); a single-label model gives one "prompt_injection" score.

The model reads a fixed number of tokens at a time (128 for DistilBERT, 256 for DeBERTa, from
the model's proxymate_meta.json), so long text (a pasted document, an email) is scored in
overlapping windows and each threat keeps its highest score: an injection at the end of a long
document is still seen.
"""
import json
import logging
from functools import lru_cache
from pathlib import Path

from app import config

logger = logging.getLogger("proxymate")
DEFAULT_MAX_LEN, DEFAULT_STRIDE = 128, 64  # used when the model has no proxymate_meta.json (v1/v2)


@lru_cache(maxsize=1)
def load_model():
    """(tokenizer, model, threat names, multilabel?, thresholds, (window, stride)), or None if no model."""
    path = Path(config.ML_MODEL_PATH)
    if not (path / "config.json").exists():
        logger.warning("No ML model at %s: requests are checked by the leakage rules only", path)
        return None
    import torch  # imported here so the proxy starts without torch when no model is configured
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    multilabel = model.config.problem_type == "multi_label_classification"
    names = [model.config.id2label[i] for i in range(model.config.num_labels)] if multilabel else ["prompt_injection"]
    thresholds_file = path / "thresholds.json"
    thresholds = json.loads(thresholds_file.read_text()) if thresholds_file.exists() else {}
    meta_file = path / "proxymate_meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    window = (meta.get("max_length", DEFAULT_MAX_LEN), meta.get("stride", DEFAULT_STRIDE))
    logger.info("Loaded ML model %s (%s), %d-token windows", path, ", ".join(names), window[0])
    return tok, model, names, multilabel, thresholds, window


def model_thresholds() -> dict:
    loaded = load_model()
    return loaded[4] if loaded else {}


def score(text: str) -> dict[str, float] | None:
    """Highest score per threat across the text's token windows, or None if no model is loaded."""
    loaded = load_model()
    if loaded is None or not text.strip():
        return None if loaded is None else {}
    import torch

    tok, model, names, multilabel, _, (max_len, stride) = loaded
    enc = tok(text, truncation=True, max_length=max_len, stride=stride, return_overflowing_tokens=True,
              padding=True, return_tensors="pt")
    enc.pop("overflow_to_sample_mapping", None)
    with torch.no_grad():
        logits = model(**enc).logits
    if multilabel:
        probs = torch.sigmoid(logits).max(dim=0).values
        return {n: round(float(p), 4) for n, p in zip(names, probs)}
    probs = torch.softmax(logits, dim=-1)[:, 1].max()
    return {"prompt_injection": round(float(probs), 4)}
