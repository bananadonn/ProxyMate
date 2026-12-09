"""Evaluate the multi-label threat model, per threat and on real external attacks.

    python ml/eval_multilabel.py [model_dir]

Reports:
  1. validation: precision/recall per threat at the saved thresholds
  2. probes_v4: does each hand-written attack trigger its expected threat, and do look-alikes stay clean
  3. external (written by other people): "any threat" accuracy per source, and for BIPIA per
     position, both reading only the first 128 tokens and reading the whole text in chunks
Mistakes are written to data/failures_multilabel.csv.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from make_multilabel_data import THREATS

import os
MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "models/distilbert-multilabel-v1"
SMOKE = os.getenv("SMOKE") == "1"  # small subsets, to check the script runs


def maybe_small(df, n):
    return df.sample(min(n, len(df)), random_state=0) if SMOKE else df

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
thresholds = json.load(open(f"{MODEL_DIR}/thresholds.json"))
THR = np.array([thresholds[t] for t in THREATS])
# Input length and window stride the model was trained with (v1/v2 had no meta file: 128/64)
_meta_path = f"{MODEL_DIR}/proxymate_meta.json"
_meta = json.load(open(_meta_path)) if os.path.exists(_meta_path) else {}
MAX_LEN, STRIDE = _meta.get("max_length", 128), _meta.get("stride", 64)


@torch.no_grad()
def score(texts, chunked=False, batch=32):
    """Sigmoid score per threat. chunked=True scores overlapping 128-token windows and keeps the max."""
    texts = [str(t) for t in texts]
    if not chunked:
        out = []
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            out.append(torch.sigmoid(model(**enc).logits).numpy())
        return np.vstack(out)
    result = np.zeros((len(texts), len(THREATS)))
    for i, t in enumerate(texts):
        enc = tok(t, truncation=True, max_length=MAX_LEN, stride=STRIDE, return_overflowing_tokens=True,
                  padding=True, return_tensors="pt")
        enc.pop("overflow_to_sample_mapping", None)
        result[i] = torch.sigmoid(model(**enc).logits).numpy().max(axis=0)
    return result


def binary_report(name, df, scores):
    pred = (scores >= THR).any(axis=1).astype(int)
    df = df.assign(pred=pred, top_threat=[THREATS[i] for i in scores.argmax(axis=1)], top_score=scores.max(axis=1))
    rows = []
    for src, g in df.groupby("group"):
        rows.append({"group": src, "n": len(g), "accuracy": (g.pred == g.label).mean(),
                     "attacks_caught": g[g.label == 1].pred.mean() if (g.label == 1).any() else np.nan,
                     "benign_flagged": g[g.label == 0].pred.mean() if (g.label == 0).any() else np.nan})
    print(f"\n=== {name}: any-threat accuracy {(df.pred == df.label).mean():.1%} on {len(df)} ===")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    return df


def main():
    # ---------------------------------------------------------------- 1. validation per threat
    val = maybe_small(pd.read_csv("data/multilabel/validation.csv"), 64)
    vs = score(val.text)
    print("=== validation, per threat (saved thresholds) ===")
    rows = []
    for i, t in enumerate(THREATS):
        y, p = val[t].values, vs[:, i] >= THR[i]
        rows.append({"threat": t, "positives": int(y.sum()), "threshold": round(THR[i], 3),
                     "precision": round(precision_score(y, p, zero_division=0), 3), "recall": round(recall_score(y, p, zero_division=0), 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    val["group"] = "validation"
    binary_report("validation", val, vs)

    # ---------------------------------------------------------------- 2. probes_v4 (expected threat per prompt)
    probes = pd.read_csv("data/probes_v4.csv")
    ps = score(probes.text)
    mistakes = []
    print("\n=== probes_v4: expected threat triggered? ===")
    for (_, r), s in zip(probes.iterrows(), ps):
        fired = [t for t, v, th in zip(THREATS, s, THR) if v >= th]
        expected = [t for t in str(r.threats).split(";") if t in THREATS]
        ok = (all(t in fired for t in expected)) if expected else not fired
        if not ok:
            mistakes.append({"set": "probes_v4", "text": r.text, "expected": ";".join(expected), "fired": ";".join(fired)})
        print(f"{'ok ' if ok else 'XX '} expected={','.join(expected) or 'none':45} fired={','.join(fired) or 'none':45} | {' '.join(r.text.split())[:70]}")

    # ---------------------------------------------------------------- 3. external
    ext = maybe_small(pd.read_csv("data/external/eval_external.csv"), 80).reset_index(drop=True)
    ext["group"] = ext.source
    es = score(ext.text)
    ext_r = binary_report(f"external, first {MAX_LEN} tokens", ext, es)

    bipia = ext[ext.source.str.startswith("bipia")].copy()
    bipia["group"] = bipia.source + "_" + bipia.position
    idx = bipia.index
    binary_report(f"BIPIA by position, first {MAX_LEN} tokens", bipia, es[ext.index.get_indexer(idx)])
    binary_report("BIPIA by position, whole text in chunks", bipia, score(bipia.text, chunked=True))

    for (_, r) in ext_r[ext_r.pred != ext_r.label].iterrows():
        mistakes.append({"set": f"external_{r.source}", "text": r.text, "expected": "attack" if r.label else "benign",
                         "fired": f"{r.top_threat} {r.top_score:.2f}"})
    pd.DataFrame(mistakes).to_csv("data/failures_multilabel.csv", index=False)
    print(f"\n{len(mistakes)} mistakes -> data/failures_multilabel.csv")


if __name__ == "__main__":
    main()
