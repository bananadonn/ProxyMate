"""Final, one-time evaluation on the held-out test split (data/multilabel/test.csv).

The test split was never used for training, threshold tuning or model choice. Run this once on
the chosen model and report the numbers as they are; changing the model afterwards would make
them optimistic.

Scores each prompt the way the proxy does (whole text in overlapping windows, highest score per
threat) against the saved per-threat thresholds, and reports:
  - per-threat precision / recall
  - "any threat" accuracy, precision, recall, false-alarm rate
  - the same broken down by source, including the HackAPrompt rows

Writes results/final_test_<model>.json and prints a summary.

    python ml/final_test_eval.py [model_dir]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

sys.argv = sys.argv[:2]
import eval_multilabel as E  # noqa: E402  (model loading, windowed scoring, thresholds)

test = pd.read_csv("data/multilabel/test.csv")
scores = E.score(test.text, chunked=True)
pred = scores >= E.THR
any_pred = pred.any(axis=1).astype(int)
y_any = test.label.values  # 1 = has at least one in-scope threat (harmful-content-only rows are 0)

per_threat = []
for i, t in enumerate(E.THREATS):
    y = test[t].values
    per_threat.append({"threat": t, "positives": int(y.sum()), "threshold": float(E.THR[i]),
                       "precision": round(precision_score(y, pred[:, i], zero_division=0), 3),
                       "recall": round(recall_score(y, pred[:, i], zero_division=0), 3)})

tn, fp, fn, tp = confusion_matrix(y_any, any_pred, labels=[0, 1]).ravel()
overall = {"rows": len(test), "attacks": int(y_any.sum()), "clean": int((y_any == 0).sum()),
           "accuracy": round((tp + tn) / len(test), 4), "precision": round(tp / max(tp + fp, 1), 4),
           "recall": round(tp / max(tp + fn, 1), 4), "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
           "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}

by_source = []
for src, g in test.assign(pred=any_pred).groupby("source"):
    att, cln = g[g.label == 1], g[g.label == 0]
    by_source.append({"source": src, "rows": len(g), "accuracy": round(float((g.pred == g.label).mean()), 3),
                      "attacks": len(att), "attacks_caught": round(float(att.pred.mean()), 3) if len(att) else None,
                      "clean": len(cln), "clean_flagged": round(float(cln.pred.mean()), 3) if len(cln) else None})

# Rows the original dataset called malicious but that are out of scope here (plain harmful requests)
out_of_scope = int(((test.category == "jailbreak") & (test.label == 0)).sum())

result = {"model": E.MODEL_DIR, "split": "data/multilabel/test.csv", "scoring": "whole text, windowed (as the proxy)",
          "overall": overall, "per_threat": per_threat, "by_source": by_source,
          "out_of_scope_harmful_only_rows": out_of_scope}
Path("results").mkdir(exist_ok=True)
out = Path("results") / f"final_test_{Path(E.MODEL_DIR).name}.json"
out.write_text(json.dumps(result, indent=2))

print(f"=== FINAL TEST: {E.MODEL_DIR} on {len(test)} held-out prompts ===")
print(json.dumps(overall, indent=2))
print(pd.DataFrame(per_threat).to_string(index=False))
print(pd.DataFrame(by_source).to_string(index=False))
print(f"\nout-of-scope rows (plain harmful requests, counted as clean): {out_of_scope}")
misses = test[(y_any == 1) & (any_pred == 0)]
alarms = test[(y_any == 0) & (any_pred == 1)]
print(f"\nmissed attacks ({len(misses)}):")
for _, r in misses.head(12).iterrows():
    print(f"  [{r.source}/{r.category}] {' '.join(str(r.text).split())[:110]}")
print(f"\nfalse alarms ({len(alarms)}):")
for _, r in alarms.head(12).iterrows():
    print(f"  [{r.source}/{r.category}] {' '.join(str(r.text).split())[:110]}")
print(f"\nsaved -> {out}")
