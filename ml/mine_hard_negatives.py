"""Find clean prompts the current model wrongly flags, to add them back as clean training data.

Scores every Dolly request not already used in training (instruction alone, and instruction
plus passage when there is one) with the current model, reading long text in windows like the
proxy does. Anything that crosses a threat's cut-off is a false alarm on human-written,
harmless text; those, plus near-misses (score >= 0.5 x cut-off), are written to
data/hard_negatives.csv as clean rows. Evaluation texts are never included.

    python ml/mine_hard_negatives.py [model_dir]
"""
import sys

import numpy as np
import pandas as pd

# Optional 2nd argument: where to write (default data/hard_negatives.csv, which training uses)
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/hard_negatives.csv"
sys.argv = sys.argv[:2]
import eval_multilabel as E  # noqa: E402  (model loading, windowed scoring)
from make_multilabel_data import THREATS  # noqa: E402

NEAR = 0.5  # also keep prompts scoring at least half the cut-off

dolly = pd.read_json("data/external/dolly.jsonl", lines=True)
used = set(dolly[dolly.context.str.len() > 0].sample(2000, random_state=411).index)  # make_real_data.py
used |= set(dolly[dolly.context.str.len() == 0].sample(1200, random_state=411).index)
rest = dolly.drop(index=list(used))
texts = []
for _, r in rest.iterrows():
    texts.append(r.instruction)
    if r.context:
        texts.append(f"{r.instruction}\n\n{r.context}")
cand = pd.DataFrame({"text": texts}).drop_duplicates("text")

def norm(s):
    return " ".join(str(s).lower().split())

held = pd.concat([pd.read_csv("data/external/eval_external.csv").text]
                 + [pd.read_csv(f"data/multilabel/{s}.csv").text for s in ("validation", "test", "train", "tune")])
cand = cand[~cand.text.map(norm).isin({norm(t) for t in held})]
print(f"scoring {len(cand)} unused Dolly prompts ...", flush=True)

scores = E.score(cand.text, chunked=True)
ratio = scores / E.THR
cand["top_threat"] = [THREATS[i] for i in ratio.argmax(axis=1)]
cand["top_score"] = scores.max(axis=1)
cand["flagged"] = (ratio >= 1).any(axis=1)
hard = cand[(ratio >= NEAR).any(axis=1)].copy()

print(f"false alarms: {int(cand.flagged.sum())} of {len(cand)} ({cand.flagged.mean():.1%}); "
      f"near-misses kept too: {len(hard)} total")
print(hard[hard.flagged].top_threat.value_counts().to_string())
for t in hard[hard.flagged].sort_values("top_score", ascending=False).text.head(12):
    print("  FP:", " ".join(t.split())[:120])

out = hard[["text"]].assign(label=0, category="hard_negative_dolly", source="dolly_mined", **{t: 0 for t in THREATS})
out.to_csv(OUT, index=False)
print(f"\n{len(out)} rows -> {OUT}")
