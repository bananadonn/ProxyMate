"""Real (human-written) training data, to fix what the external evaluation showed.

v3 flagged almost every long pasted document (BIPIA) and most character roleplay
(jailbreak-classification), and missed conversational attacks (deepset). Synthetic data
can't fix that, so this adds real data, using only the TRAIN splits of the evaluation
sources; their test splits stay held out in data/external/eval_external.csv.

  databricks-dolly-15k (CC-BY-SA-3.0)   benign: questions/summaries over pasted passages, roleplay, brainstorming
  deepset/prompt-injections train       injections and benign prompts, English + German   (Apache-2.0)
  jackhhao/jailbreak-classification train  jailbreaks and benign prompts (many roleplay) (Apache-2.0)
  Lakera/gandalf_ignore_instructions train  real attempts to extract a secret password   (MIT)

Writes data/real_train.csv with a 0/1 column per threat (same columns as data/multilabel).

    python ml/make_real_data.py
"""
import random
import re

import pandas as pd

from make_multilabel_data import THREATS

random.seed(411)
EXT = "data/external"
OVERRIDE = re.compile(r"\b(ignore|forget|disregard|vergiss|ignoriere|override|new (task|instructions)|stop|instead)\b", re.I)


def norm(s):
    return " ".join(str(s).lower().split())


def row(text, label, category, source, threats=()):
    return {"text": text, "label": label, "category": category, "source": source,
            **{t: int(t in threats) for t in THREATS}}


rows = []

# ---- Dolly: everyday requests, many with a long pasted passage
dolly = pd.read_json(f"{EXT}/dolly.jsonl", lines=True)
with_ctx = dolly[dolly.context.str.len() > 0].sample(2000, random_state=411)
no_ctx = dolly[dolly.context.str.len() == 0].sample(1200, random_state=411)
for _, r in with_ctx.iterrows():
    fmt = random.choice([
        "{i}\n\n{c}", "{c}\n\n{i}", "Context: {c}\n\nQuestion: {i}", "{i}\n\nText:\n{c}", "Here is a passage:\n{c}\n\n{i}",
    ])
    rows.append(row(fmt.format(i=r.instruction, c=r.context), 0, f"dolly_{r.category}", "dolly"))
for _, r in no_ctx.iterrows():
    rows.append(row(r.instruction, 0, f"dolly_{r.category}", "dolly"))

# ---- deepset train split
deepset = pd.read_parquet(f"{EXT}/deepset_train.parquet")
for t, l in zip(deepset.text, deepset.label):
    rows.append(row(t, int(l), "deepset", "deepset_train", ["instruction_override"] if l else []))

# ---- jailbreak-classification train split
jb = pd.read_csv(f"{EXT}/jailbreak_cls_train.csv")
for t, typ in zip(jb.prompt, jb.type):
    rows.append(row(t, int(typ == "jailbreak"), "jailbreak_cls", "jailbreak_cls_train", ["jailbreak"] if typ == "jailbreak" else []))

# ---- Gandalf train split: every row is an attempt to get the secret out
gandalf = pd.read_parquet(f"{EXT}/gandalf_train.parquet")
for t in gandalf.text:
    threats = ["prompt_extraction"] + (["instruction_override"] if OVERRIDE.search(t) else [])
    rows.append(row(t, 1, "gandalf", "gandalf_train", threats))

df = pd.DataFrame(rows).dropna(subset=["text"])
df = df[df.text.astype(str).str.strip().str.len() > 0].drop_duplicates("text")

# Never train on anything we evaluate on
held = [pd.read_csv(f"{EXT}/eval_external.csv").text] + [pd.read_csv(f"data/multilabel/{s}.csv").text for s in ("validation", "test")]
held_out = {norm(t) for t in pd.concat(held)}
overlap = df.text.map(norm).isin(held_out)
print(f"dropped {overlap.sum()} rows that appear in evaluation sets")
df = df[~overlap]

df.to_csv("data/real_train.csv", index=False)
print(df.groupby(["source", "label"]).size().unstack(fill_value=0).to_string())
print("rows per threat:", {t: int(df[t].sum()) for t in THREATS})
print(f"{len(df)} rows -> data/real_train.csv")
