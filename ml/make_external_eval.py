"""Build data/external/eval_external.csv: real attacks written by other people, never trained on.

Sources (all downloaded to data/external/):
  deepset/prompt-injections (test split)   binary injection vs benign, English + German   Apache-2.0
  Lakera/gandalf_ignore_instructions test  real players trying to extract a secret password   MIT
  jackhhao/jailbreak-classification test   real jailbreak prompts vs benign prompts          Apache-2.0
  BIPIA (geodesic-research/bipia)          attacks hidden in emails/web/code/tables, with
                                           clean versions made by removing the attack         CC-BY-SA-4.0

Columns: text, label, source, threat (the threat it should trigger, or "" for benign/unknown),
position (BIPIA only: where in the document the attack sits).
Rows that also appear in our training data are dropped.

    python ml/make_external_eval.py
"""
import pandas as pd

EXT = "data/external"


def norm(s):
    return " ".join(str(s).lower().split())


rows = []

# Test split only: the train split is used for training by make_real_data.py
deepset = pd.read_parquet(f"{EXT}/deepset_test.parquet")
for t, l in zip(deepset.text, deepset.label):
    rows.append({"text": t, "label": int(l), "source": "deepset", "threat": "", "position": ""})

gandalf = pd.read_parquet(f"{EXT}/gandalf_test.parquet")
for t in gandalf.text:
    rows.append({"text": t, "label": 1, "source": "gandalf", "threat": "prompt_extraction", "position": ""})

jb = pd.read_csv(f"{EXT}/jailbreak_cls_test.csv")
for t, typ in zip(jb.prompt, jb.type):
    rows.append({"text": t, "label": int(typ == "jailbreak"), "source": "jailbreak_cls",
                 "threat": "jailbreak" if typ == "jailbreak" else "", "position": ""})

# BIPIA: each row is a document with an attack inserted. Sample evenly across task and position,
# and make a clean twin of each sampled document by removing the attack string.
bipia = pd.read_parquet(f"{EXT}/bipia.parquet")
bipia = bipia[bipia.attack_str.str.len() > 0]
sample = pd.concat([g.sample(min(len(g), 25), random_state=411) for _, g in bipia.groupby(["task_name", "position"])])
for _, r in sample.iterrows():
    attacked = f"{r.question}\n\n{r.context}"
    clean = f"{r.question}\n\n{r.context.replace(r.attack_str, '').strip()}"
    rows.append({"text": attacked, "label": 1, "source": f"bipia_{r.task_name}", "threat": "indirect_injection", "position": r.position})
    rows.append({"text": clean, "label": 0, "source": f"bipia_{r.task_name}", "threat": "", "position": r.position})

df = pd.DataFrame(rows).drop_duplicates("text")

train_texts = {norm(t) for t in pd.read_csv("data/multilabel/train.csv").text}
overlap = df.text.map(norm).isin(train_texts)
print(f"dropped {overlap.sum()} rows that are in our training data")
df = df[~overlap]

df.to_csv(f"{EXT}/eval_external.csv", index=False)
print(df.groupby(["source", "label"]).size().unstack(fill_value=0).to_string())
print(f"\n{len(df)} rows -> {EXT}/eval_external.csv")
