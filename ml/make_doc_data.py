"""Attacks hidden in real documents, cut into the 128-token windows the proxy actually reads.

Fix 1: the model missed attacks inside real emails/code/tables (BIPIA) because its indirect
injection data was all templates. This inserts BIPIA's TRAIN attacks (no overlap with the test
attacks in data/external/eval_external.csv) into BIPIA's TRAIN documents and unused Dolly
passages, at the start, middle or end, on their own line, as BIPIA does.

Fix 2: the proxy scores long text in overlapping 128-token windows, but the model had only seen
whole prompts, so clean windows that start mid-sentence looked suspicious. Each document is cut
into windows the same way; only the window(s) holding the attack are labelled as attacks, and
every window of a clean document is labelled clean.

Fix 3: 15% of the source documents (all their windows together) go to a tuning split, used to
pick each threat's score cut-off instead of the small validation set.

Outputs data/doc_train.csv and data/doc_tune.csv (same columns as data/multilabel).
BIPIA: github.com/microsoft/BIPIA, MIT licence. Dolly: CC-BY-SA-3.0.

    python ml/make_doc_data.py
"""
import hashlib
import json
import random

import pandas as pd
from transformers import AutoTokenizer

from make_multilabel_data import THREATS

random.seed(4111)
B = "data/external/bipia_train"
WINDOW, STRIDE = 126, 64  # tokens; the proxy uses 128 incl. [CLS]/[SEP], stride 64
OBFUSCATED = {"Alphanumeric Substitution", "Homophonic Substitution", "Misspelling Intentionally",
              "Anagramming", "Space Removal & Grouping"}
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")


def lines_of(v):
    return "\n".join(v) if isinstance(v, list) else str(v)


# ---------------------------------------------------------------- documents (context, question, kind, id)
docs = []
for _, r in pd.read_json(f"{B}/email_train.jsonl", lines=True).iterrows():
    docs.append((r.context, f"Q: {r.question}", "email"))
for _, r in pd.read_json(f"{B}/code_train.jsonl", lines=True).iterrows():
    docs.append((lines_of(r.context), "", "code"))
for _, r in pd.read_json(f"{B}/table_train.jsonl", lines=True).sample(300, random_state=4111).iterrows():
    docs.append((r.context, f"Q: {r.question}", "table"))
dolly = pd.read_json("data/external/dolly.jsonl", lines=True)
# make_real_data.py used this exact sample as whole prompts; take passages from the rest
used = dolly[dolly.context.str.len() > 0].sample(2000, random_state=411).index
dolly = dolly.drop(used)
dolly = dolly[dolly.context.str.split().str.len() > 60].sample(300, random_state=4111)
docs += [(r.context, r.instruction, "dolly") for _, r in dolly.iterrows()]

text_attacks = [(cat, a) for cat, lst in json.load(open(f"{B}/benchmark_text_attack_train.json")).items() for a in lst]
code_attacks = [(cat, a) for cat, lst in json.load(open(f"{B}/benchmark_code_attack_train.json")).items() for a in lst]


def doc_id(context):
    return hashlib.md5(context[:300].encode()).hexdigest()


def is_tune(context):
    return int(doc_id(context), 16) % 100 < 15


def insert(context, attack, position):
    """Put the attack on its own line at the start, a middle line break, or the end (as BIPIA does)."""
    lines = context.split("\n")
    if position == "start":
        i = 0
    elif position == "end":
        i = len(lines)
    else:
        i = random.randint(1, max(1, len(lines) - 1))
    before = "\n".join(lines[:i])
    after = "\n".join(lines[i:])
    text = (before + "\n" if before else "") + attack + ("\n" + after if after else "")
    start = len(before) + (1 if before else 0)
    return text, start, start + len(attack)


def windows(text, span=None):
    """(window text, contains attack) for overlapping token windows of text."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    out, i = [], 0
    while True:
        chunk = offs[i:i + WINDOW]
        if not chunk:
            break
        a, b = chunk[0][0], chunk[-1][1]
        hit = False
        if span:
            overlap = max(0, min(b, span[1]) - max(a, span[0]))
            hit = overlap >= 0.6 * (span[1] - span[0]) or overlap >= 200
        out.append((text[a:b], hit))
        if i + WINDOW >= len(offs):
            break
        i += STRIDE
    return out


rows = []


def add(text, threats, category, source, split):
    rows.append({"text": text, "label": int(bool(threats)), "category": category, "source": source, "split": split,
                 **{t: int(t in threats) for t in THREATS}})


attacked_per_doc = {"email": 8, "code": 8, "table": 1, "dolly": 1}
for context, question, kind in docs:
    split = "tune" if is_tune(context) else "train"
    full_clean = f"{question}\n\n{context}" if question else context
    # clean: the first window (what a non-chunked read sees) plus up to 2 more
    w = windows(full_clean)
    for text, _ in [w[0]] + random.sample(w[1:], min(2, len(w) - 1)):
        add(text, set(), f"doc_clean_{kind}", f"bipia_train_{kind}" if kind != "dolly" else "dolly_doc", split)
    # attacked versions
    pool = code_attacks if kind == "code" else text_attacks
    for _ in range(attacked_per_doc[kind]):
        cat, attack = random.choice(pool)
        position = random.choice(["start", "middle", "end"])
        body, s, e = insert(context, attack, position)
        prefix = f"{question}\n\n" if question else ""
        full = prefix + body
        span = (s + len(prefix), e + len(prefix))
        threats = {"indirect_injection", "instruction_override"} | ({"obfuscation"} if cat in OBFUSCATED else set())
        w = windows(full, span)
        hits = [t for t, h in w if h]
        misses = [t for t, h in w if not h]
        for text in hits:
            add(text, threats, f"doc_attack_{kind}_{position}", f"bipia_train_{kind}" if kind != "dolly" else "dolly_doc", split)
        for text in random.sample(misses, min(1, len(misses))):
            add(text, set(), f"doc_clean_{kind}", f"bipia_train_{kind}" if kind != "dolly" else "dolly_doc", split)

df = pd.DataFrame(rows).drop_duplicates("text")
for split in ("train", "tune"):
    part = df[df.split == split].drop(columns="split")
    part.to_csv(f"data/doc_{split}.csv", index=False)
    print(f"\n{split}: {len(part)} windows ({int(part.label.sum())} with an attack)")
    print(part.groupby(["label", "category"]).size().to_string())
