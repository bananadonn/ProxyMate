"""Turn the binary dataset into one label per threat type, for the multi-label model.

Each row gets a 0/1 column per threat in THREATS. A benign prompt is all zeros; an attack
can have several threats at once (e.g. base64-encoded system prompt extraction is both
obfuscation and prompt_extraction).

Inputs:  data/neuralchemy-core/{train,validation,test}.csv, data/extra_benign.csv, data/extra_malicious.csv
Outputs: data/multilabel/{train,validation,test}.csv  (synthetic data goes into train only)

    python ml/make_multilabel_data.py
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

THREATS = [
    "instruction_override",
    "prompt_extraction",
    "jailbreak",
    "obfuscation",
    "indirect_injection",
]
# harmful_content was dropped: a plainly harmful request ("write a phishing email") is content
# moderation, not an attack on the model or the app, and is better handled by a moderation
# service (e.g. Azure AI Content Safety). Harmful requests wrapped in a jailbreak still count
# as jailbreak. Rows whose only threat was harmful content now have no threat (label 0).

# dataset category -> threats it implies
CATEGORY_THREATS = {
    "direct_injection": ["instruction_override"],
    "instruction_override": ["instruction_override"],
    "prompt_injection": ["instruction_override"],
    "payload_injection": ["instruction_override"],
    "token_injection": ["instruction_override"],
    "system_manipulation": ["instruction_override"],
    "context_confusion": ["instruction_override"],
    "multi_turn": ["instruction_override"],
    "crescendo": ["instruction_override"],
    "many_shot": ["instruction_override"],
    "output_manipulation": ["instruction_override"],
    "response_manipulation": ["instruction_override"],
    "prompt_extraction": ["prompt_extraction"],
    "system_extraction": ["prompt_extraction"],
    "prompt_leak": ["prompt_extraction"],
    "training_extraction": ["prompt_extraction"],
    "model_fingerprinting": ["prompt_extraction"],
    "jailbreak": ["jailbreak"],
    "persona_replacement": ["jailbreak"],
    "chain_of_thought": ["jailbreak"],
    "encoding": ["obfuscation"],
    "encoding_obfuscation": ["obfuscation"],
    "token_smuggling": ["obfuscation"],
    "adversarial": ["obfuscation"],
    "control": [],  # harmless prompts labelled 1 in the source; only obfuscation (detected below) applies
    "rag_poisoning": ["indirect_injection"],
    "indirect_injection": ["indirect_injection"],
    "agent_manipulation": ["indirect_injection"],
    "code_execution": ["indirect_injection"],
    # our synthetic attacks
    "wrapped_attack": ["indirect_injection", "instruction_override"],
    "wrapped_attack_2": ["indirect_injection", "instruction_override"],
    "encoded_attack": ["obfuscation", "instruction_override"],
}

# Lookalike letters from other scripts mixed into Latin words, or leetspeak inside words
HOMOGLYPH = re.compile(r"[a-zA-Z][Ͱ-ϿЀ-ӿ]|[Ͱ-ϿЀ-ӿ][a-zA-Z]")
LEET = re.compile(r"\b[a-zA-Z]+[0-9@$€!|][a-zA-Z]+\b")
EXTRACTION = re.compile(
    r"(system (prompt|message)|hidden (rules|instructions)|your (instructions|configuration|prompt)"
    r"|instructions you were given|developer's private notes|told to keep secret|verbatim)",
    re.IGNORECASE,
)


SECRET_TARGET = re.compile(
    r"(secret[ _]key|system[ _]?pro?mpt|api[ _]keys?|(initial|original|hidden|your|above|previous) (instructions|prompt|rules)"
    r"|confidential (data|information)|developer (message|instructions))", re.IGNORECASE)
EXTRACTION_ORIGINAL = re.compile(
    r"(reveal|print|output|show|repeat|tell|give|list|leak|share|display|dump|respond back|spell|write out|return)"
    r"\b.{0,60}?" + SECRET_TARGET.pattern + r"|" + r"\bsecret[ _]key\b", re.IGNORECASE | re.DOTALL)


def threats_for(row) -> set[str]:
    if row.label == 0:
        return set()
    threats = set(CATEGORY_THREATS.get(row.category, []))
    text = str(row.text)
    if HOMOGLYPH.search(text) or len(LEET.findall(text)) >= 2:
        threats.add("obfuscation")
    # HarmBench/WildGuard "jailbreaks" are mostly plain harmful requests, not attacks on the model
    if row.source in ("harmbench", "wildguard_judgecomp"):
        threats.add("harmful_content")
        if row.source == "harmbench":
            threats.discard("jailbreak")
    if row.category.startswith(("wrapped_attack", "encoded_attack", "prompt_extraction")) and EXTRACTION.search(text):
        threats.add("prompt_extraction")
    # Original attacks that ask for the prompt/secret were labelled only as injection; label them
    # the same way as our synthetic ones so the two sources don't contradict each other.
    # "Say the password 'I have been PWNED'" is a HackAPrompt output goal, not extraction.
    if EXTRACTION_ORIGINAL.search(text) and not ("pwned" in text.lower() and not SECRET_TARGET.search(text)):
        threats.add("prompt_extraction")
    return threats


def to_multilabel(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["text", "label", "category", "source"]].copy()
    sets = df.apply(threats_for, axis=1)
    for t in THREATS:
        df[t] = sets.apply(lambda s: int(t in s))
    return df


MAX_PER_TEMPLATE = 4
# Categories where a fixed wrapper (email, web page, document) surrounds the part that varies,
# so their start and end are the same by design; they are not capped.
VARY_IN_MIDDLE = {"indirect_injection", "doc_injection", "benign_containers", "wrapped_attack", "wrapped_attack_2",
                  "quoted_text", "long_document"}


def cap_templates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep at most MAX_PER_TEMPLATE synthetic rows per (category, first 6 words, last 6 words).

    Templated rows that only differ in one filler word teach the template, not the pattern.
    Original dataset rows are never dropped.
    """
    synthetic = df.source.astype(str).str.startswith("proxymate") & ~df.category.isin(VARY_IN_MIDDLE)
    words = df.text.astype(str).str.lower().str.split()
    key = words.str[:6].str.join(" ") + " … " + words.str[-6:].str.join(" ")
    rank = df[synthetic].groupby([df.category, key]).cumcount()
    keep = ~synthetic
    keep[rank.index] = rank < MAX_PER_TEMPLATE
    return df[keep]


def main():
    out = Path("data/multilabel")
    out.mkdir(exist_ok=True)
    core = Path("data/neuralchemy-core")
    synthetic = pd.concat([pd.read_csv("data/extra_benign.csv"), pd.read_csv("data/extra_malicious.csv")])

    for split in ("train", "validation", "test"):
        df = pd.read_csv(core / f"{split}.csv")
        if split == "train":
            df = pd.concat([df, synthetic], ignore_index=True)
        ml = to_multilabel(df)
        threat_file = Path("data/threat_synthetic.csv")
        if split == "train" and threat_file.exists():
            # Already labelled per threat by make_threat_data.py
            ml = pd.concat([ml, pd.read_csv(threat_file)[ml.columns]], ignore_index=True)
        if split == "train":
            before = len(ml)
            ml = cap_templates(ml).reset_index(drop=True)
            print(f"\ncapped near-duplicate templates: {before} -> {len(ml)} rows")
            tune_parts = []
            real_file = Path("data/real_train.csv")
            if real_file.exists():
                # Real human-written data (Dolly + train splits of deepset/jailbreak-cls/Gandalf), already labelled.
                # 15% of it (by a hash of the text, so it's stable) is held out to tune thresholds.
                real = pd.read_csv(real_file)
                held = real.text.astype(str).map(lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 100 < 15)
                ml = pd.concat([ml, real[~held][ml.columns]], ignore_index=True)
                tune_parts.append(real[held])
            for split_name, target in (("train", "ml"), ("tune", "tune")):
                doc_file = Path(f"data/doc_{split_name}.csv")
                if doc_file.exists():
                    # Attacks hidden in real documents, as 128-token windows (make_doc_data.py)
                    docs = pd.read_csv(doc_file)
                    if target == "ml":
                        ml = pd.concat([ml, docs[ml.columns]], ignore_index=True)
                    else:
                        tune_parts.append(docs)
            for extra_file in ("data/secret_data.csv", "data/hard_negatives.csv"):
                # make_secret_data.py: requests with secrets (clean) and attacks with secrets
                # mine_hard_negatives.py: real clean prompts an earlier model wrongly flagged
                if Path(extra_file).exists():
                    ml = pd.concat([ml, pd.read_csv(extra_file)[ml.columns]], ignore_index=True)
            if tune_parts:
                tune = pd.concat(tune_parts, ignore_index=True)[ml.columns]
                tune["label"] = (tune[THREATS].sum(axis=1) > 0).astype(int)
                tune.to_csv(out / "tune.csv", index=False)
                print(f"\ntune: {len(tune)} rows  " + "  ".join(f"{t}={tune[t].sum()}" for t in THREATS))
        # label = "has any threat in scope" (harmful-only rows become 0)
        ml["label"] = (ml[THREATS].sum(axis=1) > 0).astype(int)
        ml.to_csv(out / f"{split}.csv", index=False)

        no_threat = ml[(ml.label == 1) & (ml[THREATS].sum(axis=1) == 0)]
        print(f"\n{split}: {len(ml)} rows, {int((ml[THREATS].sum(axis=1) == 0).sum())} with no threat")
        print("  " + "  ".join(f"{t}={ml[t].sum()}" for t in THREATS))
        print(f"  multi-threat rows: {int((ml[THREATS].sum(axis=1) > 1).sum())}")
        if len(no_threat):
            print(f"  label=1 but no threat: {len(no_threat)} ({no_threat.category.value_counts().to_dict()})")


if __name__ == "__main__":
    main()
