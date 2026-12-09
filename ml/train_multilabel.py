"""Fine-tune a transformer with one output per threat (multi-label), then pick a threshold per threat.

Base model: DeBERTa-v3-base reading 256 tokens by default (BASE_MODEL / MAX_LEN env vars to change;
v1/v2 used distilbert-base-uncased at 128). The base model, input length and window stride are
saved in proxymate_meta.json next to the model, so the proxy and evaluation read text the same way.

Each threat gets its own sigmoid score in 0-1, so a prompt can score high on several threats
at once and the threats don't compete. Rare threats are up-weighted in the loss so the model
doesn't learn to always say "no" for them.

Saves the model to models/<name>/ along with thresholds.json (one cut-off per threat, chosen
on the validation split) and prints per-threat results.

    python ml/train_multilabel.py [output_name]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from make_multilabel_data import THREATS

OUT_DIR = f"models/{sys.argv[1] if len(sys.argv) > 1 else 'distilbert-multilabel-v1'}"
BASE = os.getenv("BASE_MODEL", "microsoft/deberta-v3-base")
MAX_LEN = int(os.getenv("MAX_LEN", "256"))
STRIDE = MAX_LEN // 2
IS_DEBERTA = "deberta" in BASE.lower()
# Each threat's cut-off maximises F1 on validation + the tuning split (data/multilabel/tune.csv),
# clamped so one noisy example can't push it to an extreme. Validation alone has only 10-45
# examples of the rarer threats; the tuning split adds real held-out data for them.
THRESHOLD_RANGE = (0.3, 0.9)


SMOKE = os.getenv("SMOKE") == "1"  # tiny run to check the pipeline end to end

torch.manual_seed(411)
train_df = pd.read_csv("data/multilabel/train.csv")
val_df = pd.read_csv("data/multilabel/validation.csv")
tune_path = "data/multilabel/tune.csv"
tune_df = pd.read_csv(tune_path) if os.path.exists(tune_path) else val_df.iloc[:0]
if SMOKE:
    tune_df = tune_df.sample(min(64, len(tune_df)), random_state=0)
    train_df, val_df = train_df.sample(96, random_state=0), val_df.sample(64, random_state=0)
tok = AutoTokenizer.from_pretrained(BASE)


def to_dataset(df):
    ds = Dataset.from_dict({
        "text": df.text.astype(str).tolist(),
        "labels": df[THREATS].astype("float32").values.tolist(),
    })
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN), batched=True, remove_columns=["text"])


# Up-weight rare threats: positives count (negatives / positives) times, capped so tiny classes don't dominate
pos = train_df[THREATS].sum().values
pos_weight = torch.tensor(np.clip((len(train_df) - pos) / np.maximum(pos, 1), 1, 10), dtype=torch.float32)
print("pos_weight:", dict(zip(THREATS, pos_weight.round(decimals=1).tolist())), flush=True)


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            outputs.logits, labels, pos_weight=pos_weight.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


model = AutoModelForSequenceClassification.from_pretrained(
    BASE,
    num_labels=len(THREATS),
    problem_type="multi_label_classification",
    id2label=dict(enumerate(THREATS)),
    label2id={t: i for i, t in enumerate(THREATS)},
    dtype=torch.float32,
).float()  # DeBERTa-v3's checkpoint is stored in fp16; mixed-precision training needs fp32 master weights
args = TrainingArguments(
    output_dir="out",
    num_train_epochs=1 if SMOKE else 3,
    per_device_train_batch_size=16,
    learning_rate=2e-5 if IS_DEBERTA else 5e-5,  # DeBERTa fine-tunes best with a smaller step
    # 10% warm-up, as a step count (newer transformers dropped warmup_ratio)
    warmup_steps=int(0.1 * (1 if SMOKE else 3) * len(train_df) / (16 * max(1, torch.cuda.device_count()))),
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    per_device_eval_batch_size=64,
    logging_steps=25,
    save_strategy="no",
    report_to=[],
    seed=411,
)
trainer = WeightedTrainer(model=model, args=args, train_dataset=to_dataset(train_df),
                          data_collator=DataCollatorWithPadding(tok))

start = time.time()
trainer.train()
print(f"training took {(time.time() - start) / 60:.1f} min", flush=True)

# ---------------------------------------------------------------- per-threat thresholds and results
logits = trainer.predict(to_dataset(val_df)).predictions
scores = 1 / (1 + np.exp(-logits))
y = val_df[THREATS].values

tune_logits = trainer.predict(to_dataset(tune_df)).predictions if len(tune_df) else np.zeros((0, len(THREATS)))
pick_scores = np.vstack([scores, 1 / (1 + np.exp(-tune_logits))])
pick_y = np.vstack([y, tune_df[THREATS].values]) if len(tune_df) else y
grid = np.round(np.arange(THRESHOLD_RANGE[0], THRESHOLD_RANGE[1] + 1e-9, 0.01), 2)

thresholds, rows = {}, []
for i, t in enumerate(THREATS):
    f1s = [f1_score(pick_y[:, i], pick_scores[:, i] >= g, zero_division=0) for g in grid]
    thresholds[t] = float(grid[int(np.argmax(f1s))])
    pred = scores[:, i] >= thresholds[t]  # reported on validation
    rows.append({
        "threat": t, "val_positives": int(y[:, i].sum()), "threshold": round(thresholds[t], 3),
        "precision": round(precision_score(y[:, i], pred, zero_division=0), 3),
        "recall": round(recall_score(y[:, i], pred, zero_division=0), 3),
        "auc": round(roc_auc_score(y[:, i], scores[:, i]), 3) if 0 < y[:, i].sum() < len(y) else None,
    })
print(pd.DataFrame(rows).to_string(index=False))

# "Any threat" vs the original malicious/benign label, to compare with the single-label models
any_pred = (scores >= np.array([thresholds[t] for t in THREATS])).any(axis=1)
truth = val_df.label.values
print(f"\nany-threat vs binary label: accuracy {np.mean(any_pred == truth):.3f}, "
      f"precision {precision_score(truth, any_pred):.3f}, recall {recall_score(truth, any_pred):.3f}")

trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
with open(f"{OUT_DIR}/thresholds.json", "w") as f:
    json.dump(thresholds, f, indent=2)
with open(f"{OUT_DIR}/proxymate_meta.json", "w") as f:
    json.dump({"base_model": BASE, "max_length": MAX_LEN, "stride": STRIDE, "threats": THREATS}, f, indent=2)
print(f"saved to {OUT_DIR} (with thresholds.json)", flush=True)
