"""Train the prompt-injection classifier that the proxy loads.

Experiments and model comparison happen in notebooks/prompt_injection.ipynb.
This script re-runs only the final recipe from that notebook, so the model can be
rebuilt with one command. Run it from the ProxyMate folder:

    python train.py
"""
from pathlib import Path

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

from app import config

#Claude Recommendation: add a requirements.txt listing datasets, scikit-learn and joblib
# (plus fastapi, httpx and uvicorn for the proxy) and install it into .venv. The ML
# packages aren't installed locally yet, so this script won't run until you do.

DATASET = ("neuralchemy/Prompt-injection-dataset", "core")
OOD_DATASET = "deepset/prompt-injections"


def load_splits():
    ds = load_dataset(*DATASET)
    return ds["train"].to_pandas(), ds["validation"].to_pandas(), ds["test"].to_pandas()


def build_model():
    # Baseline from the notebook's "Model 1" section.
    #Claude Recommendation: if DistilBERT wins in the notebook, replace this function (and
    # the joblib save in main) with the tokenize -> Trainer -> save_model steps from the
    # notebook's "Model 2" section, and change app/ml_detection.py to load it with
    # transformers.pipeline instead of joblib.
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def report(name, model, X, y):
    print(f"\n=== {name} ===")
    print(classification_report(y, model.predict(X)))


def main():
    train_df, val_df, test_df = load_splits()

    model = build_model()
    model.fit(train_df["text"], train_df["label"])

    report("validation", model, val_df["text"], val_df["label"])
    #Claude Recommendation: only look at the test score once the recipe is final in the
    # notebook. Re-running this while still tweaking settings, and checking the test score
    # each time, quietly turns the test set into a second validation set.
    report("test", model, test_df["text"], test_df["label"])

    ood_df = load_dataset(OOD_DATASET)["test"].to_pandas()
    report("deepset (out-of-distribution)", model, ood_df["text"], ood_df["label"])

    #Claude Recommendation: save the scores above next to the model (e.g. a small
    # metrics.json with the date and dataset names), so you can tell later which model
    # file the proxy is running and how good it was.
    out = Path(config.ML_MODEL_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    print(f"\nSaved model to {out}")


if __name__ == "__main__":
    main()
