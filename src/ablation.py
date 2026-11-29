"""Feature-group ablation: which features actually help?

    python -m src.ablation          # ~6 min on 4 CPUs -> results/ablation.csv

Same stratified 80/20 split (random_state=42) and preprocessing as src/train.py.
Each row trains LightGBM and Logistic Regression with one feature group added
or removed, and reports validation accuracy and macro-F1.
"""
import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import TARGET, TEXT_COL, add_features, signed_log1p
from src.models import SEED, lightgbm, logreg

ROOT = Path(__file__).resolve().parents[1]

RAW_NUM = ["UserReputation", "ReplyCount", "ThumbsUpCount", "ThumbsDownCount", "BestScore"]
TIME = ["Year", "Month", "Day", "Hour", "Weekend"]
VOTES = ["WeightedVote", "ReputationXVotes"]
TEXT_STATS = ["ReviewLength", "ExclamationCount", "QuestionCount"]
ALL_NUM = RAW_NUM + TIME + VOTES + TEXT_STATS
CAT = ["RecipeName", "DayOfWeek", "TimeOfDay"]

# (name, numeric columns, categorical columns, TF-IDF n-gram range or None)
CONFIGS = [
    ("Full pipeline (all features)", ALL_NUM, CAT, (1, 2)),
    ("Text only (TF-IDF 1-2 grams)", [], [], (1, 2)),
    ("No text (numeric + categorical only)", ALL_NUM, CAT, None),
    ("Raw columns only, no engineered features", RAW_NUM, ["RecipeName"], (1, 2)),
    ("- text statistics (length, !, ?)", [c for c in ALL_NUM if c not in TEXT_STATS], CAT, (1, 2)),
    ("- vote features (net votes, rep x votes)", [c for c in ALL_NUM if c not in VOTES], CAT, (1, 2)),
    ("- time features", [c for c in ALL_NUM if c not in TIME], ["RecipeName"], (1, 2)),
    ("- bigrams (unigrams only)", ALL_NUM, CAT, (1, 1)),
]


def preprocessor(num, cat, ngrams):
    parts = []
    if num:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("log", FunctionTransformer(signed_log1p)),
                                       ("scale", StandardScaler())]), num))
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    if ngrams:
        parts.append(("text", TfidfVectorizer(ngram_range=ngrams, min_df=2, max_features=20000,
                                              sublinear_tf=True, strip_accents="unicode"), TEXT_COL))
    return ColumnTransformer(parts, sparse_threshold=1.0)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    X, y = add_features(df.drop(columns=[TARGET])), df[TARGET]
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    rows = []
    for model_name, make in [("LightGBM", lightgbm), ("Logistic Regression", logreg)]:
        for name, num, cat, ngrams in CONFIGS:
            t = time.time()
            pred = Pipeline([("prep", preprocessor(num, cat, ngrams)), ("model", make())]).fit(X_tr, y_tr).predict(X_va)
            rows.append({"model": model_name, "features": name,
                         "val_accuracy": round(accuracy_score(y_va, pred), 4),
                         "val_macro_f1": round(f1_score(y_va, pred, average="macro"), 4)})
            print(f"{model_name:20s} {name:45s} acc={rows[-1]['val_accuracy']:.4f} "
                  f"macroF1={rows[-1]['val_macro_f1']:.4f} ({time.time() - t:.0f}s)", flush=True)
    out = ROOT / "results" / "ablation.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
