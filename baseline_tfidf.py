"""Classical baseline: TF-IDF + Logistic Regression on claim/evidence pairs.

Features: one shared TF-IDF vocabulary, then [claim, evidence, claim*evidence, |claim-evidence|].
The product and difference blocks give the linear model word-overlap / mismatch signals,
which it cannot get from a plain concatenation.

Usage:
    python baseline_tfidf.py --data data --out outputs/tfidf_lr
"""
import argparse
import time

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from common import LABELS, load_split, save_json, save_predictions


def featurize(vec, df):
    c = vec.transform(df["claim"])
    e = vec.transform(df["evidence"])
    return hstack([c, e, c.multiply(e), abs(c - e)]).tocsr()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/tfidf_lr")
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    train, val, test = (load_split(f"{args.data}/{s}.jsonl") for s in ("train", "val", "test"))

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
    vec.fit(list(train["claim"]) + list(train["evidence"]))
    Xtr = featurize(vec, train)

    t0 = time.time()
    clf = LogisticRegression(C=args.C, max_iter=2000)
    clf.fit(Xtr, train["label_id"])
    print(f"trained in {time.time() - t0:.1f}s")

    info = {"model": "tfidf_lr"}
    for name, df in (("val", val), ("test", test)):
        t0 = time.time()
        X = featurize(vec, df)
        probs = clf.predict_proba(X)
        elapsed = time.time() - t0
        preds = probs.argmax(1)
        f1 = f1_score(df["label_id"], preds, average="macro")
        print(f"{name}: macro-F1 = {f1:.4f}")
        save_predictions(df, preds, probs.tolist(), f"{args.out}/preds_{name}.csv")
        info[f"ms_per_example_{name}"] = 1000 * elapsed / len(df)
    info["n_features"] = Xtr.shape[1]
    save_json(info, f"{args.out}/info.json")


if __name__ == "__main__":
    main()
