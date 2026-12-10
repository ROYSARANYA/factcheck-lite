"""Evaluate every model's predictions the same way and build the results table + plots.

Metrics per model:
  accuracy, macro-F1, per-class precision/recall          (standard, row-level)
  pair_consistency  = share of contrastive pairs where BOTH members are correct
  pred_flip_rate    = share of pairs where the prediction changes between the two
                      members (gold always changes; a low value means the model
                      ignores the evidence edit)
  the same metrics split by revision_type (real / synthetic)
  ms per example and parameter count (from info.json)

Usage:
    python evaluate.py --runs outputs/tfidf_lr outputs/l6_zeroshot outputs/l6_shuffled ... --split test
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from common import LABELS, build_pairs


def pair_metrics(df, pairs):
    if len(pairs) == 0:
        return {"n_pairs": 0, "pair_consistency": float("nan"), "pred_flip_rate": float("nan")}
    a, b = pairs["idx_a"].to_numpy(), pairs["idx_b"].to_numpy()
    correct = (df["pred"] == df["label"]).to_numpy()
    pred = df["pred"].to_numpy()
    return {"n_pairs": len(pairs),
            "pair_consistency": float((correct[a] & correct[b]).mean()),
            "pred_flip_rate": float((pred[a] != pred[b]).mean())}


def row_metrics(df):
    m = {"n": len(df),
         "accuracy": accuracy_score(df["label"], df["pred"]),
         "macro_f1": f1_score(df["label"], df["pred"], labels=LABELS, average="macro", zero_division=0)}
    p, r, _, _ = precision_recall_fscore_support(df["label"], df["pred"], labels=LABELS, zero_division=0)
    for l, pi, ri in zip(LABELS, p, r):
        m[f"P_{l}"], m[f"R_{l}"] = pi, ri
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    pairs = None
    for run in args.runs:
        name = os.path.basename(run.rstrip("/\\"))
        df = pd.read_csv(f"{run}/preds_{args.split}.csv", keep_default_na=False)
        if pairs is None:  # same split for all runs -> build pairs once
            pairs = build_pairs(df)
            print(f"{args.split}: {len(df):,} rows, {len(pairs):,} contrastive pairs")
        info = json.load(open(f"{run}/info.json")) if os.path.exists(f"{run}/info.json") else {}

        rec = {"run": name, **row_metrics(df), **pair_metrics(df, pairs),
               "ms_per_example": info.get(f"ms_per_example_{args.split}"),
               "params_millions": info.get("params_millions")}
        for rtype in sorted(df["revision_type"].unique()):
            idx = df.index[df["revision_type"] == rtype]
            sub_pairs = pairs[pairs["idx_a"].isin(idx)]
            rec[f"macro_f1_{rtype}"] = row_metrics(df.loc[idx])["macro_f1"]
            rec[f"pair_consistency_{rtype}"] = pair_metrics(df, sub_pairs)["pair_consistency"]
        rows.append(rec)

        cm = confusion_matrix(df["label"], df["pred"], labels=LABELS, normalize="true")
        disp = ConfusionMatrixDisplay(cm, display_labels=["SUP", "REF", "NEI"])
        disp.plot(cmap="Blues", values_format=".2f", colorbar=False)
        plt.title(f"{name} ({args.split})")
        plt.tight_layout()
        plt.savefig(f"{args.out}/cm_{name}_{args.split}.png", dpi=150)
        plt.close()

    res = pd.DataFrame(rows)
    res.to_csv(f"{args.out}/results_{args.split}.csv", index=False)
    show = ["run", "accuracy", "macro_f1", "pair_consistency", "pred_flip_rate", "ms_per_example", "params_millions"]
    print(res[show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # headline plot: row-level macro-F1 vs pair-level consistency
    ax = res.set_index("run")[["macro_f1", "pair_consistency"]].plot.bar(figsize=(8, 4), rot=20)
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.set_title(f"Macro-F1 vs pair consistency ({args.split})")
    plt.tight_layout()
    plt.savefig(f"{args.out}/f1_vs_pair_consistency_{args.split}.png", dpi=150)
    plt.close()
    print(f"\nsaved table and plots to {args.out}/")


if __name__ == "__main__":
    main()
