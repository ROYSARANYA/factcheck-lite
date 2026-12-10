"""Mean and std across seeds for each method (runs named <method>, <method>_s1, <method>_s2, ...).

Usage:
    python aggregate_seeds.py --results results/rtx4050_seeds/results_test.csv
"""
import argparse
import os

import pandas as pd

METRICS = ["accuracy", "macro_f1", "pair_consistency", "pred_flip_rate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/rtx4050_seeds/results_test.csv")
    ap.add_argument("--out", default="", help="default: seed_summary.csv next to --results")
    args = ap.parse_args()

    r = pd.read_csv(args.results)
    r["method"] = r["run"].str.replace(r"_s\d+$", "", regex=True)
    summary = r.groupby("method")[METRICS].agg(["mean", "std"]).round(4)
    summary.insert(0, ("n_seeds", ""), r.groupby("method").size())
    summary.columns = [f"{m}_{s}" if s else m for m, s in summary.columns]
    print(summary.to_string())

    out = args.out or os.path.join(os.path.dirname(args.results), "seed_summary.csv")
    summary.to_csv(out)
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
