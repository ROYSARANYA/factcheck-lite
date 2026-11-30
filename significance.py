"""Is the difference between two runs real or noise?

Paired bootstrap over contrastive pairs (resampling pairs with replacement), reporting
the 95% confidence interval of the difference in pair consistency (run B - run A),
plus McNemar's test on per-pair "both correct" outcomes.

Usage:
    python significance.py outputs/l6_shuffled outputs/l6_contrastive_lam0.5
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import build_pairs


def both_correct(df, pairs):
    c = (df["pred"] == df["label"]).to_numpy()
    return c[pairs["idx_a"].to_numpy()] & c[pairs["idx_b"].to_numpy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    a = pd.read_csv(f"{args.run_a}/preds_{args.split}.csv", keep_default_na=False)
    b = pd.read_csv(f"{args.run_b}/preds_{args.split}.csv", keep_default_na=False)
    assert (a["unique_id"] == b["unique_id"]).all(), "runs are not aligned"
    pairs = build_pairs(a)
    ca, cb = both_correct(a, pairs), both_correct(b, pairs)

    rng = np.random.default_rng(0)
    n = len(pairs)
    diffs = np.empty(args.n_boot)
    for i in range(args.n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = cb[idx].mean() - ca[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(only_b, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0

    print(f"pairs: {n:,}")
    print(f"pair consistency A={ca.mean():.4f}  B={cb.mean():.4f}  diff(B-A)={cb.mean() - ca.mean():+.4f}")
    print(f"95% bootstrap CI of diff: [{lo:+.4f}, {hi:+.4f}]")
    print(f"McNemar (exact): pairs only A got right={only_a}, only B got right={only_b}, p={p:.4f}")
    print("-> significant at 0.05" if p < 0.05 and lo > 0 else "-> NOT significant at 0.05")


if __name__ == "__main__":
    main()
