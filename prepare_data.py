"""Download VitaminC, report pair statistics, and build a pair-preserving training subset.

Subsampling is done over whole case_id groups (never single rows), stratified by
revision_type (real / synthetic), so contrastive pairs are never split apart.
Validation and test are kept in full.

Usage:
    python prepare_data.py --train_size 50000 --out data
"""
import argparse
import os

import numpy as np
import pandas as pd
from datasets import load_dataset

from common import KEEP_COLS, build_pairs


def to_df(ds):
    df = ds.to_pandas()
    return df[[c for c in KEEP_COLS if c in df.columns]]


def describe(name, df):
    pairs = build_pairs(df)
    in_pair = set(pairs["idx_a"]) | set(pairs["idx_b"])
    print(f"\n== {name}: {len(df):,} rows, {df['case_id'].nunique():,} case_ids")
    print("labels:", df["label"].value_counts(normalize=True).round(3).to_dict())
    print("revision_type:", df["revision_type"].value_counts(normalize=True).round(3).to_dict())
    print(f"contrastive pairs: {len(pairs):,}  | rows that belong to a pair: {len(in_pair):,} "
          f"({len(in_pair) / len(df):.1%})")
    return pairs


def group_subsample(df, target_rows, seed):
    """Pick whole case_id groups at random, per revision_type stratum, until each stratum
    reaches its share of target_rows. Every group is all-or-nothing."""
    rng = np.random.default_rng(seed)
    shares = df["revision_type"].value_counts(normalize=True)
    keep_ids = []
    for rtype, share in shares.items():
        part = df[df["revision_type"] == rtype]
        sizes = part.groupby("case_id").size()
        # pandas<3 required: to_numpy() is a view here, so the shuffle also reorders sizes.index
        # and the budget is counted with unshuffled sizes. Selection is still whole-group; this is
        # what produced the 49,250-row Colab subset, and pandas 3 (copy) gives a different subset.
        ids = sizes.index.to_numpy()
        rng.shuffle(ids)
        budget = int(round(target_rows * share))
        cum = np.cumsum(sizes.loc[ids].to_numpy())
        n_groups = int(np.searchsorted(cum, budget, side="right"))
        keep_ids.extend(ids[: max(n_groups, 1)])
    return df[df["case_id"].isin(set(keep_ids))].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_size", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = load_dataset("tals/vitaminc")
    print("splits found:", list(ds.keys()))
    val_key = "validation" if "validation" in ds else "dev"

    train_full = to_df(ds["train"])
    val = to_df(ds[val_key])
    test = to_df(ds["test"])

    describe("train (full)", train_full)
    train = group_subsample(train_full, args.train_size, args.seed)
    describe(f"train (subset, target {args.train_size:,})", train)
    describe("validation (full)", val)
    describe("test (full)", test)

    train.to_json(f"{args.out}/train.jsonl", orient="records", lines=True)
    val.to_json(f"{args.out}/val.jsonl", orient="records", lines=True)
    test.to_json(f"{args.out}/test.jsonl", orient="records", lines=True)
    print(f"\nsaved to {args.out}/")


if __name__ == "__main__":
    main()
