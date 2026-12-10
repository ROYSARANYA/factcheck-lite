"""Error analysis: which kinds of evidence edits do the models miss?

Each contrastive pair (same claim, two evidence versions, different labels) is tagged by what
changed between the two evidence sentences:
  Number / date   a changed word contains a digit (years, counts, percentages, ...)
  Name / entity   no digit changed, but a capitalised word (name, place, title) did
  Other wording   anything else (negation, verbs, qualifiers, ...)
The tagging is a simple heuristic on the changed tokens, so treat the categories as approximate.

For every run it reports pair consistency (both members correct) per edit type, and saves a few
failure examples of the last run listed.

Usage:
    python error_analysis.py --runs outputs/tfidf_lr outputs/base_l12_shuffled outputs/l6_shuffled outputs/l6_contrastive_lam0.5
"""
import argparse
import os
import re

import pandas as pd

from common import build_pairs


def tokens(s):
    return set(re.findall(r"\w+|[^\w\s]", s.lower()))


def capitalised(s):
    return set(re.findall(r"\b[A-Z][a-z]+", s))


def edit_type(ev_a, ev_b):
    changed = tokens(ev_a) ^ tokens(ev_b)
    if any(re.search(r"\d", w) for w in changed):
        return "Number / date"
    if capitalised(ev_a) ^ capitalised(ev_b):
        return "Name / entity"
    return "Other wording"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/error_analysis")
    ap.add_argument("--n_examples", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    names = [os.path.basename(r.rstrip("/\\")) for r in args.runs]
    preds = [pd.read_csv(f"{r}/preds_{args.split}.csv", keep_default_na=False) for r in args.runs]
    ref = preds[0]
    for p in preds[1:]:
        assert (p["unique_id"] == ref["unique_id"]).all(), "runs are not aligned"

    pairs = build_pairs(ref)
    ev = ref["evidence"].to_numpy()
    pairs["edit_type"] = [edit_type(ev[a], ev[b]) for a, b in zip(pairs["idx_a"], pairs["idx_b"])]
    a, b = pairs["idx_a"].to_numpy(), pairs["idx_b"].to_numpy()
    for name, p in zip(names, preds):
        correct = (p["pred"] == p["label"]).to_numpy()
        pairs[name] = correct[a] & correct[b]

    table = pairs.groupby("edit_type")[names].mean()
    table.insert(0, "n_pairs", pairs.groupby("edit_type").size())
    table.insert(1, "share", table["n_pairs"] / len(pairs))
    table.loc["All pairs"] = [len(pairs), 1.0] + [pairs[n].mean() for n in names]
    print(f"Pair consistency by edit type ({args.split}, {len(pairs):,} pairs)\n")
    print(table.round(3).to_string())
    table.to_csv(f"{args.out}/pair_consistency_by_edit_type_{args.split}.csv")

    # failure examples for the last run (usually the best model)
    best, best_preds = names[-1], preds[-1]
    rows = []
    for _, r in pairs[~pairs[best]].head(args.n_examples).iterrows():
        for side in ("idx_a", "idx_b"):
            i = r[side]
            rows.append({"edit_type": r["edit_type"], "claim": ref.at[i, "claim"], "evidence": ev[i],
                         "gold": ref.at[i, "label"], "pred": best_preds.at[i, "pred"]})
    pd.DataFrame(rows).to_csv(f"{args.out}/failure_examples_{best}_{args.split}.csv", index=False)
    print(f"\nsaved to {args.out}/")


if __name__ == "__main__":
    main()
