"""Shared helpers: labels, data loading, contrastive-pair construction, prediction I/O."""
import itertools
import json
import os

import pandas as pd

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

KEEP_COLS = ["unique_id", "case_id", "claim", "evidence", "label", "revision_type"]


def load_split(path):
    """Read a split saved by prepare_data.py (jsonl)."""
    df = pd.read_json(path, lines=True)
    df["label_id"] = df["label"].map(LABEL2ID)
    return df


def build_pairs(df):
    """Contrastive pairs = two rows in the same case_id with the SAME claim,
    DIFFERENT evidence and DIFFERENT gold labels (the revision flipped the label).

    Returns a DataFrame with columns: case_id, idx_a, idx_b (row positions in df).
    """
    rows = []
    sub = df.reset_index(drop=True)
    for (case_id, claim), g in sub.groupby(["case_id", "claim"], sort=False):
        if len(g) < 2:
            continue
        for a, b in itertools.combinations(g.index.tolist(), 2):
            if sub.at[a, "label"] != sub.at[b, "label"] and sub.at[a, "evidence"] != sub.at[b, "evidence"]:
                rows.append((case_id, a, b))
    return pd.DataFrame(rows, columns=["case_id", "idx_a", "idx_b"])


def save_predictions(df, pred_ids, probs, path):
    """Write one CSV per (model, split) so evaluate.py can treat every model the same way."""
    out = df[KEEP_COLS].copy()
    out["pred"] = [LABELS[i] for i in pred_ids]
    for j, l in enumerate(LABELS):
        out[f"p_{l}"] = [p[j] for p in probs]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
