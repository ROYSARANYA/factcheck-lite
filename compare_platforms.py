"""Compare the RTX 4050 rerun against the reference Colab T4 numbers.

The Colab run left only its summary numbers (results/colab_t4_reference.csv, copied from
REPLICATE_ON_WINDOWS_RTX.md), so the comparison is on those: macro-F1, pair consistency,
3-seed means, and training speed. Speed and memory for the RTX come from outputs/<run>/info.json.

A difference counts as "within noise" if |RTX - Colab| <= 2 * the larger seed std of the two
platforms (floor 0.002, the rounding precision of the Colab table). Only the three methods
with extra seeds have a seed std.

Usage:
    python compare_platforms.py
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MIN_TOL = 0.002


def speed_info(outputs, run):
    path = os.path.join(outputs, run, "info.json")
    if not os.path.exists(path):
        return {}
    info = json.load(open(path))
    hist = info.get("history", [])
    return {
        "rtx_train_examples_per_sec": np.mean([h["train_examples_per_sec"] for h in hist
                                               if "train_examples_per_sec" in h]) if hist else np.nan,
        "rtx_train_minutes_per_epoch": np.mean([h["train_minutes"] for h in hist]) if hist else np.nan,
        "rtx_ms_per_example_test": info.get("ms_per_example_test"),
        "rtx_peak_gpu_mem_gb": info.get("peak_gpu_mem_gb"),
        "rtx_gpu": info.get("gpu_name"),
    }


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def signed(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="results/colab_t4_reference.csv")
    ap.add_argument("--rtx", default="results/rtx4050/results_test.csv")
    ap.add_argument("--rtx_seeds", default="results/rtx4050_seeds/seed_summary.csv")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    ref = pd.read_csv(args.reference)
    rtx = pd.read_csv(args.rtx)[["run", "macro_f1", "pair_consistency", "pred_flip_rate"]]
    df = ref.merge(rtx.rename(columns={"macro_f1": "rtx_macro_f1",
                                       "pair_consistency": "rtx_pair_consistency",
                                       "pred_flip_rate": "rtx_pred_flip_rate"}), on="run", how="left")
    df = df.rename(columns={"macro_f1": "colab_macro_f1", "pair_consistency": "colab_pair_consistency",
                            "train_examples_per_sec": "colab_train_examples_per_sec",
                            "train_minutes_per_epoch": "colab_train_minutes_per_epoch"})
    df["delta_macro_f1"] = df["rtx_macro_f1"] - df["colab_macro_f1"]
    df["delta_pair_consistency"] = df["rtx_pair_consistency"] - df["colab_pair_consistency"]

    if os.path.exists(args.rtx_seeds):
        seeds = pd.read_csv(args.rtx_seeds).rename(columns={"method": "run"})
        seeds = seeds[["run", "n_seeds", "macro_f1_mean", "macro_f1_std",
                       "pair_consistency_mean", "pair_consistency_std"]]
        seeds.columns = ["run"] + [f"rtx_seed_{c}" for c in seeds.columns[1:]]
        df = df.merge(seeds, on="run", how="left")
        tol = 2 * np.maximum(df["seed_pair_consistency_std"].fillna(0),
                             df["rtx_seed_pair_consistency_std"].fillna(0)).clip(lower=MIN_TOL)
        has_seeds = df["rtx_seed_pair_consistency_std"].notna() & df["seed_pair_consistency_std"].notna()
        df["seed_mean_delta_pair_consistency"] = df["rtx_seed_pair_consistency_mean"] - df["seed_pair_consistency_mean"]
        df["within_seed_noise"] = np.where(has_seeds, df["seed_mean_delta_pair_consistency"].abs() <= tol, None)

    df = df.join(pd.DataFrame([speed_info(args.outputs, r) for r in df["run"]], index=df.index))
    df["speedup_vs_colab"] = df["rtx_train_examples_per_sec"] / df["colab_train_examples_per_sec"]

    os.makedirs(args.out, exist_ok=True)
    df.to_csv(f"{args.out}/colab_vs_rtx4050.csv", index=False)

    lines = ["## Accuracy (test split)", "",
             "| Run | Macro-F1 Colab T4 | Macro-F1 RTX 4050 | Delta | Pair cons. Colab T4 | Pair cons. RTX 4050 | Delta |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['label']} | {fmt(r['colab_macro_f1'])} | {fmt(r['rtx_macro_f1'])} | "
                     f"{signed(r['delta_macro_f1'])} | {fmt(r['colab_pair_consistency'])} | "
                     f"{fmt(r['rtx_pair_consistency'])} | {signed(r['delta_pair_consistency'])} |")
    if "rtx_seed_pair_consistency_mean" in df:
        lines += ["", "## Pair consistency, mean +/- std over 3 seeds (42, 1, 2)", "",
                  "| Method | Colab T4 | RTX 4050 | Delta | Within seed noise |", "|---|---|---|---|---|"]
        for _, r in df[df["within_seed_noise"].notna()].iterrows():
            lines.append(f"| {r['label']} | {fmt(r['seed_pair_consistency_mean'])} +/- {fmt(r['seed_pair_consistency_std'])} | "
                         f"{fmt(r['rtx_seed_pair_consistency_mean'])} +/- {fmt(r['rtx_seed_pair_consistency_std'])} | "
                         f"{signed(r['seed_mean_delta_pair_consistency'])} | {'yes' if r['within_seed_noise'] else 'no'} |")
    lines += ["", "## Speed and memory (RTX 4050 Laptop, fp16, batch size 32)", "",
              "| Run | Train ex/s Colab T4 | Train ex/s RTX 4050 | Speedup | Min/epoch Colab T4 | Min/epoch RTX 4050 | Inference ms/example RTX | Peak GPU mem (GB) |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in df[df["rtx_train_examples_per_sec"].notna() | df["rtx_ms_per_example_test"].notna()].iterrows():
        lines.append(f"| {r['label']} | {fmt(r['colab_train_examples_per_sec'], 0)} | {fmt(r['rtx_train_examples_per_sec'], 0)} | "
                     f"{fmt(r['speedup_vs_colab'], 2)}{'x' if pd.notna(r['speedup_vs_colab']) else ''} | "
                     f"{fmt(r['colab_train_minutes_per_epoch'], 1)} | {fmt(r['rtx_train_minutes_per_epoch'], 1)} | "
                     f"{fmt(r['rtx_ms_per_example_test'], 3)} | {fmt(r['rtx_peak_gpu_mem_gb'], 2)} |")
    md = "\n".join(lines) + "\n"
    with open(f"{args.out}/colab_vs_rtx4050.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)

    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, metric, title in ((axes[0], "macro_f1", "Macro-F1"), (axes[1], "pair_consistency", "Pair consistency")):
        ax.bar(x - 0.2, df[f"colab_{metric}"], 0.4, label="Colab T4")
        ax.bar(x + 0.2, df[f"rtx_{metric}"], 0.4, label="RTX 4050 Laptop")
        ax.set_xticks(x, df["label"], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{title} (test)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("score")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(f"{args.out}/colab_vs_rtx4050.png", dpi=150)
    plt.close()
    print(f"saved {args.out}/colab_vs_rtx4050.csv, .md and .png")


if __name__ == "__main__":
    main()
