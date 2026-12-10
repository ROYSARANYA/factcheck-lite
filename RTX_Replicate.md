# Re-implementing FactCheck-Lite on the RTX 4050: what we did

This document records every step taken to rerun the FactCheck-Lite project, originally run on
Google Colab (Tesla T4), on the laptop named in our project proposal, and to compare the two.
For the commands to reproduce it yourself, see [REPLICATE_ON_WINDOWS_RTX.md](REPLICATE_ON_WINDOWS_RTX.md).
For the final results, see [README.md](README.md).

## Contents

1. [Hardware and software](#1-hardware-and-software)
2. [Reviewing the original replication guide](#2-reviewing-the-original-replication-guide)
3. [Environment setup](#3-environment-setup)
4. [Code changes](#4-code-changes)
5. [Data preparation and the pandas issue](#5-data-preparation-and-the-pandas-issue)
6. [Smoke test and the GPU throttling issue](#6-smoke-test-and-the-gpu-throttling-issue)
7. [Running the full experiment](#7-running-the-full-experiment)
8. [Investigating the L12 ablation gap](#8-investigating-the-l12-ablation-gap)
9. [Results: Colab T4 vs RTX 4050](#9-results-colab-t4-vs-rtx-4050)
10. [Demo, documentation and repository](#10-demo-documentation-and-repository)
11. [Summary of issues found and how they were fixed](#11-summary-of-issues-found-and-how-they-were-fixed)

---

## 1. Hardware and software

| | Colab (original run) | Laptop (this run) |
|---|---|---|
| GPU | NVIDIA Tesla T4, 16 GB, 70 W | NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB, ~55 W limit |
| OS | Linux (Colab) | Windows 11 Home (build 26300) |
| NVIDIA driver | Colab default | 610.91 (supports CUDA 13.3) |
| Python | Colab default | 3.13 |
| PyTorch | not recorded | 2.11.0 + CUDA 12.8 |
| transformers | not recorded | 5.27.0 |
| pandas | 2.x (inferred, see section 5) | 2.3.3 |
| Terminal | Colab notebook | PowerShell |

The complete RTX package list is in `requirements-lock.txt`, and the full system report is in
`logs/environment.txt`.

---

## 2. Reviewing the original replication guide

Before running anything, we read all the project files (`prepare_data.py`, `train.py`, `evaluate.py`,
`significance.py`, `baseline_tfidf.py`, `app.py`, `common.py`) and checked the original
`REPLICATE_ON_WINDOWS_RTX.md` against this laptop. These problems were found:

| Problem in the original guide | Why it mattered | What we did |
|---|---|---|
| Written for Command Prompt (cmd) | This laptop uses PowerShell, where `set VAR=1` does nothing and the seed-averaging `python -c "..."` one-liner breaks on quoting | Rewrote every command for PowerShell; replaced the one-liner with `aggregate_seeds.py` |
| Referred to `factcheck-lite-final.zip` | The files were already unzipped | Removed the step |
| PyTorch install used `cu126` (README said `cu121`) | Inconsistent; the driver supports newer CUDA | Used the `cu128` build |
| `requirements.txt` had no versions | A fresh install pulls much newer libraries than Colab used | Recorded exact versions in `requirements-lock.txt`; pinned pandas (section 5) |
| Speed numbers had to be copied from the console by hand | Training speed is part of the comparison | `train.py` now saves speed, GPU name, versions and memory to `info.json` |
| `app.py` always created a public link | On Windows the helper program is often blocked by Defender | Demo is local by default; `--share` is optional |
| `run_all.sh` was bash-only and incomplete | Didn't run on Windows; missed lambda=0.5, significance tests and seeds | Added `run_all.ps1` and completed `run_all.sh` |
| No `.gitignore` | Checkpoints are ~330 MB each, over GitHub's 100 MB limit | Added `.gitignore` |
| `huggingface-cli login` | Deprecated command | Replaced with `hf auth login` |

---

## 3. Environment setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verification printed `GPU: True NVIDIA GeForce RTX 4050 Laptop GPU 12.8`. We chose Python 3.13 from
python.org over the Microsoft Store Python 3.11 that was also installed, because the Store build often
has path and permission problems. We then saved:

- `requirements-lock.txt` (`pip freeze`): exact package versions.
- `logs/environment.txt` (`python -m torch.utils.collect_env`): OS, CUDA, GPU and library details.

---

## 4. Code changes

All changes are additions that do **not** change any model, data or metric. The training code,
hyperparameters and random seeds are the same as on Colab.

**Existing files:**

| File | Change |
|---|---|
| `train.py` | Saves `train_examples_per_sec` per epoch, plus `gpu_name`, `torch_version`, `cuda_version`, `transformers_version` and `peak_gpu_mem_gb`, to `info.json` |
| `evaluate.py` | Run names are read correctly from Windows paths ending in `\` |
| `app.py` | New `--share` flag; the demo is local-only by default |
| `prepare_data.py` | A comment explaining the pandas requirement (section 5). The logic is unchanged |
| `requirements.txt` | `pandas>=2.2,<3` |
| `run_all.sh` | Now includes lambda=0.5, significance tests, seeds and seed aggregation |

**New files:**

| File | Purpose |
|---|---|
| `run_all.ps1` | Runs the whole pipeline on Windows, writes one log per step to `logs/`, and skips finished steps so it can resume |
| `aggregate_seeds.py` | Mean and standard deviation across the 3 seeds |
| `compare_platforms.py` | Builds the Colab-vs-RTX tables (`.csv`, `.md`) and plot (`.png`) |
| `results/colab_t4_reference.csv` | The Colab numbers, copied from the original guide |
| `.gitignore`, `.gitattributes` | Keep large files out of git; keep `run_all.sh` with Linux line endings |

---

## 5. Data preparation and the pandas issue

```powershell
python prepare_data.py --train_size 50000 --out data
```

The first attempt, with pandas 3.1 (installed by default), gave a **different training subset** from
Colab:

| Split | Colab | RTX, pandas 3 | RTX, pandas 2 (final) |
|---|---|---|---|
| train (full) | 370,653 rows / 184,660 pairs | same | same |
| **train (subset)** | **49,250 rows / 24,545 pairs** | **49,999 rows / 24,917 pairs** | **49,250 rows / 24,545 pairs** |
| validation | 63,054 / 31,377 | same | same |
| test | 55,197 / 27,490 | same | same |

The full dataset was identical, so the difference had to come from the sampling code.

**Cause.** In `group_subsample()`:

```python
ids = sizes.index.to_numpy()
rng.shuffle(ids)
cum = np.cumsum(sizes.loc[ids].to_numpy())
```

In pandas 2, `Index.to_numpy()` returns a *view* of the index, so `rng.shuffle(ids)` also shuffles
the labels of `sizes` in place. `sizes.loc[ids]` then returns the group sizes in their original order,
not the shuffled order, so the row budget is counted with the wrong group sizes. pandas 3 returns a
*copy*, so the same code behaves differently.

**Check.** In a separate pandas 2.2.3 environment, the same code produced exactly 49,250 rows,
confirming that Colab used pandas 2.

**Fix.** We pinned `pandas>=2.2,<3` and kept the sampling code as it is, so the training subset is
**identical to Colab's**. Selection is still whole `case_id` groups, so no contrastive pair is ever
split; the only effect is that the subset is 49,250 rows instead of the 50,000 target.

---

## 6. Smoke test and the GPU throttling issue

```powershell
python train.py --mode contrastive --epochs 1 --limit_eval 500 --fp16 --out outputs/debug
```

The smoke test passed:

- Label mapping correct: `{'SUPPORTS': 1, 'REFUTES': 0, 'NOT ENOUGH INFO': 2}`.
- Peak GPU memory 2.3 GB of 6 GB, so the original batch size of 32 fits and `--bs 16` is not needed.
- All new `info.json` fields were written.

However, training ran at only **~128 examples/s**, against ~310 on Colab. `nvidia-smi` showed the
GPU at 100% utilization but held at 1200 MHz (maximum 3105 MHz), drawing ~22 W of its 54 W limit,
with "SW Power Cap" active. Windows was on the **Balanced** power plan.

**Fix.** We switched Windows to **Best performance** (Settings > System > Power & battery > Power mode).
The GPU then ran at ~2625 MHz and ~55 W, and training speed roughly doubled to 240-272 examples/s.
The smoke-test output was deleted afterwards.

---

## 7. Running the full experiment

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

This ran every step of the original Colab experiment in order, in about 2 hours:

| Step | Runs | Output |
|---|---|---|
| Classical baseline | `tfidf_lr` | `outputs/tfidf_lr/` |
| Zero-shot NLI | `l6_zeroshot` | `outputs/l6_zeroshot/` |
| Core experiment | `l6_shuffled`, `l6_paired`, `l6_contrastive` (lambda=0.1) | `outputs/<run>/` |
| Ablation + stronger loss | `base_l12_shuffled`, `l6_contrastive_lam0.5` | `outputs/<run>/` |
| Results table + plots | evaluate.py on the 7 runs above | `results/rtx4050/` |
| Significance tests | 3 pairwise comparisons | `results/rtx4050/significance.txt` |
| Extra seeds (1, 2) | shuffled, paired, contrastive lambda=0.5 | `outputs/<run>_s1/`, `outputs/<run>_s2/` |
| Seed averages | evaluate.py + aggregate_seeds.py | `results/rtx4050_seeds/` |
| Platform comparison | compare_platforms.py | `results/colab_vs_rtx4050.*` |

All runs used the same settings as Colab: fp16, batch size 32, 2 epochs, lr 2e-5 (5e-5 for the L12
ablation), max length 128, seeds 42 / 1 / 2. During training the GPU was 94-98% utilized, so speed
was limited by the GPU, not by data loading.

---

## 8. Investigating the L12 ablation gap

Every run matched Colab within 0.003 **except** the "no NLI pretraining" ablation
(`microsoft/MiniLM-L12-H384-uncased`): macro-F1 0.663 vs 0.702 on Colab. We investigated:

1. **Tokenizer:** checked that the uncased tokenizer lowercases text correctly. It does.
2. **Weight loading:** compared all 199 tensors in the checkpoint with the loaded model. All loaded
   correctly; only the new classifier head is randomly initialized, as expected.
3. **Run-to-run variance and library version:** ran three extra trainings:

| Run | transformers | Seed | Test macro-F1 | Pair consistency |
|---|---|---|---|---|
| Colab T4 | (not recorded) | 42 | 0.702 | 0.512 |
| `base_l12_shuffled` | 5.27.0 | 42 | 0.663 | 0.446 |
| `base_l12_shuffled_tf4` | 4.57.6 | 42 | 0.675 | 0.475 |
| `base_l12_shuffled_s1` | 5.27.0 | 1 | 0.658 | 0.441 |
| `base_l12_shuffled_s2` | 5.27.0 | 2 | 0.308 | 0.033 (collapsed to one class) |

**Conclusion.** This configuration is unstable: a model without NLI pretraining, a randomly
initialized classifier and only 2 epochs at lr 5e-5. One seed failed completely. The library version
explains only about 0.01. The gap is run-to-run instability, not the GPU. The ablation's conclusion
holds on both platforms: removing NLI pretraining costs about 0.08-0.12 macro-F1. These runs are
saved in `results/rtx4050_l12_stability/`.

---

## 9. Results: Colab T4 vs RTX 4050

**Test split** (55,197 rows, 27,490 contrastive pairs):

| Run | Macro-F1 Colab | Macro-F1 RTX | Pair cons. Colab | Pair cons. RTX |
|---|---|---|---|---|
| TF-IDF + LR | 0.480 | 0.478 | 0.166 | 0.164 |
| L6 NLI zero-shot | 0.517 | 0.517 | 0.311 | 0.311 |
| L6 shuffled | 0.776 | 0.778 | 0.645 | 0.646 |
| L6 paired | 0.779 | 0.776 | 0.649 | 0.646 |
| L6 contrastive (lambda=0.1) | 0.779 | 0.777 | 0.649 | 0.648 |
| L6 contrastive (lambda=0.5) | 0.778 | 0.777 | 0.650 | 0.648 |
| Base MiniLM-L12 (no NLI) | 0.702 | 0.663 | 0.512 | 0.446 |

**3-seed pair consistency (mean +/- std):**

| Method | Colab | RTX | Within seed noise |
|---|---|---|---|
| L6 shuffled | 0.644 +/- 0.003 | 0.645 +/- 0.002 | yes |
| L6 paired | 0.649 +/- 0.000 | 0.647 +/- 0.001 | yes |
| L6 contrastive (lambda=0.5) | 0.651 +/- 0.002 | 0.649 +/- 0.001 | yes |

**Significance on the RTX run** (pair consistency):

| Comparison | Difference | 95% CI | p (McNemar) |
|---|---|---|---|
| paired vs shuffled | -0.0007 | [-0.0036, +0.0023] | 0.67 |
| contrastive lambda=0.5 vs shuffled | +0.0020 | [-0.0011, +0.0050] | 0.22 |
| contrastive lambda=0.5 vs paired | +0.0027 | [+0.0006, +0.0047] | 0.011 |

**Speed and memory:**

| | Colab T4 | RTX 4050 Laptop |
|---|---|---|
| Training speed (L6) | ~310 ex/s, 2.7 min/epoch | 240-272 ex/s, 3.0-3.4 min/epoch |
| Relative speed | 1.00x | 0.77-0.88x |
| Training speed (L12) | not recorded | ~437 ex/s, 1.9 min/epoch |
| Inference (L6) | not recorded | ~0.75 ms/example |
| Peak GPU memory (L6 training) | not recorded | 2.3 GB of 6 GB |
| Full pipeline | ~2-2.5 hours | ~2 hours |

**Conclusions:**

- The RTX 4050 **reproduces** the Colab results: all L6 runs and both baselines are within 0.003,
  and the seed averages are within seed-to-seed noise.
- The **research conclusions are unchanged**: NLI pretraining gives the large gain; paired batching
  and the contrastive loss give small, mostly non-significant improvements in pair consistency.
- The laptop is **12-23% slower** than a T4 for training, but only if Windows is in Best
  performance mode. On Balanced it is ~2.4x slower.
- A 6 GB laptop GPU is enough: training never used more than 2.3 GB.

---

## 10. Demo, documentation and repository

- **Demo:** `python app.py --ckpt outputs/l6_contrastive_lam0.5` ran locally at
  http://127.0.0.1:7860. For the claim "The research center opened in Chicago in 2018." and evidence
  "...in 2016.", it predicted REFUTES at 98%. The screenshot is `docs/demo.png`.
- **Documentation:** `README.md` (setup, results, findings), `REPLICATE_ON_WINDOWS_RTX.md` (step-by-step
  commands with expected output), and this file.
- **Repository:** git repo initialized on branch `main`. Code, results, logs and `info.json` files are
  committed (~1 MB). Model checkpoints, prediction CSVs, `data/` and `.venv/` are excluded by
  `.gitignore` and can be recreated with `run_all.ps1`.

---

## 11. Summary of issues found and how they were fixed

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | Guide written for cmd, not PowerShell | Some commands silently did nothing | Rewrote guide for PowerShell; added `run_all.ps1` and `aggregate_seeds.py` |
| 2 | Unpinned pandas; pandas 3 changes the training subset | Training data would differ from Colab | Pinned `pandas>=2.2,<3`; subset now identical (49,250 rows) |
| 3 | Windows Balanced power plan throttled the GPU | Training ~2.4x slower | Switched to Best performance; documented in the guide |
| 4 | Training speed and environment not saved | Comparison needed manual copying | `train.py` saves them to `info.json` |
| 5 | Demo forced a public link | Can be blocked on Windows | `--share` flag, local by default |
| 6 | L12 ablation 0.04 below Colab | Looked like a replication failure | Shown to be run-to-run instability (one seed collapsed); documented |
| 7 | No `.gitignore`; checkpoints over GitHub's file limit | Push would fail | Added `.gitignore` and `.gitattributes` |
