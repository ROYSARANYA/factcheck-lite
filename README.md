# FactCheck-Lite

Compact NLI model for claim verification (SUPPORTS / REFUTES / NOT ENOUGH INFO) on
[VitaminC](https://huggingface.co/datasets/tals/vitaminc), with contrastive training as the core
contribution. Everything runs locally on a small model (82M parameters); no LLM APIs.

The experiments were first run on Google Colab (Tesla T4) and then replicated end to end on the
laptop named in the project proposal, an **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)**. Both sets of
results are compared below.

**Team:** Likith Goshike, Saranya Roy, Suraj Rao, Chaithanya Sai Musalreddy ·
MSML 641 (Natural Language Processing), University of Maryland, Fall 2026

![Demo](docs/demo.png)

## Setup (once)

Windows (PowerShell), as used for the RTX 4050 run:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must print True
```

Linux / macOS / Colab: same commands with `python -m venv .venv && source .venv/bin/activate`.
`requirements-lock.txt` holds the exact versions of the RTX run. **pandas must stay below 3**
(see "Reproducibility notes").

## Run

`powershell -ExecutionPolicy Bypass -File run_all.ps1` runs everything on Windows (`bash run_all.sh`
elsewhere), writing one log per step to `logs/`. Steps whose output exists are skipped, so it can be
stopped and resumed. [REPLICATE_ON_WINDOWS_RTX.md](REPLICATE_ON_WINDOWS_RTX.md) walks through the
same steps one by one with the expected output of each.

| Step | Script | What it does |
|---|---|---|
| 1 | `prepare_data.py` | Downloads VitaminC, prints pair statistics, samples whole `case_id` groups (stratified by real/synthetic) into a training subset. Val/test stay full. |
| 2 | `baseline_tfidf.py` | TF-IDF + Logistic Regression with overlap features. |
| 3 | `train.py --epochs 0` | Zero-shot NLI checkpoint. Also sanity-checks the label mapping. |
| 4 | `train.py --mode shuffled/paired/contrastive` | Core experiment. |
| 5 | `train.py --model microsoft/MiniLM-L12-H384-uncased` | Ablation: no NLI pretraining. Plus contrastive with `--lambda_con 0.5`. |
| 6 | `evaluate.py`, `significance.py` | Results table, confusion matrices, F1-vs-pair-consistency plot; paired bootstrap + McNemar. |
| 7 | `train.py --seed 1/2`, `aggregate_seeds.py` | Two extra seeds for the three key methods; mean and std. |
| 8 | `compare_platforms.py` | Colab T4 vs RTX 4050 tables and plot. |
| 9 | `error_analysis.py` | Pair consistency by edit type (number/date, name/entity, other wording) + failure examples. |
| demo | `python app.py --ckpt outputs/l6_contrastive_lam0.5` | Local Gradio demo at http://127.0.0.1:7860 (`--share` for a public link). |

## Design choices

- **Contrastive training is the core.** `shuffled` vs `paired` vs `contrastive` isolates whether gains
  come from the loss itself or just from seeing pairs together in a batch.
- **Pair-level evaluation.** A pair = same `case_id`, same claim, different evidence, different label.
  `pair_consistency` = both members correct; `pred_flip_rate` = prediction changes across the pair.
- **NLI-pretrained start.** `cross-encoder/nli-MiniLM2-L6-H768` (MiniLMv2, SNLI+MNLI). The base
  `MiniLM-L12-H384-uncased` is kept as an ablation to report the cost honestly.
- **Pair-preserving subset.** Whole `case_id` groups only, so subsampling never breaks a pair.
  Size chosen from measured throughput (the training log prints ex/s).
- Model selection uses val macro-F1, never the pair metrics we report.

## Results: Colab T4 vs RTX 4050 Laptop

Test split (55,197 rows, 27,490 contrastive pairs). Same code, data subset, seeds and hyperparameters
(fp16, batch size 32, 2 epochs). Full tables: [results/colab_vs_rtx4050.md](results/colab_vs_rtx4050.md);
per-run metrics: [results/rtx4050/results_test.csv](results/rtx4050/results_test.csv).

| Run | Macro-F1 T4 | Macro-F1 RTX | Pair cons. T4 | Pair cons. RTX |
|---|---|---|---|---|
| TF-IDF + LR | 0.480 | 0.478 | 0.166 | 0.164 |
| L6 NLI zero-shot | 0.517 | 0.517 | 0.311 | 0.311 |
| L6 shuffled | 0.776 | 0.778 | 0.645 | 0.646 |
| L6 paired | 0.779 | 0.776 | 0.649 | 0.646 |
| L6 contrastive (lambda=0.1) | 0.779 | 0.777 | 0.649 | 0.648 |
| L6 contrastive (lambda=0.5) | 0.778 | 0.777 | 0.650 | 0.648 |
| Base MiniLM-L12 (no NLI) | 0.702 | 0.663 | 0.512 | 0.446 |

![Colab T4 vs RTX 4050](results/colab_vs_rtx4050.png)

**3 seeds (42, 1, 2), mean +/- std** ([results/rtx4050_seeds/seed_summary.csv](results/rtx4050_seeds/seed_summary.csv)):

| Method | Pair cons. T4 | Pair cons. RTX | Macro-F1 RTX |
|---|---|---|---|
| L6 shuffled | 0.644 +/- 0.003 | 0.645 +/- 0.002 | 0.777 +/- 0.001 |
| L6 paired | 0.649 +/- 0.000 | 0.647 +/- 0.001 | 0.777 +/- 0.001 |
| L6 contrastive (lambda=0.5) | 0.651 +/- 0.002 | 0.649 +/- 0.001 | 0.778 +/- 0.002 |

**Significance on the RTX run** ([results/rtx4050/significance.txt](results/rtx4050/significance.txt)),
pair consistency, paired bootstrap 95% CI and exact McNemar:

| Comparison | Diff | 95% CI | p |
|---|---|---|---|
| paired vs shuffled | -0.0007 | [-0.0036, +0.0023] | 0.67 |
| contrastive lambda=0.5 vs shuffled | +0.0020 | [-0.0011, +0.0050] | 0.22 |
| contrastive lambda=0.5 vs paired | +0.0027 | [+0.0006, +0.0047] | 0.011 |

**Speed and memory** (from `outputs/<run>/info.json`):

| | Colab T4 | RTX 4050 Laptop |
|---|---|---|
| Training, L6 runs | ~310 ex/s, 2.7 min/epoch | 240-272 ex/s, 3.0-3.4 min/epoch (0.77-0.88x) |
| Training, base L12 | not recorded | ~437 ex/s, 1.9 min/epoch |
| Inference, L6 (batch 128) | not recorded | ~0.75 ms/example |
| Peak GPU memory, L6 training | not recorded | 2.3 GB of 6 GB |

### What the comparison shows

- **The RTX 4050 reproduces the Colab results.** Every L6 run and both baselines are within 0.003
  of Colab, and the 3-seed means of pair consistency differ by at most 0.002, inside the seed-to-seed
  spread on either platform. Differences of this size are expected from non-deterministic GPU
  kernels and newer library versions.
- **The conclusions are the same on both GPUs.** NLI pretraining is the big win (zero-shot 0.517 to
  fine-tuned ~0.777). Paired batching and the contrastive loss change pair consistency only in the
  third decimal; on the RTX run only contrastive lambda=0.5 vs paired is significant (p = 0.011),
  and contrastive vs the shuffled baseline is not.
- **The no-NLI ablation is unstable, which explains its gap.** The base MiniLM-L12 run scored 0.663
  vs 0.702 on Colab. Extra runs ([results/rtx4050_l12_stability/](results/rtx4050_l12_stability/results_test.csv))
  gave 0.658 (seed 1), 0.308 (seed 2, training collapsed to one class) and 0.675 (seed 42 with
  `transformers` 4.57 instead of 5.27). All pretrained weights load correctly, so this is run-to-run
  instability of a model trained from a random classifier head for only 2 epochs, not a hardware
  effect. The ablation's conclusion (no NLI pretraining costs ~0.08-0.12 macro-F1) holds on both GPUs.
- **The laptop is ~12-23% slower than a T4 for training**, with the GPU at 95-98% utilisation (so
  the model is GPU-bound, not data-bound). It must run in Windows "Best performance" mode: on
  "Balanced" the GPU was capped at ~1200 MHz / 22 W and training ran at only ~128 ex/s.

### Reproducibility notes

- **pandas < 3 is required** to get the same training subset as Colab. In `prepare_data.py`,
  `sizes.index.to_numpy()` is a view in pandas 2, so `rng.shuffle(ids)` also reorders the index and the
  row budget is counted with unshuffled group sizes. Selection is still whole-group (pairs are never
  split), but the subset differs by pandas version: 49,250 rows / 24,545 pairs with pandas 2 (Colab and
  this run) vs 49,999 / 24,917 with pandas 3. `requirements.txt` pins `pandas>=2.2,<3`.
- RTX environment: Windows 11, Python 3.13, PyTorch 2.11.0+cu128, transformers 5.27.0, pandas 2.3.3
  (`logs/environment.txt`, `requirements-lock.txt`). The Colab library versions were not recorded.

## Error analysis: which edits are hardest?

`python error_analysis.py --runs outputs/tfidf_lr outputs/base_l12_shuffled outputs/l6_shuffled outputs/l6_contrastive_lam0.5`

Pair consistency on the test pairs (RTX 4050 run), split by what changed between the two evidence
versions (heuristic tagging on the changed tokens, so categories are approximate):

| Edit type | Share of pairs | TF-IDF | Base L12 | L6 shuffled | L6 contrastive (λ=0.5) |
|---|---|---|---|---|---|
| Number / date | 47.7% | 0.152 | 0.371 | 0.590 | 0.596 |
| Name / entity | 34.7% | 0.187 | 0.561 | 0.730 | 0.731 |
| Other wording | 17.7% | 0.148 | 0.422 | 0.637 | 0.630 |
| All pairs | 100% | 0.164 | 0.446 | 0.646 | 0.648 |

Number/date edits are both the most common and the hardest (about 13 points below name edits), and
they are where contrastive training helps most. Typical failures need quantity reasoning, e.g. a claim
about "more than 50 people" against evidence saying "more than 100" (not enough info) vs "more than 50" (supports).

## Repository layout

```
*.py                      pipeline scripts (see "Run")
run_all.ps1 / run_all.sh  full pipeline (Windows / bash)
results/
  colab_t4_reference.csv  Colab T4 numbers (from the original run)
  rtx4050/                RTX results table, confusion matrices, plots, significance tests
  rtx4050_seeds/          3-seed results and seed_summary.csv
  rtx4050_l12_stability/  extra runs of the no-NLI ablation
  colab_vs_rtx4050.*      platform comparison (csv, md, png)
outputs/<run>/info.json   per-run config, training history, speed, GPU and library versions
logs/                     console log of every step + environment.txt
docs/demo.png             demo screenshot
```

Model checkpoints (`outputs/<run>/best/`, ~330 MB each), per-example predictions and `data/` are not
committed; `run_all.ps1` recreates them.

## If something breaks

- **CUDA out of memory:** `--bs 16` (or `--max_len 96`; the log prints how often evidence is truncated).
- **Zero-shot macro-F1 near 0.33:** wrong label order. Pass `--head_order contradiction,entailment,neutral`
  (match the order on the model card).
- **Quick smoke test:** `python train.py --mode contrastive --epochs 1 --limit_eval 500 --out outputs/debug`.

## References

- Schuster, T., Fisch, A., & Barzilay, R. (2021). *Get Your Vitamin C! Robust Fact Verification with
  Contrastive Evidence.* NAACL. Dataset: [tals/vitaminc](https://huggingface.co/datasets/tals/vitaminc)
- Khosla, P. et al. (2020). *Supervised Contrastive Learning.* NeurIPS.
- NLI checkpoint: [cross-encoder/nli-MiniLM2-L6-H768](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768)

## License

MIT (see [LICENSE](LICENSE)).

