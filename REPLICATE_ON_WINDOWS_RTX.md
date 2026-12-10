# FactCheck-Lite: replicating the Colab run on a Windows laptop (RTX 4050)

The original experiments were run on Google Colab (Tesla T4). This guide reruns every step,
in the same order, on a Windows 11 laptop with an **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)**,
and then compares the two platforms. It was verified end to end on that machine.

- Commands are for **PowerShell** (the default Windows terminal). Run them from the repo root.
- Colab-only steps (mounting Google Drive, `%%writefile`, `files.download`, patch cells) are not needed.
- Everything below is also automated by `run_all.ps1` (see "One command" at the end).

---

## 0. One-time setup (about 15-20 min)

1. **NVIDIA driver:** `nvidia-smi` must list the RTX GPU.
2. **Python 3.11-3.13** from python.org (not the Microsoft Store build). Check with `py -0`.
3. **Laptop power settings (important for speed):** plug in the charger, set
   *Settings > System > Power & battery > Power mode* to **Best performance**, and pick the
   Performance/Turbo mode in the laptop vendor's app. On "Balanced" the GPU was held at 1200 MHz
   and ~22 W, and training ran at ~128 ex/s instead of 240-270 ex/s.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
python -c "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `GPU: True NVIDIA GeForce RTX 4050 Laptop GPU`. If it prints `False`,
the CPU build of PyTorch was installed: get the current command from pytorch.org > Get Started
(Windows / Pip / CUDA) and rerun the `pip install torch ...` line.

- If `Activate.ps1` is blocked ("running scripts is disabled"), run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.venv\Scripts\python.exe` directly.
- Every new terminal: run `.venv\Scripts\Activate.ps1` and set `$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"` again.
- `requirements-lock.txt` lists the exact versions used for the RTX run (`pip install -r requirements-lock.txt`
  after installing torch reproduces it).

> **pandas must be < 3.** `prepare_data.py` relies on pandas 2 behaviour when it shuffles the
> `case_id` groups (`Index.to_numpy()` is a view in pandas 2 and a copy in pandas 3). With pandas 3
> the training subset comes out different (49,999 rows / 24,917 pairs instead of 49,250 / 24,545),
> so the runs would no longer be comparable with Colab. `requirements.txt` pins `pandas>=2.2,<3`.

---

## 1. Prepare the data (about 2-5 min)

```powershell
python prepare_data.py --train_size 50000
```

Downloads VitaminC from Hugging Face and builds the pair-preserving subset (seed 42). Expected
output (identical to Colab):

| Split | Rows | Contrastive pairs |
|---|---|---|
| train (full) | 370,653 | 184,660 |
| train (subset) | 49,250 | 24,545 |
| validation | 63,054 | 31,377 |
| test | 55,197 | 27,490 |

The "unauthenticated requests to the HF Hub" warning is harmless (`hf auth login` removes it).

---

## 2. Baseline + zero-shot (about 3 min)

```powershell
python baseline_tfidf.py
python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --epochs 0 --fp16 --out outputs/l6_zeroshot
```

Check: the zero-shot run prints `label -> head index: {'SUPPORTS': 1, 'REFUTES': 0, 'NOT ENOUGH INFO': 2}`
and test macro-F1 about 0.52. (About 0.33 would mean the label mapping is wrong.)

---

## 3. Main experiment: three training modes (about 10 min each)

```powershell
python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --mode shuffled --fp16 --out outputs/l6_shuffled
python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --mode paired --fp16 --out outputs/l6_paired
python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --mode contrastive --fp16 --out outputs/l6_contrastive
```

The log prints `~___ ex/s` during training and `(__ min)` per epoch; both are also saved in
`outputs/<run>/info.json` (`train_examples_per_sec`, `train_minutes`), together with the GPU name,
library versions and peak GPU memory. A `UserWarning ... lr_scheduler.step() before optimizer.step()`
on the first step is harmless (fp16 loss scaling skips that step).

Batch size 32 needs only ~2.3 GB of GPU memory, so the 6 GB card does not need `--bs 16`.

---

## 4. Ablation + stronger contrastive weight (about 17 min)

```powershell
python train.py --model microsoft/MiniLM-L12-H384-uncased --mode shuffled --lr 5e-5 --fp16 --out outputs/base_l12_shuffled
python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --mode contrastive --lambda_con 0.5 --fp16 --out outputs/l6_contrastive_lam0.5
```

The base L12 ablation (no NLI pretraining) is unstable from run to run: test macro-F1 was 0.702 on
Colab and 0.66-0.68 on the RTX, and one extra seed collapsed to a single class (0.31). See
`results/rtx4050_l12_stability/` and the README.

---

## 5. Results table + plots (about 1 min)

```powershell
python evaluate.py --split test --out results/rtx4050 --runs outputs/tfidf_lr outputs/l6_zeroshot outputs/l6_shuffled outputs/l6_paired outputs/l6_contrastive outputs/l6_contrastive_lam0.5 outputs/base_l12_shuffled
```

Saves `results/rtx4050/results_test.csv`, confusion matrices and the F1-vs-pair-consistency plot.

---

## 6. Significance tests (about 1 min)

```powershell
python significance.py outputs/l6_shuffled outputs/l6_paired
python significance.py outputs/l6_shuffled outputs/l6_contrastive_lam0.5
python significance.py outputs/l6_paired outputs/l6_contrastive_lam0.5
```

(`run_all.ps1` collects the three outputs in `results/rtx4050/significance.txt`.)

---

## 7. Two extra seeds for the three key methods (about 60 min)

```powershell
foreach ($s in 1, 2) {
    python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --mode shuffled --seed $s --fp16 --out outputs/l6_shuffled_s$s
    python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --mode paired --seed $s --fp16 --out outputs/l6_paired_s$s
    python train.py --model cross-encoder/nli-MiniLM2-L6-H768 --mode contrastive --lambda_con 0.5 --seed $s --fp16 --out outputs/l6_contrastive_lam0.5_s$s
}
```

Then the averages across the 3 seeds (42, 1, 2):

```powershell
python evaluate.py --split test --out results/rtx4050_seeds --runs outputs/l6_shuffled outputs/l6_shuffled_s1 outputs/l6_shuffled_s2 outputs/l6_paired outputs/l6_paired_s1 outputs/l6_paired_s2 outputs/l6_contrastive_lam0.5 outputs/l6_contrastive_lam0.5_s1 outputs/l6_contrastive_lam0.5_s2
python aggregate_seeds.py --results results/rtx4050_seeds/results_test.csv
```

---

## 8. Compare with Colab T4

```powershell
python compare_platforms.py
```

Reads the Colab numbers in `results/colab_t4_reference.csv` and the RTX results, and writes
`results/colab_vs_rtx4050.csv`, `.md` (tables) and `.png` (plot).

---

## 9. Demo

```powershell
python app.py --ckpt outputs/l6_contrastive_lam0.5
```

Open `http://127.0.0.1:7860`. Add `--share` for a public `gradio.live` link (Windows Defender
sometimes blocks the helper program this needs). Press **Ctrl + C** to stop.

---

## One command

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

Runs steps 1-8 in order and writes one log per step to `logs\`. Steps whose output already exists
are skipped, so it can be stopped and restarted. On the RTX 4050 the full run took about 2 hours
(13 training runs).

---

## Results from the Colab T4 run (for comparison)

Small differences (about +/-0.002) are expected on a different GPU and library versions.

| Run | Macro-F1 | Pair consistency |
|---|---|---|
| TF-IDF + LR | 0.480 | 0.166 |
| L6 NLI zero-shot | 0.517 | 0.311 |
| L6 shuffled | 0.776 | 0.645 |
| L6 paired | 0.779 | 0.649 |
| L6 contrastive (lambda=0.1) | 0.779 | 0.649 |
| L6 contrastive (lambda=0.5) | 0.778 | 0.650 |
| Base MiniLM-L12 (no NLI) | 0.702 | 0.512 |

3-seed averages (pair consistency): shuffled 0.644 +/- 0.003, paired 0.649 +/- 0.000,
contrastive lambda=0.5 0.651 +/- 0.002. Training speed on the T4: about 310 ex/s, 2.7 min/epoch.

The RTX 4050 results and the side-by-side comparison are in [README.md](README.md) and `results/`.

---

## If something goes wrong

- **CUDA out of memory:** add `--bs 16` (or `run_all.ps1 -Bs 16`) and use it for every run so they stay comparable.
- **`GPU: False`:** reinstall PyTorch with the CUDA command from pytorch.org (step 0).
- **Training much slower than ~240 ex/s:** check the power settings in step 0 (`nvidia-smi -q -d PERFORMANCE`
  shows "SW Power Cap: Active" and a low clock when the laptop is throttling the GPU).
- **Train subset is not 49,250 rows:** pandas 3 is installed; `pip install "pandas>=2.2,<3"` and rerun step 1.
- **Hugging Face download slow or rate-limited:** wait, or log in with `hf auth login`.
