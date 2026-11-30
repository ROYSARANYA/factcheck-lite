# FactCheck-Lite

Compact NLI model for claim verification (SUPPORTS / REFUTES / NOT ENOUGH INFO) on VitaminC,
with contrastive training as the core contribution. Everything runs locally; no LLM APIs.

## Setup (once)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

## Run

Run `bash run_all.sh` for everything, or run its steps one by one (recommended the first time).

| Step | Script | What it does |
|---|---|---|
| 1 | `prepare_data.py` | Downloads VitaminC, prints pair statistics, samples whole `case_id` groups (stratified by real/synthetic) into a training subset. Val/test stay full. |
| 2 | `baseline_tfidf.py` | TF-IDF + Logistic Regression with overlap features. |
| 3 | `train.py --epochs 0` | Zero-shot NLI checkpoint. Also sanity-checks the label mapping. |
| 4 | `train.py --mode shuffled/paired/contrastive` | Core experiment. |
| 5 | `train.py --model microsoft/MiniLM-L12-H384-uncased` | Ablation: no NLI pretraining. |
| 6 | `evaluate.py` | Results table, confusion matrices, F1-vs-pair-consistency plot. |
| demo | `python app.py --ckpt outputs/l6_contrastive` | Local Gradio demo. |

## Design choices (and the feedback they answer)

- **Contrastive training is the core.** `shuffled` vs `paired` vs `contrastive` isolates whether gains
  come from the loss itself or just from seeing pairs together in a batch.
- **Pair-level evaluation.** A pair = same `case_id`, same claim, different evidence, different label.
  `pair_consistency` = both members correct; `pred_flip_rate` = prediction changes across the pair.
- **NLI-pretrained start.** `cross-encoder/nli-MiniLM2-L6-H768` (MiniLMv2, SNLI+MNLI). The base
  `MiniLM-L12-H384-uncased` is kept as an ablation to report the cost honestly.
- **Pair-preserving subset.** Whole `case_id` groups only, so subsampling never breaks a pair.
  Size chosen from measured throughput (the training log prints ex/s).
- Model selection uses val macro-F1, never the pair metrics we report.

## If something breaks

- **CUDA out of memory:** `--bs 16` (or `--max_len 96`; the log prints how often evidence is truncated).
- **Zero-shot macro-F1 near 0.33:** wrong label order. Pass `--head_order contradiction,entailment,neutral`
  (match the order on the model card).
- **Quick smoke test:** `python train.py --mode contrastive --epochs 1 --limit_eval 500 --out outputs/debug`.
