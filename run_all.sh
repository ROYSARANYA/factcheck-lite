#!/usr/bin/env bash
# Full experiment, in order. Each step saves to outputs/<run>/ so you can stop and resume.
set -e
L6=cross-encoder/nli-MiniLM2-L6-H768
BASE=microsoft/MiniLM-L12-H384-uncased

# 1. data (pair-preserving subset; val/test kept in full)
python prepare_data.py --train_size 50000 --out data

# 2. classical baseline
python baseline_tfidf.py --out outputs/tfidf_lr

# 3. NLI checkpoint zero-shot (no training) -- sanity check the label mapping:
#    macro-F1 should be clearly above chance (0.33). If it's not, the mapping is wrong.
python train.py --model $L6 --epochs 0 --fp16 --out outputs/l6_zeroshot

# 4. core comparison: same model + data, only batching/loss change
python train.py --model $L6 --mode shuffled    --fp16 --out outputs/l6_shuffled
python train.py --model $L6 --mode paired      --fp16 --out outputs/l6_paired
python train.py --model $L6 --mode contrastive --fp16 --out outputs/l6_contrastive

# 5. ablation: no NLI pretraining (cost of the "lightweight base model" choice)
python train.py --model $BASE --mode shuffled --lr 5e-5 --fp16 --out outputs/base_l12_shuffled

# 6. results table + plots
python evaluate.py --split test --runs outputs/tfidf_lr outputs/l6_zeroshot outputs/l6_shuffled \
    outputs/l6_paired outputs/l6_contrastive outputs/base_l12_shuffled
