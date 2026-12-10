#!/usr/bin/env bash
# Full experiment, in order (Linux / macOS / Colab). On Windows use run_all.ps1 instead.
# Each step saves to outputs/<run>/ so you can stop and resume.
set -e
L6=cross-encoder/nli-MiniLM2-L6-H768
BASE=microsoft/MiniLM-L12-H384-uncased
RES=${RES:-results/run}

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

# 5. ablation: no NLI pretraining (cost of the "lightweight base model" choice) + stronger contrastive weight
python train.py --model $BASE --mode shuffled --lr 5e-5 --fp16 --out outputs/base_l12_shuffled
python train.py --model $L6 --mode contrastive --lambda_con 0.5 --fp16 --out outputs/l6_contrastive_lam0.5

# 6. results table + plots, significance tests
python evaluate.py --split test --out $RES --runs outputs/tfidf_lr outputs/l6_zeroshot outputs/l6_shuffled \
    outputs/l6_paired outputs/l6_contrastive outputs/l6_contrastive_lam0.5 outputs/base_l12_shuffled
python significance.py outputs/l6_shuffled outputs/l6_paired
python significance.py outputs/l6_shuffled outputs/l6_contrastive_lam0.5
python significance.py outputs/l6_paired outputs/l6_contrastive_lam0.5

# 7. two extra seeds for the three key methods
for s in 1 2; do
    python train.py --model $L6 --mode shuffled --seed $s --fp16 --out outputs/l6_shuffled_s$s
    python train.py --model $L6 --mode paired --seed $s --fp16 --out outputs/l6_paired_s$s
    python train.py --model $L6 --mode contrastive --lambda_con 0.5 --seed $s --fp16 --out outputs/l6_contrastive_lam0.5_s$s
done
RUNS=""
for m in l6_shuffled l6_paired l6_contrastive_lam0.5; do RUNS="$RUNS outputs/$m outputs/${m}_s1 outputs/${m}_s2"; done
python evaluate.py --split test --out ${RES}_seeds --runs $RUNS
python aggregate_seeds.py --results ${RES}_seeds/results_test.csv
