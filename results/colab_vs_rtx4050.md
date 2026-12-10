## Accuracy (test split)

| Run | Macro-F1 Colab T4 | Macro-F1 RTX 4050 | Delta | Pair cons. Colab T4 | Pair cons. RTX 4050 | Delta |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.480 | 0.478 | -0.002 | 0.166 | 0.164 | -0.002 |
| L6 NLI zero-shot | 0.517 | 0.517 | -0.000 | 0.311 | 0.311 | -0.000 |
| L6 shuffled | 0.776 | 0.778 | +0.002 | 0.645 | 0.646 | +0.001 |
| L6 paired | 0.779 | 0.776 | -0.003 | 0.649 | 0.646 | -0.003 |
| L6 contrastive (lambda=0.1) | 0.779 | 0.777 | -0.002 | 0.649 | 0.648 | -0.001 |
| L6 contrastive (lambda=0.5) | 0.778 | 0.777 | -0.001 | 0.650 | 0.648 | -0.002 |
| Base MiniLM-L12 (no NLI) | 0.702 | 0.663 | -0.039 | 0.512 | 0.446 | -0.066 |

## Pair consistency, mean +/- std over 3 seeds (42, 1, 2)

| Method | Colab T4 | RTX 4050 | Delta | Within seed noise |
|---|---|---|---|---|
| L6 shuffled | 0.644 +/- 0.003 | 0.645 +/- 0.002 | +0.001 | yes |
| L6 paired | 0.649 +/- 0.000 | 0.647 +/- 0.001 | -0.002 | yes |
| L6 contrastive (lambda=0.5) | 0.651 +/- 0.002 | 0.649 +/- 0.001 | -0.002 | yes |

## Speed and memory (RTX 4050 Laptop, fp16, batch size 32)

| Run | Train ex/s Colab T4 | Train ex/s RTX 4050 | Speedup | Min/epoch Colab T4 | Min/epoch RTX 4050 | Inference ms/example RTX | Peak GPU mem (GB) |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR |  |  |  |  |  | 0.040 |  |
| L6 NLI zero-shot |  |  |  |  |  | 0.798 | 0.76 |
| L6 shuffled | 310 | 240 | 0.77x | 2.7 | 3.4 | 0.759 | 2.18 |
| L6 paired | 310 | 272 | 0.88x | 2.7 | 3.0 | 0.767 | 2.18 |
| L6 contrastive (lambda=0.1) | 310 | 263 | 0.85x | 2.7 | 3.1 | 0.750 | 2.32 |
| L6 contrastive (lambda=0.5) | 310 | 252 | 0.81x | 2.7 | 3.3 | 0.751 | 2.32 |
| Base MiniLM-L12 (no NLI) |  | 437 |  |  | 1.9 | 0.552 | 1.38 |
