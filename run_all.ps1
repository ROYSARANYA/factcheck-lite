# Full experiment on Windows (PowerShell), in order. Each step writes logs\<step>.log.
# Steps whose output already exists are skipped, so the script can be stopped and rerun.
#
# Usage (from the repo root, venv activated or not):
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Bs 16   # only if CUDA runs out of memory

param([int]$Bs = 32)

# Hugging Face prints warnings to stderr; with "Stop", PowerShell 5.1 would abort on them.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONIOENCODING = "utf-8"
$Py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
New-Item -ItemType Directory -Force logs, results | Out-Null

$L6 = "cross-encoder/nli-MiniLM2-L6-H768"
$BASE = "microsoft/MiniLM-L12-H384-uncased"

function Invoke-Step([string]$Name, [string]$Done, [string[]]$PyArgs) {
    if ($Done -and (Test-Path $Done)) {
        Write-Host "== skip $Name ($Done exists)"
        return
    }
    Write-Host "== $Name : python $($PyArgs -join ' ')"
    $log = Join-Path $PSScriptRoot "logs\$Name.log"
    $writer = New-Object System.IO.StreamWriter($log, $false, (New-Object System.Text.UTF8Encoding($false)))
    try {
        & $Py -u @PyArgs 2>&1 | ForEach-Object {
            # stderr lines arrive as ErrorRecords; their text is in TargetObject
            $line = if ($_ -is [System.Management.Automation.ErrorRecord]) { "$($_.TargetObject)" } else { "$_" }
            Write-Host $line
            $writer.WriteLine($line)
            $writer.Flush()
        }
    } finally {
        $writer.Close()
    }
    if ($LASTEXITCODE -ne 0) {
        throw "step '$Name' failed with exit code $LASTEXITCODE (see $log)"
    }
}

function Invoke-Train([string]$Out, [string[]]$Extra) {
    Invoke-Step $Out "outputs\$Out\info.json" (@("train.py") + $Extra + @("--fp16", "--bs", "$Bs", "--out", "outputs/$Out"))
}

# 1. data (pair-preserving subset; val/test kept in full)
Invoke-Step "prepare_data" "data\test.jsonl" @("prepare_data.py", "--train_size", "50000", "--out", "data")

# 2. classical baseline
Invoke-Step "tfidf_lr" "outputs\tfidf_lr\info.json" @("baseline_tfidf.py", "--out", "outputs/tfidf_lr")

# 3. NLI checkpoint zero-shot; macro-F1 near 0.33 would mean a wrong label mapping
Invoke-Train "l6_zeroshot" @("--model", $L6, "--epochs", "0")

# 4. core comparison: same model + data, only batching/loss change
Invoke-Train "l6_shuffled" @("--model", $L6, "--mode", "shuffled")
Invoke-Train "l6_paired" @("--model", $L6, "--mode", "paired")
Invoke-Train "l6_contrastive" @("--model", $L6, "--mode", "contrastive")

# 5. ablation (no NLI pretraining) + stronger contrastive weight
Invoke-Train "base_l12_shuffled" @("--model", $BASE, "--mode", "shuffled", "--lr", "5e-5")
Invoke-Train "l6_contrastive_lam0.5" @("--model", $L6, "--mode", "contrastive", "--lambda_con", "0.5")

# 6. results table + plots, significance tests
$Main = "tfidf_lr", "l6_zeroshot", "l6_shuffled", "l6_paired", "l6_contrastive", "l6_contrastive_lam0.5", "base_l12_shuffled"
Invoke-Step "evaluate_rtx4050" "" (@("evaluate.py", "--split", "test", "--out", "results/rtx4050", "--runs") + ($Main | ForEach-Object { "outputs/$_" }))

$Sig = @()
foreach ($p in @(@("l6_shuffled", "l6_paired"), @("l6_shuffled", "l6_contrastive_lam0.5"), @("l6_paired", "l6_contrastive_lam0.5"))) {
    $name = "significance_$($p[0])_vs_$($p[1])"
    Invoke-Step $name "" @("significance.py", "outputs/$($p[0])", "outputs/$($p[1])")
    $Sig += "### $($p[0]) (A) vs $($p[1]) (B)"
    $Sig += Get-Content "logs\$name.log"
    $Sig += ""
}
$Sig | Set-Content -Encoding UTF8 "results\rtx4050\significance.txt"

# 7. two extra seeds for the three key methods
foreach ($s in 1, 2) {
    Invoke-Train "l6_shuffled_s$s" @("--model", $L6, "--mode", "shuffled", "--seed", "$s")
    Invoke-Train "l6_paired_s$s" @("--model", $L6, "--mode", "paired", "--seed", "$s")
    Invoke-Train "l6_contrastive_lam0.5_s$s" @("--model", $L6, "--mode", "contrastive", "--lambda_con", "0.5", "--seed", "$s")
}
$SeedRuns = foreach ($m in "l6_shuffled", "l6_paired", "l6_contrastive_lam0.5") { "outputs/$m", "outputs/${m}_s1", "outputs/${m}_s2" }
Invoke-Step "evaluate_rtx4050_seeds" "" (@("evaluate.py", "--split", "test", "--out", "results/rtx4050_seeds", "--runs") + $SeedRuns)
Invoke-Step "aggregate_seeds" "" @("aggregate_seeds.py", "--results", "results/rtx4050_seeds/results_test.csv")

# 8. Colab T4 vs RTX 4050
Invoke-Step "compare_platforms" "" @("compare_platforms.py")

Write-Host "`nDone. Demo: python app.py --ckpt outputs/l6_contrastive_lam0.5"
