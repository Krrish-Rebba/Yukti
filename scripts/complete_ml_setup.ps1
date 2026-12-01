$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = "C:\Users\Krrish Rebba\.venvs\yukti-ml\Scripts\python.exe"
$wheel = Join-Path $root "tmp\torch-2.14.0+cu126-cp315-cp315-win_amd64.whl"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "ML environment not found: $python"
}
if (-not (Test-Path -LiteralPath $wheel -PathType Leaf)) {
    throw "CUDA PyTorch wheel is not ready: $wheel"
}

& $python -m pip install $wheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& (Join-Path $PSScriptRoot "run_ml_pipeline.ps1") diagnose
exit $LASTEXITCODE
