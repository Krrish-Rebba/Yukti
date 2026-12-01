[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$MlPython = $env:YUKTI_ML_PYTHON,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$YuktiArgs
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = if ($MlPython) { $MlPython } else { "C:\Users\Krrish Rebba\.venvs\yukti-ml\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "ML environment not found: $python. Set -MlPython or YUKTI_ML_PYTHON to the isolated ML interpreter."
}

Push-Location $root
try {
    $env:PYTHONPATH = (Join-Path $root "src")
    $env:HF_DEACTIVATE_ASYNC_LOAD = "true"
    & $python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch is not installed in the selected ML environment; complete the isolated CUDA installation first." }
    & $python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) { throw "CUDA-enabled PyTorch is not ready in the selected ML environment; do not run physical ML on CPU." }
    & $python -c "import torch; print(torch.cuda.get_device_name(0))"
    & $python -m yukti @YuktiArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
