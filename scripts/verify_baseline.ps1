param(
    [string]$Python = "C:\Users\Krrish Rebba\AppData\Local\Programs\Python\Python315\python.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python. Pass -Python with a Python 3.10+ executable path."
}

Push-Location $root
try {
    $env:PYTHONPATH = (Join-Path $root "src")
    $env:TEMP = (Join-Path $root "tmp")
    $env:TMP = $env:TEMP
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

    & $Python --version
    & $Python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Python -m yukti --help
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
