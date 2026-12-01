# Optional Physical-ML Environment Gate

The dependency-free governance baseline is the supported default. Physical
LoRA work is optional and must use a separate environment so it cannot alter
the governance CLI's zero-dependency contract.

## Observed local gate — 2026-11-28

`nvidia-smi` and the corrected `yukti diagnose` report an NVIDIA GeForce RTX
3050 Laptop GPU with 4,096 MiB total VRAM, approximately 3,242 MiB free at
measurement, driver 566.07, and CUDA driver support 12.7. Disk capacity is
101.91 GB free and passes the 20 GB project budget. The Python 3.15.2 baseline
has no PyTorch installed, so `cuda_available` remains false until a separate ML
environment installs a compatible CUDA-enabled PyTorch wheel. No physical LoRA
install or run is claimed.

## Inherited dependency scope

The retired RM scripts require `torch`, `transformers`, `accelerate`,
`bitsandbytes`, `peft`, `trl`, `datasets`, and `numpy`. Its requirements were
unversioned and must not be treated as reproducible.

## Required pre-install evidence

1. Run `yukti diagnose` on the target training machine and record GPU name,
   free VRAM, disk space, operating system, and CUDA driver/runtime.
2. Select matching PyTorch CUDA wheels using the official PyTorch selector for
   that machine; record exact package versions and wheel index URL in a new
   `requirements-ml.lock` file.
3. Create an isolated virtual environment. Do not install ML packages into the
   dependency-free baseline interpreter.
4. Install the lock, run import/version checks, load the local 135M model
   read-only, and measure memory before attempting a Yukti training run.
5. Only then replace simulated adaptation metrics with an audited physical run.

## Current limitation

No `requirements-ml.lock` exists yet because compatible PyTorch, Transformers,
PEFT, TRL, and bitsandbytes versions have not been validated together on this
GPU. Pinning the whole stack before the isolated import/read-only load gate
would be a guess and could break the 4 GB-VRAM constraint.

## Isolated environment status

The original ignored `.venv-ml` environment inside the OneDrive-synced project
folder was unsuitable for the 2.6 GB wheel: repeated pip processes were
interrupted or left files locked. The working replacement is the isolated
non-synced environment `C:\Users\Krrish Rebba\.venvs\yukti-ml`.

The official `torch==2.14.0+cu126` wheel is installed there with NumPy. CUDA
validation passed: PyTorch 2.14.0+cu126 reports `cuda_available=True` on the
RTX 3050 Laptop GPU, with approximately 3.3 GB free at measurement. The rest
of the physical training stack (including data-runner integration and optional
TRL/bitsandbytes choices) is not installed or validated yet.

PEFT 0.22.0 and Accelerate 1.16.0 are now validated for adapter attachment.
An r=8, alpha-16 adapter targeting `q_proj` and `v_proj` attached successfully
to the local 135M model (460,800 trainable parameters, 0.3414% of the model).
Actual optimizer steps, checkpoint writes, and retention evaluation are still
pending and must remain separately measured.

`requirements-ml.lock` pins the verified PyTorch/Transformers model-load base.
It is intentionally not presented as a full training lock until PEFT, TRL, and
bitsandbytes are installed and validated.

## Environment incident and retained workaround

This setup encountered two situational Windows/Codex issues that future ML
milestones must preserve:

1. Foreground pip calls were interrupted after download/unpack, leaving stale
installer processes and partial package trees. The 2.6 GB Torch wheel was
successfully transferred through Windows BITS, then installed from its local
file. Do not start concurrent pip installs; inspect/stop only exact stale
installer processes before repairing an environment.
2. The OneDrive-synced project `.venv-ml` suffered file locks during the large
wheel install. Use the external `C:\Users\Krrish Rebba\.venvs\yukti-ml`
environment for ML binaries, leaving the repository baseline dependency-free.
3. Transformers 5.24.1 on this Python/Windows environment crashed during
threaded checkpoint materialization. Set `HF_DEACTIVATE_ASYNC_LOAD=true` for
local model loads; sequential load passed the read-only CUDA gate.

These are environment workarounds, not general claims about CUDA, PyTorch, or
OneDrive. Recheck them after changing Python, Torch, Transformers, Windows, or
the storage location.

Use `scripts/run_ml_pipeline.ps1` for physical-ML commands. It invokes only
the selected isolated environment and refuses to silently run an ML command on
CPU when CUDA-enabled PyTorch is unavailable. Pass `-MlPython` or set
`YUKTI_ML_PYTHON` to override the default interpreter.

After the BITS transfer completes and is finalized, run
`scripts/complete_ml_setup.ps1`. It installs the locally downloaded wheel into
`.venv-ml` and invokes the GPU-only diagnostic; it performs no new download.
