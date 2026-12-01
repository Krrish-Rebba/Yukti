# Yukti

Yukti is a local-first research prototype for deciding what information should
become persistent model knowledge. It keeps candidate information separate
from approved long-term memory and records each governance decision.

## End goal and completion status

**End goal:** deliver a reproducible, local-first continuous-learning system
for a 4 GB VRAM / 20 GB storage environment. The system must admit only
traceable, human-approved knowledge into adaptation; evaluate each resulting
adapter for retention; and support audited promotion and rollback.

**Current completion: approximately 80% of the ten-step roadmap.** Steps 1–8
are implemented: requirements, provenance-aware intake, multi-factor triage,
human review, approved-data export, resource preflight, model versioning, and
rollback. The remaining work is to connect the governed workflow to a
physical, reproducible LoRA training/evaluation run, complete release-readiness
verification, and package the final report. This percentage is a roadmap
assessment, not a claim that every research question has been validated.

## Current prototype

The first milestone is a small, inspectable governance and memory core. It uses
only Python's standard library and SQLite, so it can be developed without
downloading a model or consuming the project's 20 GB storage allowance.

The local model snapshots and prior RM experiment artifacts are stored under
`models/base/` and `legacy/rm/`; their provenance and hashes are recorded in
`ASSET_RELOCATION.md`. They remain optional for the standard-library governance
CLI.

- Capture candidate knowledge with source and trust metadata.
- Run transparent, configurable checks for missing evidence, low trust,
  duplicates, and possible contradictions.
- Review candidates explicitly; approval is required before promotion to
  long-term memory.
- Search working and long-term memory and inspect an append-only decision log.

These checks are triage signals, not proof that a claim is true or safe. The
initial contradiction check is deliberately conservative and lexical; human
review remains in the loop. Model adaptation, benchmark gates, model
versioning, and rollback are planned milestones and are not yet implemented.

## Requirements

- Python 3.15.2 (the verified local baseline; the package metadata accepts
  Python 3.10+)
- No third-party packages for the governance CLI
- Default SQLite database: `data/yukti.sqlite3` (created on first use)

The database can be placed elsewhere with `--db`. Do not put secrets or
sensitive personal data in it unless you have reviewed the storage and backup
requirements for your environment.

## Quick start

From the repository root:

```powershell
$python = "C:\Users\Krrish Rebba\AppData\Local\Programs\Python\Python315\python.exe"
& $python --version
```

The module is under `src`; run it directly without installing:

```powershell
$python = "C:\Users\Krrish Rebba\AppData\Local\Programs\Python\Python315\python.exe"
$env:PYTHONPATH = "src"
& $python -m yukti --help
& $python -m yukti add --text "Example fact to review" --source "https://example.org/page" --evidence "Section 1" --trust 0.8
& $python -m yukti list
& $python -m yukti review 1 --decision approve --by "researcher"
& $python -m yukti promote 1
& $python -m yukti search "Example fact"
```

Use `--db path\to\file.sqlite3` on every command to choose a database. The
default database and generated data are ignored by Git.

## Baseline verification

The governance core has no third-party runtime dependencies. From the repository
root, run the repeatable baseline check (it uses the verified local Python 3.15.2
path and workspace-local temporary files, avoiding a restricted system temp
directory):

```powershell
.\scripts\verify_baseline.ps1
```

If Python is installed elsewhere, provide its executable explicitly:

```powershell
.\scripts\verify_baseline.ps1 -Python "D:\Tools\Python\python.exe"
```

The script checks the interpreter, runs the full unit-test suite, and confirms
the CLI loads. It neither installs packages nor modifies governed data.

## CPU and GPU execution

The governance database, policy checks, review workflow, backups, and tests use
the CPU: they are lightweight SQLite/text operations, so GPU use would add
overhead rather than speed them up. Physical model loading and LoRA adaptation
must use the GPU when the isolated ML environment has CUDA-enabled PyTorch.
This machine uses `C:\Users\Krrish Rebba\.venvs\yukti-ml` because a large
binary wheel could not be installed reliably in the OneDrive-synced project
folder. Run physical commands through the wrapper, which refuses to fall back
silently to CPU:

```powershell
.\scripts\run_ml_pipeline.ps1 diagnose
.\scripts\run_ml_pipeline.ps1 train --version v1 --dry-run
```

See `OPTIONAL_ML_ENVIRONMENT.md` for the current isolated-environment state.

## Disk and hardware budget

The first milestone has no model weights and uses negligible disk space. This
keeps the prototype well below the 20 GB project budget while we establish and
evaluate governance behavior. When adding local models, select and measure
their on-disk footprint before downloading; model caches and duplicate
checkpoints must count toward the same budget. The reported 4 GB GPU memory
also means training should be an optional, later milestone using a small model
and adapter-only updates.

## Roadmap

See [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) for the detailed
10-step plan, deliverables, exit gates, final verification matrix, and report
requirements. Track project actions and observed results in
[LOGBOOK.md](LOGBOOK.md); add an entry as work is performed.
The current requirements baseline and open decisions are in
[REQUIREMENTS.md](REQUIREMENTS.md).

## Governance semantics

An item starts as `pending`. Automatic checks may attach flags but never
approve it. A reviewer can approve or reject it, and only an approved item can
be promoted. Each review and promotion is recorded with a timestamp and actor.
The training command is an explicit, resource-bounded simulation until a
measured physical LoRA integration replaces it; no intake or review command
trains a model or deploys an artifact.

---

## Complete Project Go-Through

Yukti implements an end-to-end governed continual-learning pipeline on consumer hardware (4 GB VRAM / 20 GB disk ceiling):

```text
User Interaction (session)
  -> Working Memory & Candidate Intake (add + policy triage)
  -> Human Review Gate (review: approve / reject / defer / request_evidence)
  -> Approved Long-Term Memory (promote -> export)
  -> Offline LoRA Adaptation & Retention Benchmark (train on CUDA)
  -> SHA-256 Verified Model Registry (model promote / model rollback)
  -> Active-Model Inference (ask) & Visualization (dashboard)
```

### 1. Architecture & Module Map

| Module | Responsibility |
| :--- | :--- |
| `src/yukti/store.py` | SQLite ACID persistence: `knowledge` (`working` / `long_term`), `session_memory`, append-only `decisions`, backup & non-overwriting restore. |
| `src/yukti/governance.py` | Multi-vector triage: provenance checks, `source_history_rejected`, polar/antonym/numerical contradiction detection, degeneracy checks, and `compute_importance()`. |
| `src/yukti/policy.py` | Versioned policy catalog (`config/policies.json`: `research-default-v1`, `research-default-v2`) stored as immutable intake snapshots. |
| `src/yukti/datasets.py` | Curated scientific fixtures and fixed `RETENTION_BASELINE_SUITE` (algebra, arithmetic, biology, logic). |
| `src/yukti/trainer.py` | Resource preflight, CUDA LoRA (`r=8, alpha=16, q_proj/v_proj`) adaptation on `SmolLM2-135M`, pre/post `compute_perplexity()`, and `generate_response()`. |
| `src/yukti/registry.py` | Model version manifest (`models/registry.json`), `<= 10.0%` control-perplexity forgetting gate, SHA-256 weight verification on promotion, and deterministic rollback. |
| `src/yukti/dashboard.py` | Zero-dependency local web dashboard (`http://localhost:8000`) for memory triage, audit logs, policies, hardware gauges, and model registry actions. |
| `src/yukti/cli.py` | Unified `python -m yukti` command-line interface. |

### 2. Step-by-Step End-to-End Walkthrough

Set `PYTHONPATH=src` for direct CLI execution from the repository root:

```powershell
$env:PYTHONPATH = "src"
```

1. **Check Hardware & Storage Envelope:**
   ```powershell
   .\scripts\run_ml_pipeline.ps1 diagnose
   ```

2. **Record Working Memory Context (Optional Session Log):**
   ```powershell
   python -m yukti session add --session-id s1 --role user --content "What is the JWST primary mirror made of?"
   python -m yukti session list --session-id s1
   ```

3. **Submit Candidate Knowledge (with Policy Enforcement):**
   ```powershell
   python -m yukti add `
     --text "The James Webb Space Telescope has a 6.5-meter primary mirror made of 18 hexagonal gold-coated beryllium segments." `
     --source "https://science.nasa.gov/mission/webb/observatory/" `
     --evidence "Webb's primary mirror is 6.5 meters across and consists of 18 hexagonal segments made of beryllium coated with gold." `
     --author "NASA Webb" --trust 0.98 --policy research-default-v2
   ```
   *(Or seed curated scientific facts with `python -m yukti seed --approve`.)*

4. **Review & Promote to Long-Term Memory:**
   ```powershell
   python -m yukti list --status pending
   python -m yukti review 1 --decision approve --by researcher --note "Verified against primary source"
   python -m yukti promote 1 --by researcher
   python -m yukti export --tier long_term
   ```

5. **Run Governed LoRA Adaptation & Retention Benchmark (RTX 3050 CUDA):**
   ```powershell
   .\scripts\run_ml_pipeline.ps1 train --version v1 --epochs 3
   ```
   This exports approved `long_term` pairs, computes baseline `novel_perplexity` and `control_perplexity`, trains LoRA (`r=8, alpha=16`), persists `adapter_model.safetensors` + `manifest.json` (with `seed`, `dataset_sha256`, `adapter_sha256`, and `peak_vram_mb`), and registers the candidate in `models/registry.json` if control degradation is `<= 10.0%`.

6. **Promote Candidate, Query Active Model & Rollback:**
   ```powershell
   python -m yukti model list
   python -m yukti model promote v1
   .\scripts\run_ml_pipeline.ps1 ask --prompt "### Instruction`nThe James Webb Space Telescope has a 6.5-meter primary mirror made of`n`n### Answer`n"
   python -m yukti model rollback
   ```

7. **Inspect Governance & Model Registry Visually:**
   ```powershell
   python -m yukti dashboard --port 8000
   ```

8. **Verify All Tests & Governance Corpus:**
   ```powershell
   .\scripts\verify_baseline.ps1
   python tests\evaluate_governance.py
   ```

