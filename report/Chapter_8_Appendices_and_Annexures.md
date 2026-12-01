# Chapter 8 Appendices and Annexures

## Appendix A Operating and Verification Sequence

All commands execute from the repository root (`Yukti/`) with `PYTHONPATH=src` for CLI invocations.

1. **Verify baseline tests and governance corpus:**
   ```powershell
   .\scripts\verify_baseline.ps1
   $env:PYTHONPATH = "src"
   python tests\evaluate_governance.py
   ```
2. **Check hardware and storage envelope:**
   ```powershell
   .\scripts\run_ml_pipeline.ps1 diagnose
   ```
3. **Submit, review, and promote candidate knowledge:**
   ```powershell
   python -m yukti add --text "<claim>" --source "https://..." --evidence "<quote>" --trust 0.95 --policy research-default-v2
   python -m yukti list --status pending
   python -m yukti review 1 --decision approve --by researcher --note "Verified"
   python -m yukti promote 1 --by researcher
   ```
4. **Export approved data and run CUDA LoRA adaptation:**
   ```powershell
   python -m yukti export --tier long_term
   .\scripts\run_ml_pipeline.ps1 train --version v1 --epochs 3
   ```
5. **Promote, query, and test rollback:**
   ```powershell
   python -m yukti model list
   python -m yukti model promote v1
   .\scripts\run_ml_pipeline.ps1 ask --prompt "### Instruction`n...`n`n### Answer`n"
   python -m yukti model rollback
   ```
6. **Launch local observability dashboard:**
   ```powershell
   python -m yukti dashboard --port 8000
   ```

## Appendix B CLI Commands and Module Reference

**Table 8.1 Core CLI commands and responsible modules**

| Command group | Module | Purpose |
| :--- | :--- | :--- |
| `add`, `list`, `review`, `promote`, `withdraw`, `search` | `cli.py`, `store.py`, `governance.py` | Candidate intake, triage, human review, tier promotion, and retrieval. |
| `session add`, `session list`, `session clear` | `store.py` | Temporary conversational context management with atomic `session_cleared` audit. |
| `policy`, `decisions`, `stats`, `backup`, `restore` | `policy.py`, `store.py` | Policy inspection, append-only audit trail, and non-overwriting SQLite recovery. |
| `export`, `train`, `diagnose`, `ask` | `trainer.py`, `datasets.py` | Approved JSONL export, CUDA resource preflight, LoRA training, and inference. |
| `model list`, `model promote`, `model rollback` | `registry.py` | Manifest inspection, retention-gate & SHA-256 verification, and version rollback. |
| `dashboard` | `dashboard.py` | Local web UI (`http://localhost:8000`) for memory, triage, audit, and registry state. |

## Appendix C Data Dictionary and Reproducibility Artifacts

**Table 8.2 Key persisted fields and integrity conventions**

| Field / Artifact | Meaning and invariant |
| :--- | :--- |
| `knowledge.status` & `tier` | Lifecycle (`pending`, `approved`, `rejected`, `deferred`, `needs_evidence`, `withdrawn`, `expired`) kept distinct from `working` / `long_term`. |
| `knowledge.content_hash` | SHA-256 of normalized claim text and source URI for duplicate/corroboration tracking. |
| `knowledge.policy_snapshot` | Immutable JSON copy of the policy active at intake; governs training export eligibility. |
| `decisions` | Append-only audit table recording `action`, `actor`, `note`, and UTC `created_at`. |
| `manifest.json` | Per-run training record storing `seed`, `dataset_sha256`, `adapter_sha256`, `peak_vram_mb`, and pre/post metrics. |
| `models/registry.json` | Central version manifest enforcing `gate_passed` (`<= 10.0%` control PPL delta) and SHA-256 weight integrity. |

Primary reproducibility evidence is retained in `REQUIREMENTS.md`, `LITERATURE_AND_DESIGN_BASIS.md`, `DATA_DICTIONARY.md`, `ACTION_PLAN_TRUE_STATE.md`, `LOGBOOK.md`, `case_studies/OUTPUT_ITER_MASTER.md`, and `case_studies/CS01/`–`CS02/`.
