# Chapter 4 Experimental Work

## 4.1 Implementation environment

Yukti is implemented and verified on a local Windows workstation with an AMD Ryzen 7 CPU, 16 GB system RAM, and an NVIDIA GeForce RTX 3050 GPU (4 GB VRAM, driver 566.07, CUDA 12.7). To prevent large binary wheels from saturating the OneDrive-synced workspace, the CUDA ML runtime is isolated in `C:\Users\Krrish Rebba\.venvs\yukti-ml`, while the governance core runs on Python 3.15.2 with zero third-party packages. Table 4.1 summarizes the implementation stack.

**Table 4.1 Implementation stack and component responsibilities**

| Component | Technology and purpose |
| :--- | :--- |
| Governance Core | Python 3.15.2 standard library (`src/yukti/governance.py`, `policy.py`); deterministic triage and policy snapshots. |
| Persistence & Audit | SQLite (`src/yukti/store.py`); `knowledge`, `decisions`, and `session_memory` tables with non-overwriting backup/restore. |
| CLI & Observability | `argparse` CLI (`cli.py`) and zero-dependency HTTP/HTML local dashboard (`dashboard.py` on port 8000). |
| Physical Adaptation | Isolated CUDA PyTorch + Transformers + PEFT (`trainer.py` via `scripts/run_ml_pipeline.ps1`); LoRA on `SmolLM2-135M`. |
| Model Registry | JSON manifest store (`registry.py`, `models/registry.json`); SHA-256 integrity checks and parent-version rollback. |
| Verification | `unittest` suite (`tests/`), adversarial governance corpus (`tests/evaluate_governance.py`), and read-only case evaluators (`scripts/eval_case_study.py`). |

## 4.2 Governance evaluation corpus and baseline fixtures

To evaluate triage behavior without relying on unverified web scrapes, the project uses two structured datasets:

1. **Curated scientific fixtures (`src/yukti/datasets.py`)**: Six verified introductory science claims (`id` 1–6) paired with HTTPS/DOI sources and evidence quotes, plus the fixed `RETENTION_BASELINE_SUITE` (algebra, arithmetic, biology, and logic) used for control-perplexity evaluation.
2. **Adversarial governance corpus (`tests/corpus/evaluation_corpus.json`)**: Twelve structured test cases (`TC-01` through `TC-12`) covering verified high-trust claims, missing sources, missing evidence quotes, low source trust, degenerate noise loops, ungrounded speculation, direct polar negation, exact hash duplicates, numerical conflicts, near-duplicate paraphrases, unsupported citation formats, and insufficient claim length.

## 4.3 Physical LoRA adaptation and rollback drill

Physical GPU integration was executed in stages to validate hardware budgets before full pipeline runs:

1. **Read-only CUDA baseline load**: Loading `models/base/smollm2-135m` on the RTX 3050 in the isolated environment consumed 314 MiB VRAM during a forward pass.
2. **Smoke gate (`gpu-smoke-v1`)**: A 1-step CUDA LoRA run on the 6 curated science records verified adapter attachment (460,800 trainable parameters, 0.3414%) at 405.9 MiB peak VRAM.
3. **Curated Science `v1` and `v2` (`models/checkpoints/v1`, `v2`)**: Two 3-epoch physical LoRA runs (`lr=2e-4`, `r=8`, `alpha=16`, `q_proj`/`v_proj`, `v2` with `seed=42`) trained on the 6 approved records (`dataset_sha256`: `659ef2d11171066b3e4419017a035ce1083d3da47bd459734f5de64328750801`). Both runs were evaluated against `RETENTION_BASELINE_SUITE`, promoted in `models/registry.json`, and exercised through a `v2 -> v1` rollback drill.

## 4.4 Controlled case studies (CS01 and CS02)

Beyond the curated science baseline, two controlled end-to-end case studies were executed and independently audited under read-only verification (`Case Study 01 Verification.md` and `Case Study 02 Verification.md`):

- **Case Study 01 (JWST Primary Mirror — Single-Fact Governed Adaptation, `e2e-v1`)**: Tested the full lifecycle (`add -> review -> promote -> export -> train -> model promote -> model rollback`) using one approved NASA Webb claim (`id=1`) while rejecting a contradictory low-trust claim (`id=2`). Adaptation ran for 5 epochs (`seed=42`) on CUDA. Post-training evaluation inspected answer-only perplexity, next-token probability for `" 18"`, and greedy completion on unseen paraphrased prompts using `scripts/eval_case_study.py --case CS01`.
- **Case Study 02 (JWST Sunshield — Two-Stage Continual Session, `cs02-v1` and `cs02-v2`)**: Tested sequential continual learning across two sessions (`cs02-s1`, `cs02-s2`). Stage 1 (`cs02-v1`) adapted on one approved paragraph (`id=1`, 10 epochs, `seed=42`). Stage 2 (`cs02-v2`) introduced a second record (`id=2`) that triggered a `possible_contradiction_of:1` blocker, requiring explicit human override approval before 10-epoch sequential adaptation (`seed=42`). Both stages were evaluated with `scripts/eval_case_study.py --case CS02` using the `prompt_tokens=-100` loss-masking rule.

## 4.5 Local observability dashboard

To make governance and model state inspectable without SQL queries, `src/yukti/dashboard.py` serves a local web interface (`http://localhost:8000`) backed by read-only JSON endpoints and explicit action routes. The dashboard surfaces working vs. long-term memory counts, candidate triage flags, the append-only `decisions` trail, active policy definitions, hardware/storage envelope gauges, and model registry versions with promotion and rollback controls.

## 4.6 Functional verification protocol

Automated verification is separated from live user databases by running all tests against isolated temporary SQLite databases and registry files via `scripts/verify_baseline.ps1`. Table 4.2 summarizes the principal verification scenarios.

**Table 4.2 Automated verification scenarios**

| Test module | Verified properties |
| :--- | :--- |
| `test_store.py` | Candidate lifecycle, promotion constraints, `recurrence_count`, `session_memory` + atomic `session_cleared` audit, non-overwriting backup/restore, withdrawal tombstones, and legacy policy migration. |
| `test_governance.py` | Missing source/evidence, low trust, `source_history_rejected`, exact/near duplicates, polar/antonym/numerical contradictions, degeneracy, hedging, and v2 scheme/sensitivity blockers. |
| `test_policy.py` | Default policy loading, malformed JSON shape rejection, and strict boolean type validation. |
| `test_registry.py` | Passing candidate registration, `> 10.0%` forgetting gate rejection, missing/tampered SHA-256 rejection, active/inactive status transitions, and deterministic rollback. |
| `test_trainer.py` | Empty-export rejection, CUDA runtime enforcement (no silent CPU fallback), disk/VRAM preflight, and dry-run estimation. |
| `test_cli.py` & `test_dashboard.py` | End-to-end CLI journey, independent v1/v2 policy snapshots, and dashboard HTML/API endpoint responses. |
