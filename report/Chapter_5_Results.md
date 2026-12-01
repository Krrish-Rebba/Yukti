# Chapter 5 Results

## 5.1 Governance triage evaluation

Running `tests/evaluate_governance.py` against `tests/corpus/evaluation_corpus.json` evaluates Yukti's deterministic triage engine across 12 structured adversarial and baseline scenarios. As shown in Table 5.1, the engine achieved 100.0% precision, 100.0% recall, and 100.0% F1 with 0 false positives and 0 false negatives.

**Table 5.1 Governance corpus evaluation outcomes**

| Metric / Case group | Observed outcome |
| :--- | :--- |
| Total evaluated cases | 12 (`TC-01` through `TC-12`) |
| True positives / False positives / False negatives | Precision: 100.0%, Recall: 100.0%, F1: 100.0% (0 FP, 0 FN) |
| Verified baseline (`TC-01`) | Passed without blocker flags |
| Provenance & trust (`TC-02`, `TC-03`, `TC-04`, `TC-11`) | Missing source, missing evidence, low trust, and unsupported citation flagged |
| Degeneracy & speculation (`TC-05`, `TC-06`, `TC-12`) | Noise-loop repetition, speculative hedging, and insufficient length flagged |
| Duplicates & conflicts (`TC-07`, `TC-08`, `TC-09`, `TC-10`) | Polar negation, exact hash duplicate, numerical conflict, and near-duplicate flagged |

These measurements verify deterministic rule behavior on the authored 12-case corpus. They do not claim autonomous factual truth verification or semantic entailment across arbitrary open-domain claims.

## 5.2 Physical LoRA adaptation and retention gate results

Table 5.2 consolidates the measured physical CUDA runs recorded on the RTX 3050 (4 GB VRAM) using `SmolLM2-135M` (`r=8`, `alpha=16`, `q_proj`/`v_proj`).

**Table 5.2 Measured physical LoRA adaptation runs**

| Case / Run | Version | Approved IDs | Epochs / Seed | Loss (`start -> end`) | Novel PPL (`base -> adapted`) | Control PPL (`base -> adapted`) | Peak VRAM | Gate | Final state |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Smoke Gate | `gpu-smoke-v1` | `1..6` | 1 step / — | `2.2226` | — | — | `405.9 MiB` | N/A | Non-promotable |
| Curated Sci | `v1` | `1..6` | 3 / — | `2.5894 -> 2.4265` | `13.4794 -> 10.6821` (`-20.75%`) | `7.1419 -> 6.7560` (`-5.40%`) | `422.7 MiB` | `PASSED` | `active` (after `v2->v1` rollback) |
| Curated Sci | `v2` | `1..6` | 3 / `42` | `2.5912 -> 2.4350` | `13.4794 -> 10.7790` (`-20.03%`) | `7.1419 -> 6.7737` (`-5.16%`) | `422.7 MiB` | `PASSED` | Rolled back to `v1` |
| CS01 (JWST) | `e2e-v1` | `1` (`#2` rejected) | 5 / `42` | `2.3237 -> 2.2407` | `10.2133 -> 9.1825` (`-10.09%`) | `7.1419 -> 7.0584` (`-1.17%`) | `415.8 MiB` | `PASSED` | Rolled back to Base |
| CS02 Stage 1 | `cs02-v1` | `1` | 10 / `42` | `2.5560 -> 2.3134` | `12.8836 -> 9.8026` (`-23.91%`) | `7.1419 -> 6.9579` (`-2.58%`) | `516.3 MiB` | `PASSED` | `inactive` (superseded) |
| CS02 Stage 2 | `cs02-v2` | `1, 2` | 10 / `42` | `2.6431 -> 2.1511` | `13.8223 -> 8.1447` (`-41.08%`) | `6.9579 -> 6.6714` (`-4.12%`) | `516.3 MiB` | `PASSED` | `active` |

Every physical run remained well below the 4 GB (4,096 MiB) VRAM ceiling, peaking at 422.7 MiB for 3-epoch curated science runs and 516.3 MiB for 10-epoch CS02 runs. Across all promotable runs, `control_perplexity` on `RETENTION_BASELINE_SUITE` did not degrade (showing `-1.17%` to `-5.40%` change, comfortably passing the `<= 10.0%` degradation gate).

## 5.3 Case-study factual recall and error analysis

Independent read-only verification of CS01 and CS02 (`Case Study 01 Verification.md`, `Case Study 02 Verification.md`) exposed a critical distinction between **pipeline integrity** and **parametric factual recall**:

- **CS01 (`e2e-v1`)**: The governed pipeline succeeded end-to-end (excluding rejected record `#2`, verifying dataset and adapter SHA-256 hashes, passing the retention gate, and rolling back cleanly). Answer-only perplexity improved from `2.5711` to `2.3784` (`-7.50%`). However, next-token probability for the segment count `" 18"` remained essentially flat (`0.096741 -> 0.095764`), and greedy/paraphrased prompts still produced incorrect Hubble-like dimensions (`factual_criteria_passed: false`).
- **CS02 (`cs02-v1`, `cs02-v2`)**: Both sequential stages passed dataset/adapter SHA-256 checks, retention gating, and monotonic answer-only perplexity reduction (`12.8846 -> 11.6311 -> 9.6926` under `scripts/eval_case_study.py --case CS02`). Nevertheless, `cs02-v2` failed the greedy rephrased factual-recall check (`factual_criteria_passed: false`), outputting `glass` and `1.5 inches` rather than Kapton and below 40 K.

These negative recall results are preserved rather than masked. They demonstrate that low-rank (`r=8`) adaptation of a 135M-parameter model on 1–2 isolated examples shifts sequence likelihood without guaranteeing reliable zero-shot factual retrieval—confirming why Yukti treats structured SQLite memory as authoritative and separates likelihood metrics from factual-recall claims.

## 5.4 Recorded software verification

Executing `scripts/verify_baseline.ps1` on Python 3.15.2 verified the complete unit and integration test suite against isolated temporary databases and registries, as summarized in Table 5.3.

**Table 5.3 Recorded local verification results**

| Verification suite | Observed outcome |
| :--- | :--- |
| Baseline `unittest` suite (`scripts/verify_baseline.ps1`) | **43 / 43 tests passed** in **5.882 seconds** (exit code 0). |
| Governance evaluation (`tests/evaluate_governance.py`) | **12 / 12 cases passed** (100.0% precision, 100.0% recall, 100.0% F1). |
| CLI & Dashboard smoke check | `python -m yukti --help` and dashboard HTML/JSON API tests passed. |
| Artifact integrity & rollback | Tampered/missing `.safetensors` weights rejected; `v2 -> v1` and `e2e-v1 -> Base` rollbacks verified. |
