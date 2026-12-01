# Case Study 02 Verification

**Case reviewed:** `CaseStudy_02_JWST_Sunshield_Continual_Session.md`  
**Verification date:** 2026-11-29 (Asia/Kolkata)  
**Method:** Read-only evidence review. No tests, training, or inference were executed.

## Verdict

**Governed two-stage pipeline: VERIFIED.** The approved records, two training
exports, adapter hashes, manifests, audit events, and registry pointer are
internally consistent.

**Claim of reliable continual factual learning: NOT VERIFIED.** Both stages
improve recorded target likelihood and pass the fixed retention-perplexity gate,
but the reported active model still answers the rephrased factual question with
`glass` and `1.5 inches`, not Kapton and below 40 K. The case therefore proves
artifact-governed continual adaptation, not successful factual retrieval.

## Evidence checks

| Check | Result | Evidence / reason |
| --- | --- | --- |
| Stage-1 governed input | PASS | Database knowledge ID `1` is approved, long-term, source-backed, and exported alone into `cs02-v1`. |
| Stage-2 governed input | PASS, with review caveat | Knowledge ID `2` is approved and long-term before `cs02-v2`; it retained a `possible_contradiction_of:1` blocker, so its human approval must be treated as an explicit override rather than automated acceptance. |
| Dataset integrity | PASS | Both structured-output dataset SHA-256 values match their corresponding manifests and saved JSONL files. |
| Adapter integrity | PASS | Both structured-output adapter SHA-256 values match their saved `.safetensors` files and manifests. |
| Physical-run records | PASS | `cs02-v1` and `cs02-v2` manifests identify CUDA physical LoRA adaptation, ten epochs, seed `42`, and measured VRAM/metric records. |
| Audit lifecycle | PASS | The database records approval/promotion of each knowledge item, then adaptation and promotion of `cs02-v1` and `cs02-v2`. |
| Session clearance / re-initiation | PARTIAL | Only `cs02-s2` remains in session memory, consistent with clearing `cs02-s1`; no dedicated audit event proves the clear operation or preserves the removed turn. |
| Registry active pointer | PASS | `tmp/cs02_reg.json` identifies `cs02-v2` as `active_version`. |
| Registry version statuses | FAIL | `cs02-v1` remains labelled `status: "active"` even after `cs02-v2` becomes active. This is ambiguous audit state. |
| Retention gate | PASS, narrowly | The manifest records control perplexity improvements (`-2.58%`, then `-4.12%` against the prior model), so the configured <=10% degradation gate passes. It does not prove broad non-forgetting. |
| Rephrased factual recall | FAIL | The recorded `cs02-v2` greedy answer says `glass` / `1.5 inches` and omits Kapton / 40 K. The structured output explicitly sets `cs02_v2_greedy_recall_passed: false`. |
| Answer-only likelihood progression | PARTIAL | The report records a monotonic PPL reduction (`12.8846 -> 11.6311 -> 9.6926`), which is compatible with target-sequence learning but is not an answer-quality result. |
| Reproducibility of CS02 factual evaluation | PASS | Parameterized read-only evaluator (`scripts/eval_case_study.py --case CS02`) and raw JSON outputs (`eval_CS02_base.json`, `eval_CS02_v1.json`, `eval_CS02_v2.json`) are saved with versions, SHA-256, and `prompt_tokens=-100` mask rule. Factual criteria remain `false`. |

## Claims permitted by the evidence

- Two approved records were physically adapted in sequence and generated
  hash-linked LoRA artifacts within the stated GPU budget.
- The configured retention-perplexity gate passed for both stages.
- The recorded likelihood scores improved on the target evaluation sequence.
- The active adapter did not pass the saved factual-recall check.

## Claims not permitted by the evidence

- That CS02 proves cumulative factual recall, robust continual learning, or
  general resistance to catastrophic forgetting.
- That the historical `tmp/cs02.sqlite3` session-clear operation is proven by a dedicated `session_cleared` event (code fix applied afterward in `store.py`).

## Required evidence for a passing learning-verification result

1. Retain the non-empty, read-only evaluator for CS02 with its exact
   prompts, masking rule, pass criteria, package versions, and output path.
2. Save raw base, `cs02-v1`, and `cs02-v2` evaluation JSON alongside the case.
3. Require Kapton and below 40 K in held-out rephrasings before calling factual
   recall successful.
4. Record session clear operations and resolve stale registry statuses.

## Scope note

This verification assessed saved evidence only. It did not execute tests,
inference, training, or repair any findings.
