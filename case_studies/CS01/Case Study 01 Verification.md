# Case Study 01 Verification

**Case reviewed:** `CaseStudy_01_JWST_Governed_Adaptation.md`  
**Verification date:** 2026-11-28 (Asia/Kolkata)  
**Method:** Read-only evidence review. No tests or model runs were executed for this verification.

## Verdict

**Pipeline evidence: VERIFIED.** The governed intake, approved-only export,
physical adapter artifact, retention-gate record, promotion event, and rollback
event are internally consistent.

**Claim that the model reliably learned the JWST fact: NOT VERIFIED.** The
reported likelihood metrics improved, but the saved practical prompts still
produce incorrect mirror dimensions and do not establish reliable factual
recall. This is a successful pipeline case study, not a successful
knowledge-retrieval case study.

## Evidence checks

| Check | Result | Evidence / reason |
| --- | --- | --- |
| Approved-only training data | PASS | The case records only knowledge ID `1`; rejected contradiction ID `2` is absent from the JSONL export. |
| Training data integrity | PASS | Observed SHA-256 of `models/checkpoints/e2e-v1/training_data.jsonl` is `a33c72f25511fc83f89e4fe4e78e847ec30b5ad12a98f9fd0bfab46ee2675af6`, matching the case report and manifest. |
| Adapter integrity | PASS | Observed SHA-256 of `adapter_model.safetensors` is `cdc9ecfe6a6dc32064c9b38c4a20546a8c7fce71aa4070696addb27c546919d7`, matching the case report, manifest, and registry. |
| Physical-run record | PASS | The manifest identifies a CUDA `physical_lora_adaptation`, five epochs, seed `42`, one approved example, and measured VRAM/metric values. |
| Promotion and rollback audit | PASS | The recorded lifecycle is adaptation -> promotion -> rollback; `active_version` is `null`, consistent with rollback to the base model. |
| Registry state after rollback | FAIL | The registry has `active_version: null`, but still labels `e2e-v1` as `status: "active"`. The active pointer is authoritative in current code, but the status label is stale and ambiguous. |
| Answer-only likelihood improvement | PARTIAL | The report records answer PPL `2.5711 -> 2.3784` (-7.50%). This supports a narrow claim of improved probability on the known target sequence, not reliable recall. |
| Next-token evidence for the segment count | FAIL | Reported probability for `" 18"` is essentially unchanged (`0.096741 -> 0.095764`). The adapter did not improve this critical fact token. |
| Greedy factual completion | FAIL | The base and adapted model have the same recorded completion for the supplied prompt. No answer-quality improvement was demonstrated there. |
| Unseen paraphrased-question performance | FAIL | Q1 and Q2 retain incorrect/Hubble-like dimensions; Q3 only reaches partial material recall (`"beryllium and"`) while keeping incorrect dimensions. |
| Reproducibility of direct-learning metrics | PASS | Raw base/adapted evaluation JSON (`eval_CS01_base.json`, `eval_CS01_e2e_v1.json`) and parameterized read-only evaluator (`scripts/eval_case_study.py --case CS01`) are preserved with versions, SHA-256, and `prompt_tokens=-100` mask rule. |
| Robustness of the learning conclusion | FAIL | The run trains on one example and reports three prompts with no predefined answer-quality threshold, held-out factual set, or repeated-seed result. It cannot support a general continual-learning claim. |

## Claims permitted by the evidence

- Yukti can carry one approved, source-backed claim through governed storage,
  CUDA LoRA training, artifact hashing, retention gating, promotion, and
  rollback.
- This adapter improved measured likelihood on the single JWST training target
  while the fixed control perplexity did not degrade.
- Template-aligned generation shows partial material recall.

## Claims not permitted by the evidence

- That `e2e-v1` reliably answers what the JWST primary mirror is made of.
- That it correctly recalls the `6.5 m` size or `18` segments.
- That this one-example run demonstrates robust, general, or continual factual
  learning.

## Required evidence for a passing learning-verification result

1. Preserve a read-only evaluator, exact command, prompts, token masking rule,
   raw JSON output, package versions, and model/adapter hashes.
2. Define factual pass criteria before evaluation: material, diameter, and
   segment count must each be correct on held-out paraphrases.
3. Compare base and adapted results across multiple prompts and seeds, and
   report failures as well as successes.
4. Resolve the stale post-rollback registry status before using registry state
   as audit evidence.

## Scope note

This verification intentionally did not execute tests or inference, per the
current verification-only instruction. It assesses saved artifacts and recorded
results only.
