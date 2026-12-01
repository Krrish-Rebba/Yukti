# Chapter 6 Conclusion and Future Scope

## 6.1 Conclusion

Yukti demonstrates a dependable, local-first AI-architecture framework for governed continual learning on consumer hardware. By decoupling conversational working memory (`session_memory`), unreviewed candidate intake (`working` tier), approved durable knowledge (`long_term` tier), and versioned parametric updates (LoRA adapters), the system prevents unverified inputs from silently corrupting model weights.

Every architectural boundary is backed by deterministic enforcement: versioned policy snapshots (`research-default-v1` and `v2`) govern intake; multi-vector triage flags provenance gaps, duplicates, degeneracy, and contradictions for mandatory human review; approved-only exports feed CUDA LoRA adaptation (`r=8`, `q_proj`/`v_proj`) on `SmolLM2-135M` within 516.3 MiB peak VRAM; and `ModelRegistry` enforces a `<= 10.0%` control-perplexity retention gate alongside SHA-256 weight verification before promotion.

Empirical verification confirms 43/43 passing unit/integration tests, 12/12 passing adversarial governance cases, and reproducible end-to-end adaptation and rollback drills. At the same time, controlled case studies (CS01 and CS02) show that while the governed pipeline and target-sequence likelihoods behave as designed, 1–2 example LoRA updates on a 135M base model do not yet establish reliable paraphrased factual recall—reinforcing the necessity of keeping structured provenance-bearing memory authoritative.

## 6.2 Architectural lessons from implementation

1. **Governance before adaptation is essential:** Separating `status` (`pending`/`approved`/`rejected`) from `tier` (`working`/`long_term`) and storing immutable `policy_snapshot` records prevents policy edits or transient dialogue from retroactively altering training eligibility.
2. **Audit state must match runtime pointers:** Early case-study verification caught stale `status: "active"` labels on superseded registry versions and unlogged session-clear operations; fixing both in `registry.py` and `store.py` made the audit log consistent with runtime behavior.
3. **Likelihood is not factual recall:** Reporting answer-only perplexity alongside explicit `factual_criteria_passed` checks prevents overclaiming adaptation success from loss curves alone.

## 6.3 Future scope

1. **Scaling capacity and replay for factual recall:** Evaluate larger local base models already staged in the workspace (`models/base/smollm2-360m-instruct`), higher LoRA ranks, and multi-paraphrase experience replay within the 4 GB VRAM ceiling to close the gap between likelihood improvement and reliable zero-shot factual retrieval.
2. **Semantic contradiction and source verification:** Supplement lexical/polar/numerical heuristics in `governance.py` with local Natural Language Inference (NLI) entailment checks and explicit, operator-triggered source-retrieval verification.
3. **Expanded held-out evaluation suites:** Replace single-fact case checks with multi-seed, held-out paraphrase and multi-domain retention benchmarks before making general continual-learning claims.
4. **Multi-user RBAC and tamper-evident logging:** Extend the single-researcher model with role-based reviewer separation (submitter vs. approver) and external cryptographic log anchoring for environments where local filesystem access cannot be fully trusted.
