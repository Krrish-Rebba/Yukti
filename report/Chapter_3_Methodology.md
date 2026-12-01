# Chapter 3 Methodology

## 3.1 Layered system architecture

Yukti is structured around strict trust boundaries that prevent untrusted inputs or automated heuristics from directly mutating durable memory or model weights. Figure 3.1 illustrates the end-to-end architectural flow across the CPU governance plane and the isolated GPU adaptation plane.

```mermaid
flowchart LR
    A[User / Session Input] --> B[Working Memory & Candidate Intake]
    B --> C[Versioned Policy & Triage Engine]
    C --> D[Human Review Gate]
    D -->|reject / defer / needs_evidence| E[Recorded Decision & Exclusion]
    D -->|approve + promote| F[Long-Term Memory Tier]
    F --> G[Frozen Approved JSONL Export]
    G --> H[CUDA LoRA Adaptation & Retention Eval]
    H -->|control delta <= 10%| I[SHA-256 Verified Model Registry]
    I -->|promote| J[Active Inference Model]
    J -->|rollback| K[Prior Accepted Version]
    B -.-> L[Append-Only SQLite decisions Log]
    D -.-> L
    F -.-> L
    I -.-> L
```

**Figure 3.1 Layered architecture and governance trust boundaries**

The CPU governance plane (`store.py`, `governance.py`, `policy.py`, `cli.py`, `dashboard.py`) relies exclusively on Python's standard library and SQLite. The GPU adaptation plane (`trainer.py` invoked via `scripts/run_ml_pipeline.ps1`) executes in an isolated CUDA environment and refuses silent CPU fallback so that hardware measurements remain authentic.

## 3.2 Data model and memory tiers

Persistent state is stored in `data/yukti.sqlite3` across three core tables: `knowledge`, `decisions`, and `session_memory`.

- **`session_memory`**: Stores temporary conversational turns (`session_id`, `role`, `content`, `created_at`). Clearing a session atomically deletes its turns and writes a `session_cleared` event to `decisions`. Session turns never enter model training directly.
- **`knowledge`**: Stores candidate claims with provenance (`text`, `source`, `evidence`, `author`, `trust`), lifecycle state (`status`: `pending`, `approved`, `rejected`, `deferred`, `needs_evidence`, `withdrawn`, `expired`), memory tier (`working` or `long_term`), explainable `flags` JSON, `content_hash` (SHA-256 of normalized text and source), `recurrence_count`, `policy_id`, and an immutable `policy_snapshot` JSON.
- **`decisions`**: An append-only audit log recording `knowledge_id`, `action` (e.g., `submitted`, `approved`, `promoted`, `withdrawn`, `database_backup`, `session_cleared`, `model_promoted`, `model_rollback`), `actor`, `note`, and UTC `created_at`.

Separating `status` from `tier` ensures that approving a candidate's quality does not automatically promote it into `long_term` memory; an explicit `promote` command is required.

## 3.3 Versioned policy catalog and immutable snapshots

Governance rules are externalized in `config/policies.json` and tracked in `config/POLICY_CHANGELOG.md`. Two policies are currently defined:

- **`research-default-v1`**: Requires `source` and `evidence`, enforces `minimum_trust >= 0.5`, and sets `allow_training: true`.
- **`research-default-v2`**: Adds `allowed_source_schemes: ["https", "doi"]` and `block_sensitive_content: true` to block unencrypted/non-DOI sources and conservative patterns of sensitive content (e.g., credentials or PII markers).

At intake, `policy.py` validates the catalog shape (rejecting malformed JSON or ambiguous string booleans) and embeds the active policy as an immutable `policy_snapshot` on the candidate row. Editing `config/policies.json` later cannot retroactively alter the rules applied to earlier records, and legacy databases without policy columns are safely migrated via `Store._migrate` with default `v1` snapshots.

## 3.4 Multi-vector epistemic triage

When a candidate is submitted, `governance.py` executes deterministic, explainable triage checks without modifying the candidate's `pending` status:

**Table 3.1 Implemented governance triage signals**

| Signal / Check | Trigger condition | Severity / Role |
| :--- | :--- | :--- |
| Provenance presence | Missing `source` URI or missing `evidence` quote/locator (when required by policy). | Blocker |
| Source scheme & sensitivity | Source scheme outside `allowed_source_schemes` (e.g., HTTP instead of HTTPS/DOI under `v2`) or sensitive-content pattern match. | Blocker |
| Source trust threshold | Caller-supplied `trust < policy.minimum_trust` (default `0.5`). | Warning |
| `source_history_rejected` | Prior rejected candidates share the same normalized source URI. | Blocker |
| Exact & near duplicates | Identical `content_hash` (increments `recurrence_count`) or high token-Jaccard overlap (`>= 0.72`). | Warning / Corroboration |
| Contradiction detection | Polar negation asymmetry, antonym-pair conflict, or numerical value mismatch on high-overlap claims (`>= 0.45` subject similarity). | Blocker |
| Degeneracy & speculation | Repeated n-gram noise loops (e.g., token repetition collapse), insufficient claim length, or ungrounded hedging markers. | Blocker / Warning |

Additionally, `compute_importance()` calculates a bounded heuristic score combining trust, evidence presence, and novelty to help reviewers prioritize attention. Blocker flags route candidates to mandatory human inspection; no check can auto-approve or auto-reject a record.

## 3.5 Approved-only export and resource preflight

Only records where `status == 'approved'`, `tier == 'long_term'`, and `policy_snapshot.allow_training == True` are eligible for `yukti export`. Each exported JSONL record preserves its `knowledge_id`, `policy_id`, `text`, and `evidence`, and the frozen file is hashed with SHA-256 (`dataset_sha256`).

Before any physical model operation, `trainer.py` executes `check_resource_envelope()` to verify that total project disk usage remains within the 20 GB ceiling and that CUDA is available with sufficient headroom within the 4 GB VRAM budget.

## 3.6 Physical LoRA adaptation and retention gating

Physical adaptation in `trainer.py` loads the frozen local base model (`models/base/smollm2-135m`) on CUDA, attaches a LoRA adapter (`r=8`, `alpha=16`, target modules `q_proj` and `v_proj`, 460,800 trainable parameters = 0.3414% of base weights), and trains with AdamW (`lr=2e-4`) using a fixed random seed (e.g., `seed=42`).

To bound catastrophic forgetting, the trainer computes perplexity before and after adaptation on two distinct suites:

1. **Novel set (`novel_perplexity`)**: The approved training examples.
2. **Control set (`control_perplexity`)**: A fixed `RETENTION_BASELINE_SUITE` in `datasets.py` covering algebra, arithmetic, biology, and logic.

Let $\text{PPL}_{\text{prior}}$ be the control perplexity of the parent/base model and $\text{PPL}_{\text{adapted}}$ be the control perplexity after LoRA training. The relative control degradation is:

$$\Delta_{\text{ctrl}}(\%) = \frac{\text{PPL}_{\text{adapted}} - \text{PPL}_{\text{prior}}}{\text{PPL}_{\text{prior}}} \times 100$$

The retention gate passes if and only if $\Delta_{\text{ctrl}} \le 10.0\%$. Each run outputs `adapter_model.safetensors`, tokenizer files, `training_data.jsonl`, and `manifest.json` containing the seed, `dataset_sha256`, `adapter_sha256`, loss history, and measured `peak_vram_mb`.

## 3.7 Model registry, integrity verification, and rollback

`registry.py` manages `models/registry.json`. Registering a candidate records its version ID, `parent_version`, `training_knowledge_ids`, `adapter_sha256`, measured metrics, and `gate_passed` status.

Promotion (`yukti model promote <version_id>`) enforces three invariants:
1. `gate_passed` must be `true`.
2. The adapter weights file must exist on disk.
3. The live SHA-256 digest of `adapter_model.safetensors` must match the manifest's `adapter_sha256`.

Upon promotion, any previously `active` version is atomically demoted to `inactive`, and the new version becomes `active`. Executing `yukti model rollback` marks the current version as `rolled_back` and restores `active_version` to its recorded `parent_version` (or `null` for the base model), ensuring deterministic recovery if an adapted model exhibits behavioral regressions in downstream inference.
