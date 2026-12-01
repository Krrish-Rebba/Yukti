# Chapter 1 Introduction

## 1.1 Project background

Future AI systems that operate continuously alongside human users cannot remain static snapshots of their pretraining corpora. As domains evolve, new facts emerge, and corrections are issued, models require a structured mechanism to incorporate new knowledge over time. However, allowing a language model to update its own weights directly from unverified interactions or transient context introduces severe architectural risks: ungrounded claims can become persistent parametric beliefs, contradictory inputs can destabilize existing representations, and unconstrained fine-tuning can induce catastrophic forgetting of prior capabilities.

Yukti is a local-first AI-architecture framework designed to make continual knowledge acquisition dependable, inspectable, and reversible. Rather than treating model adaptation as an isolated fine-tuning script, Yukti separates **working memory** (transient session context and unreviewed candidate claims) from **long-term memory** (explicitly approved, provenance-bearing records) and **parametric adaptation** (versioned, adapter-only weight updates). Every transition across these boundaries is governed by deterministic triage checks, mandatory human review, and an append-only audit trail.

The framework treats an automated governance flag as a signal for human investigation rather than an autonomous judgment of truth. A claim lacking an HTTPS or DOI source, exhibiting polar negation against an existing record, or containing speculative hedging may still be relevant in a specific research context, or it may represent noise or misinformation. Yukti surfaces these signals with their triggering evidence so a reviewer can approve, reject, defer, or request additional evidence before any record becomes eligible for model adaptation.

## 1.2 Problem statement

The core architectural problem is to design and implement a dependable continual-learning framework for small language models (SLMs) operating under tight consumer hardware constraints (4 GB GPU VRAM and a 20 GB total storage ceiling) that preserves provenance, enforces human governance prior to weight updates, bounds catastrophic forgetting, and supports deterministic rollback.

A viable architecture must also maintain clear semantic boundaries between distinct system states:

1. **Conversational working memory vs. candidate knowledge:** A transient dialogue turn in `session_memory` is not a verified fact and must never directly alter model parameters.
2. **Candidate approval vs. long-term promotion:** Approving a candidate's evidentiary quality is distinct from promoting it into the durable `long_term` tier eligible for training export.
3. **Likelihood improvement vs. reliable factual recall:** A reduction in training loss or answer-sequence perplexity after Low-Rank Adaptation (LoRA) does not automatically establish reliable zero-shot or paraphrased factual retrieval.

These distinctions shape the database schema, policy catalog, adaptation pipeline, and evaluation protocol used throughout this project.

## 1.3 Objectives and acceptance criteria

The objectives in Table 1.1 translate the architectural problem into observable, testable system behaviors. They represent engineering goals for a research prototype rather than claims of general autonomous truth verification or production deployment.

**Table 1.1 Project objectives and acceptance evidence**

| Objective | Acceptance evidence |
| :--- | :--- |
| Separate working memory from durable knowledge | New claims enter as `pending` in the `working` tier; `session_memory` turns remain isolated from training exports. |
| Enforce provenance and policy-versioned triage | Candidate intake attaches an immutable `policy_snapshot` (`research-default-v1` or `research-default-v2`) and records explainable blocker/warning flags. |
| Require explicit human review before adaptation | Pending, rejected, deferred, `needs_evidence`, and withdrawn records are excluded from `export` and `train` inputs. |
| Bound hardware footprint on consumer GPUs | Governance runs on CPU with zero third-party dependencies; physical LoRA (`r=8`, `q_proj`/`v_proj`) on `SmolLM2-135M` executes within 4 GB VRAM and 20 GB disk. |
| Gate model promotion on retention and integrity | Candidate adapters require a passing control-perplexity retention gate (`<= 10.0%` degradation) and matching SHA-256 weight digests before promotion. |
| Support deterministic recovery and auditability | SQLite backup/non-overwriting restore, append-only `decisions` logging, and `model rollback` to prior accepted versions are verified by automated tests. |

## 1.4 Scope and exclusions

The implemented scope encompasses a unified Python CLI (`python -m yukti`), a zero-dependency SQLite persistence layer, a multi-vector governance triage engine, a versioned JSON policy catalog, an isolated CUDA LoRA adaptation and perplexity evaluation pipeline, a SHA-256 verified model registry with rollback, and a local web observability dashboard (`http://localhost:8000`).

The prototype operates locally on a single Windows workstation with a 4 GB VRAM NVIDIA RTX 3050 GPU and a 20 GB storage budget. It processes text claims with explicit source URIs and evidence locators. Multimodal inputs (images, audio, video), automated web crawling, autonomous factual truth verification, continuous online background training, multi-tenant access control, and distributed or federated training are outside the measured scope.

## 1.5 Actors and responsibility boundaries

Table 1.2 summarizes the operational roles and architectural boundaries enforced by Yukti. Because the prototype targets a single-researcher local workflow, boundaries are enforced between **system automation** and **human authority**, as well as between **data intake** and **model promotion**.

**Table 1.2 Architectural actors and responsibility boundaries**

| Actor / Component | Main responsibility | Important boundary |
| :--- | :--- | :--- |
| Submitter (Session / CLI) | Submits candidate claims with source, evidence, and caller-supplied trust score. | Cannot self-approve, self-promote, or trigger model training. |
| Governance Engine (`governance.py`) | Evaluates provenance, duplicates, degeneracy, hedging, and lexical/polar/numerical conflicts. | Produces triage flags only; cannot approve, reject, or modify model weights. |
| Human Reviewer (`review` / `promote`) | Inspects flags and evidence; records `approve`, `reject`, `defer`, or `needs_evidence` and promotes to `long_term`. | Every action is logged with actor, timestamp, and rationale in `decisions`. |
| Adaptation Pipeline (`trainer.py`) | Performs resource preflight, exports frozen `long_term` data, trains LoRA on CUDA, and measures pre/post perplexity. | Consumes only `approved` + `long_term` records under training-eligible policies; refuses silent CPU fallback. |
| Model Registry (`registry.py`) | Tracks candidate manifests, enforces the retention gate, verifies SHA-256 digests, and manages active pointers. | Cannot promote an unverified, tampered, or gate-failing adapter; supports deterministic rollback. |

## 1.6 Development approach

Yukti is built in two cleanly decoupled layers: a dependency-free Python standard-library + SQLite governance core (`src/yukti/`) that runs on CPU, and an isolated CUDA-enabled PyTorch/Transformers/PEFT environment (`C:\Users\Krrish Rebba\.venvs\yukti-ml`) invoked through explicit wrapper scripts (`scripts/run_ml_pipeline.ps1`). This separation ensures that governance, auditability, and memory management remain lightweight and verifiable even when GPU training is unavailable.

Implementation evidence is drawn directly from repository modules, SQLite schema migrations, automated `unittest` suites, the adversarial governance evaluation corpus, physical LoRA run manifests, and independent case-study verification reports. The remaining chapters review relevant literature, detail the system methodology and architecture, describe the experimental work across controlled case studies, present measured results and error analyses, and summarize conclusions and future research directions.
