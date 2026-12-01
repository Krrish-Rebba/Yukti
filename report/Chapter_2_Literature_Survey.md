# Chapter 2 Literature Survey

## 2.1 Review approach

The design of Yukti separates foundational machine learning research, prior empirical work conducted by the project team, and systems-engineering specifications. Peer-reviewed literature establishes why parametric memory updates, hierarchical memory separation, and continual-learning retention gates are necessary; the team's prior research paper and preliminary feasibility experiments document the failure modes of autonomous statistical gating on consumer hardware; and framework specifications define how low-rank adaptation and transactional persistence are implemented.

## 2.2 Prior research by the project team

Prior to building the full Yukti framework, the project team authored a foundational research paper, *Yukti: A Resource-Bounded Epistemic Governance and Continuous Model Adaptation Architecture for Small Language Models* (Rebbawar, Chandane, and Shinde, 2026) [1], accompanied by an empirical feasibility milestone archived locally under `legacy/rm/`. That preliminary work evaluated an asymmetric Teacher–Student dual-SLM distillation pipeline (`SmolLM2-360M-Instruct` Teacher and `SmolLM2-135M` Student) on an NVIDIA RTX 3050 (4 GB VRAM) across 15 case studies.

The team's prior study established two decisive architectural findings:
1. **Mechanical feasibility of sequential VRAM purging:** Alternately loading and purging Teacher and Student models kept peak VRAM below 4 GB without out-of-memory failures, and isolating noise gradients inside a LoRA (`r=8`) adapter preserved base weights $W_0$ while unconstrained full-parameter updates collapsed to `NaN` within 15 steps [1].
2. **Failure of autonomous token-entropy gating:** A High-Entropy Sum (HES) gatekeeper based on Shannon token entropy [11] failed when presented with logically invalid but lexically diverse reasoning (e.g., false mathematical proofs), proving that statistical entropy is blind to factual validity and semantic contradiction [1].

These findings directly motivated Yukti's transition from autonomous statistical gating to a decoupled, provenance-bearing epistemic governance plane.

## 2.3 Self-adapting models, retrieval separation, and tiered memory

Zweiger et al. (2025) introduced SEAL (*Self-Adapting Language Models*), allowing LLMs to generate synthetic self-edits and apply persistent weight updates through an outer reinforcement-learning loop [2]. While SEAL demonstrates autonomous knowledge incorporation, its reliance on cluster-scale validation rollouts, task-specific reward scorers, and monolithic self-editing leaves consumer hardware out of reach and risks recursive representational drift and catastrophic forgetting [2].

To avoid conflating raw dialogue with durable knowledge, Yukti draws on two complementary paradigms:
- **Retrieval-Augmented Generation (RAG):** Lewis et al. (2020) showed that coupling a parametric model with an explicit non-parametric memory index preserves inspectable provenance and decouples knowledge storage from weight updates [3].
- **Tiered Memory Management:** Packer et al. (2023) in MemGPT modeled LLMs after operating systems with hierarchical memory tiers (main context vs. archival storage) [4].

Yukti adapts these principles into a two-tier SQLite knowledge store (`working` vs. `long_term`) alongside `session_memory`, keeping provenance-bearing records authoritative outside model weights.

## 2.4 Parameter-efficient adaptation and model editing

Direct weight-editing methods such as ROME (Meng et al., 2022) locate and modify factual associations in mid-layer MLP modules via rank-one updates [7], while parameter-efficient fine-tuning methods such as LoRA (Hu et al., 2021) freeze pre-trained weights $W_0$ and inject trainable low-rank matrices $\Delta W = \frac{\alpha}{r}(BA)$ [5]. QLoRA (Dettmers et al., 2023) further compresses base weights into 4-bit NormalFloat (`nf4`) representation to fit consumer GPUs [6].

In Yukti, LoRA (`r=8`, `alpha=16`, `q_proj`/`v_proj`) is applied to `SmolLM2-135M` (Allal et al., 2025) [10], restricting trainable state to 460,800 parameters (0.3414% of base weights). Keeping $W_0$ immutable enables deterministic versioned rollback by switching or detaching adapter artifacts.

## 2.5 Catastrophic forgetting and continual learning evaluation

Kirkpatrick et al. (2017) formalized the stability–plasticity dilemma in neural networks, showing that unconstrained sequential updates overwrite parameters critical to prior tasks [8]. Chen et al. (2026) surveyed continual learning in Large Language Models and emphasized that adaptation frameworks must pair target acquisition metrics with explicit forgetting and transfer evaluations [9].

Yukti operationalizes this requirement through a mandatory pre/post evaluation sandbox in `trainer.py` and `registry.py`, gating adapter promotion on a fixed `RETENTION_BASELINE_SUITE` (`<= 10.0%` control-perplexity degradation).

## 2.6 Transactional integrity and artifact verification

Dependable AI frameworks also require deterministic state-integrity guarantees. SQLite's ACID transaction semantics ensure that candidate state transitions and append-only `decisions` audit entries commit atomically or roll back together [12]. Cryptographic SHA-256 hashing of exported training datasets and `.safetensors` adapter weights (managed via Hugging Face PEFT [13] and Python's standard library [14]) provides verifiable lineage between approved governance records and active inference weights.

## 2.7 Technology and design synthesis

Table 2.1 maps each foundational source to its specific architectural realization in Yukti.

**Table 2.1 Literature and design synthesis**

| Source / Foundation | Relevant insight | Yukti architectural application |
| :--- | :--- | :--- |
| Rebbawar, Chandane, & Shinde (2026) [1] | Preliminary 15-case milestone proved 4 GB LoRA feasibility but exposed HES entropy blindness to false claims. | Replaced autonomous entropy gating with deterministic multi-vector epistemic triage and human review. |
| Zweiger et al. (2025) — SEAL [2] | RL-based self-editing requires cluster compute and risks forgetting under sequential updates. | Replaced autonomous RL self-edits with human-governed, offline, bounded LoRA updates. |
| Lewis et al. (2020) — RAG [3] | Non-parametric retrieval preserves provenance separately from model weights. | Authoritative SQLite knowledge store with source URIs and evidence locators. |
| Packer et al. (2023) — MemGPT [4] | Hierarchical memory tiers separate transient context from durable storage. | Distinct `session_memory`, `working` tier, and `long_term` tier. |
| Hu et al. (2021) & Dettmers et al. (2023) [5], [6] | Frozen base weights with low-rank adapters and quantization isolate updates within low VRAM. | Adapter-only LoRA (`r=8`, `alpha=16`, `q_proj`/`v_proj`) on `SmolLM2-135M` [10] with immutable base weights. |
| Meng et al. (2022) & Kirkpatrick et al. (2017) [7], [8] | Weight edits risk collateral interference and catastrophic forgetting across prior capabilities. | Subspace isolation paired with explicit pre/post control evaluation. |
| Chen et al. (2026) [9] | Continual learning requires explicit forgetting and transfer evaluation. | Fixed `RETENTION_BASELINE_SUITE` and `<= 10.0%` control-perplexity promotion gate. |
| SQLite ACID, PEFT, Python Stdlib [12]–[14] | Atomic state transitions and content addressing prevent silent corruption. | Transactional `knowledge`/`decisions` writes, non-overwriting backup/restore, and SHA-256 verification. |

## 2.8 Project contribution

Yukti's primary contribution is an **integrated, governance-first AI architecture** rather than a new optimization algorithm. By binding provenance-aware intake, versioned policy snapshots, multi-vector triage, mandatory human review, approved-only dataset export, bounded CUDA LoRA adaptation, retention gating, and SHA-256 verified rollback into a single inspectable pipeline, the framework demonstrates how future self-adaptive AI systems can be engineered to fail safely and remain accountable on consumer hardware.
