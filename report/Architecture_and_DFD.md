# Yukti System Architecture and Data Flow Diagrams

This document presents the implemented **Layered System Architecture**, **DFD Level 0 (Context Diagram)**, and **DFD Level 1 (Process Decomposition)** for Yukti, grounded in `src/yukti/` (`cli.py`, `dashboard.py`, `store.py`, `governance.py`, `policy.py`, `datasets.py`, `trainer.py`, `registry.py`).

---

## 1. Layered System Architecture

The architecture enforces a strict separation between the **CPU Governance Plane** (zero third-party dependencies, Python 3.15.2 + SQLite) and the **Isolated GPU Adaptation Plane** (CUDA-only PyTorch/Transformers/PEFT via `scripts/run_ml_pipeline.ps1`). Untrusted inputs and automated triage signals cannot directly mutate `long_term` memory or model weights.

```mermaid
flowchart TB
    subgraph Entry["1. User & Operator Interfaces (CPU)"]
        CLI["Unified CLI (src/yukti/cli.py)"]
        DASH["Local Web Dashboard (src/yukti/dashboard.py :8000)"]
    end

    subgraph GovPlane["2. CPU Governance & Memory Plane (Zero-Dependency Stdlib)"]
        POLICY["Policy Catalog Loader (src/yukti/policy.py)"]
        TRIAGE["Multi-Vector Epistemic Triage (src/yukti/governance.py)"]
        STORE["ACID Persistence & Audit Engine (src/yukti/store.py)"]
        DATA["Curated Fixtures & Retention Suite (src/yukti/datasets.py)"]
    end

    subgraph Persistence["3. Local Persistence & Config Stores"]
        DB[("SQLite: data/yukti.sqlite3\n(session_memory, knowledge, decisions)")]
        POLJSON[("Policy Catalog\n(config/policies.json)")]
    end

    subgraph GPUPlane["4. Isolated CUDA Adaptation & Verification Plane"]
        WRAP["GPU Wrapper (scripts/run_ml_pipeline.ps1)"]
        TRAIN["LoRA Trainer & Perplexity Eval (src/yukti/trainer.py)"]
        REG["Model Registry & Rollback (src/yukti/registry.py)"]
    end

    subgraph Artifacts["5. Model & Artifact Storage (<= 20 GB Ceiling)"]
        BASE[("Frozen Base Model\n(models/base/smollm2-135m)")]
        CKPT[("Adapter Checkpoints & Manifests\n(models/checkpoints/<ver>/)")]
        REGJSON[("Version Manifest\n(models/registry.json)")]
    end

    CLI --> POLICY
    CLI --> TRIAGE
    CLI --> STORE
    CLI --> WRAP
    CLI --> REG
    DASH --> STORE
    DASH --> POLICY
    DASH --> REG

    POLICY --> POLJSON
    TRIAGE --> STORE
    STORE --> DB
    DATA --> STORE
    DATA --> TRAIN

    WRAP --> TRAIN
    STORE -- "Approved long_term Export (JSONL + SHA-256)" --> TRAIN
    BASE --> TRAIN
    TRAIN --> CKPT
    TRAIN --> REG
    REG --> REGJSON
    REG -- "Verify SHA-256 & <=10% Control PPL" --> CKPT
```

**Figure 1.1 Yukti Layered Architecture and Trust Boundaries**

---

## 2. Data Flow Diagram — Level 0 (Context Diagram)

Level 0 models Yukti as a single system boundary interacting with three external entities: the **Researcher / Submitter**, the **Human Reviewer / Operator**, and the **Local Hardware & Storage Environment** (RTX 3050 4 GB VRAM + local filesystem).

```mermaid
flowchart LR
    SUB["Researcher / Submitter"]
    REV["Human Reviewer / Operator"]
    HW["Local CUDA GPU & Filesystem"]

    SYS(("0.0\nYukti Governed\nContinual-Learning\nFramework"))

    SUB -- "Session turns, Candidate claims\n(text, source URI, evidence, trust)" --> SYS
    SYS -- "Triage flags, search results,\ndashboard views" --> SUB

    REV -- "Review decisions (approve/reject/defer),\nPromote commands, Train/Rollback triggers" --> SYS
    SYS -- "Pending queue, audit trail (decisions),\nbenchmark metrics, registry status" --> REV

    SYS -- "CUDA LoRA training & inference,\nSQLite backups & checkpoints" --> HW
    HW -- "VRAM/disk telemetry, base weights,\nperplexity measurements, SHA-256 digests" --> SYS
```

**Figure 2.1 DFD Level 0 — System Context Diagram**

---

## 3. Data Flow Diagram — Level 1 (Core Process Decomposition)

Level 1 decomposes `0.0 Yukti` into seven numbered processes and six persistent data stores (`D1`–`D6`), showing how candidate claims progress from intake through governance, adaptation, and versioned rollback.

```mermaid
flowchart TB
    SUB["Researcher / Submitter"]
    REV["Human Reviewer / Operator"]

    P1(("1.0\nSession &\nCandidate Intake"))
    P2(("2.0\nPolicy & Epistemic\nTriage"))
    P3(("3.0\nHuman Review &\nTier Promotion"))
    P4(("4.0\nFrozen Approved\nExport"))
    P5(("5.0\nCUDA LoRA Train &\nRetention Eval"))
    P6(("6.0\nModel Registry,\nGate & Rollback"))
    P7(("7.0\nObservability &\nBackup/Restore"))

    D1[("D1: session_memory")]
    D2[("D2: knowledge\n(working / long_term)")]
    D3[("D3: decisions\n(Append-Only Audit)")]
    D4[("D4: config/policies.json")]
    D5[("D5: training_data.jsonl\n& checkpoints/")]
    D6[("D6: models/registry.json")]

    SUB -- "Session turn" --> P1
    P1 -- "Write turn" --> D1
    SUB -- "Claim + provenance" --> P1
    P1 -- "Candidate payload" --> P2

    D4 -- "Active policy rules" --> P2
    D2 -- "Existing records\n(for conflict/dup check)" --> P2
    P2 -- "Pending row + flags +\nimmutable policy_snapshot" --> D2
    P2 -- "submitted event" --> D3

    D2 -- "Pending candidates & flags" --> P3
    REV -- "approve / reject / defer /\npromote" --> P3
    P3 -- "Update status & tier\n(working -> long_term)" --> D2
    P3 -- "approved / promoted /\nwithdrawn event" --> D3

    D2 -- "Filter: approved + long_term +\nallow_training=true" --> P4
    P4 -- "Write JSONL + dataset_sha256" --> D5
    P4 -- "exported event" --> D3

    D5 -- "Approved JSONL" --> P5
    P5 -- "Adapter weights, manifest.json,\nnovel & control PPL, peak VRAM" --> D5
    P5 -- "Candidate metrics & hashes" --> P6

    D5 -- "Verify adapter SHA-256" --> P6
    REV -- "model promote / rollback" --> P6
    P6 -- "Update active_version &\nstatus" --> D6
    P6 -- "model_promoted /\nmodel_rollback event" --> D3

    D1 --> P7
    D2 --> P7
    D3 --> P7
    D4 --> P7
    D6 --> P7
    P7 -- "Dashboard UI, search results,\nnon-overwriting SQLite backup" --> REV
```

**Figure 3.1 DFD Level 1 — Core Process and Data Store Decomposition**
