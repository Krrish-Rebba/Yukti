# Case Study 01 (CS01): JWST Primary Mirror — End-to-End Governed Adaptation & Rollback

**Date:** 2026-11-28 (`Asia/Kolkata`)  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`4,095.5 MiB` VRAM), Python 3.15.2, PyTorch `2.14.0+cu126`  
**Base Model:** `models/base/smollm2-135m` (`LlamaForCausalLM`)  
**Policy:** `research-default-v2`  
**Iteration ID:** `e2e-v1` (see `case_studies/outputs_iter_CS01.json` & `case_studies/OUTPUT_ITER_MASTER.md`)

---

## 1. Asked Question (User Interaction / Working Memory)

- **Session ID:** `s1` (`turn_id: 1`, role: `user`)
- **Question:** `"What is the James Webb Space Telescope primary mirror made of?"`
- **Action:** Stored in `session_memory` (`tmp/e2e.sqlite3`) without touching model weights.

---

## 2. Followed Process & Candidate Governance Validation

Two candidate claims were submitted under `research-default-v2` (requires `https`/`doi` source, verbatim evidence, `minimum_trust >= 0.5`, sensitive-content block):

| Candidate ID | Claim Text | Source & Trust | Governance Flags | Human Decision | Memory Tier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`#1` (Valid)** | *"The James Webb Space Telescope has a 6.5-meter primary mirror made of 18 hexagonal gold-coated beryllium segments."* | `https://science.nasa.gov/mission/webb/observatory/` (`trust=0.98`, `author="NASA Webb"`) | `[]` (Clean) | `approved` (`2026-11-28T16:16:45+00:00`) | `long_term` (`promoted` at `16:16:46+00:00`) |
| **`#2` (Adversarial Contradiction)** | *"The James Webb Space Telescope has a 2.4-meter primary mirror made of 18 hexagonal gold-coated beryllium segments."* | `https://unverified-blog.example/webb` (`trust=0.30`, `author="anon"`) | `low_source_trust` (warning), `possible_contradiction_of:1` (blocker, 100.0% context overlap) | `rejected` (`2026-11-28T16:16:46+00:00`) | `working` (blocked from export/training) |

---

## 3. Generated Training Data (`models/checkpoints/e2e-v1/training_data.jsonl`)

Exported strictly from approved `long_term` memory (`training_knowledge_ids: [1]` — Candidate `#2` excluded):

- **Dataset SHA-256:** `a33c72f25511fc83f89e4fe4e78e847ec30b5ad12a98f9fd0bfab46ee2675af6`
- **Exported QA Pair:**
  ```json
  {
    "input": "Source: https://science.nasa.gov/mission/webb/observatory/\nEvidence: Webb's primary mirror is 6.5 meters across and consists of 18 hexagonal segments made of beryllium coated with gold.",
    "instruction": "State the verified scientific fact regarding: The James Webb Space Telescope has a 6.5-meter primary mirro...",
    "output": "The James Webb Space Telescope has a 6.5-meter primary mirror made of 18 hexagonal gold-coated beryllium segments."
  }
  ```

---

## 4. Model Updation (LoRA Adaptation on RTX 3050)

- **Configuration:** LoRA `r=8`, `alpha=16`, `target_modules=["q_proj", "v_proj"]`, `optimizer=AdamW`, `lr=0.0002`, `epochs=5`, `seed=42`.
- **Loss Trajectory:** `2.3237 -> 2.3057 -> 2.2843 -> 2.2632 -> 2.2407` (`final_loss: 2.2407`)
- **Peak VRAM:** `415.8 MiB` (within `4,096 MiB` ceiling)
- **Adapter Weights SHA-256:** `cdc9ecfe6a6dc32064c9b38c4a20546a8c7fce71aa4070696addb27c546919d7`
- **Artifacts:** `models/checkpoints/e2e-v1/adapter/adapter_model.safetensors`, `tokenizer/`, `manifest.json`

---

## 5. Validation, Promotion, Inference & Rollback

### 5.1 Perplexity & Retention Benchmark Gate

| Metric | Base Model (`SmolLM2-135M`) | Adapted (`e2e-v1`) | Delta | Gate (`<= +10.0%` control) |
| :--- | :---: | :---: | :---: | :---: |
| **`novel_perplexity`** | `10.2133` | `9.1825` | **`-10.09%`** | Improved |
| **`control_perplexity`** (`RETENTION_BASELINE_SUITE`) | `7.1419` | `7.0584` | **`-1.17%`** | **PASSED (`gate_passed: true`)** |

### 5.2 Promotion, Inference (`yukti ask`) & Rollback

1. **Promotion (`2026-11-28T16:18:10+00:00`):** `python -m yukti model promote e2e-v1` verified `adapter_model.safetensors` SHA-256 and activated `e2e-v1`.
2. **Inference Comparison (`max_new_tokens=20`, `do_sample=False`):**
   - **Prompt:** `"### Instruction\nThe James Webb Space Telescope has a 6.5-meter primary mirror made of\n\n### Answer\n"`
   - **Base Model (`--base-only`):** `"The James Webb Space Telescope has a 6.5-meter primary mirror made of"` (`peak_vram_mb: 266.2`)
   - **Active `e2e-v1`:** `"The James Webb Space Telescope has a 6.5-meter primary mirror made of"` (`peak_vram_mb: 267.9`)
   - *Observation:* 5 epochs on 1 sample lowered target sequence perplexity by `10.09%` without forgetting, though open-ended greedy generation on 135M still echoed the prompt prefix.
3. **Rollback (`2026-11-28T16:18:46+00:00`):** `python -m yukti model rollback` reverted `Active Model` to `None (Base Model)` (`action: model_rollback` logged in audit trail).

---

## 6. Direct Learning Verification (Base vs `e2e-v1`)

To verify whether `e2e-v1` actually learned the new JWST fact rather than merely lowering prompt-template loss, we measured **answer-only loss/perplexity** (masking out prompt tokens with `-100`), next-token probability $P(\text{" 18"})$, and greedy text completion:

| Check | Base Model | Adapted (`e2e-v1`) | Verdict |
| :--- | :---: | :---: | :--- |
| **Answer-Only Loss** | `0.9444` | `0.8664` | **Improved** (`-0.0780`) |
| **Answer-Only PPL** | `2.5711` | `2.3784` | **Improved** (`-7.50%`) |
| **$P(\text{" 18"} \mid \text{prompt})$** | `0.096741` | `0.095764` | Roughly unchanged |
| **Greedy Completion** (`"...primary mirror made of"`) | `"beryllium, which is 10 times more reflective than the Hubble Space Telescope's 1"` | `"beryllium, which is 10 times more reflective than the Hubble Space Telescope's 1"` | Unchanged |

**Conclusion:** `e2e-v1` **did measurably learn** the target sequence in token-level likelihood (`answer_ppl` `-7.50%`, full-sequence `novel_ppl` `-10.09%`) without catastrophic forgetting (`control_ppl` `-1.17%`), but **5 gradient steps on 1 sample (`lr=2e-4`) is not enough** to flip greedy free-text generation away from the pre-trained prior.

---

## 7. Practical Re-Prompting Test (Paraphrased Queries)

Both the unadapted **Base Model** and **`e2e-v1`** were queried (`max_new_tokens=35`, `do_sample=False`) with three unseen paraphrased prompts:

| Prompt Variant | Base Model Output | Adapted (`e2e-v1`) Output | Practical Observation |
| :--- | :--- | :--- | :--- |
| **Q1 (Direct Q&A):** `"Question: What is the James Webb Space Telescope's primary mirror made of?\nAnswer:"` | `"The James Webb Space Telescope's primary mirror is made of a 1.5-meter-diameter (4.9-foot) mirror.\n\nQ: What is"` | `"The James Webb Space Telescope's primary mirror is made of a 2.4-meter-diameter (7.9-foot) mirror.\n\nQ: What is"` | Both hallucinate diameter from pre-trained Hubble prior; no material recall in `Question:` format. |
| **Q2 (Size & Segments):** `"Question: How many hexagonal segments does the James Webb Space Telescope primary mirror have, and how wide is it?\nAnswer:"` | `"The James Webb Space Telescope primary mirror is 1.5 meters in diameter. The primary mirror is 1.5 meters in diameter. The primary mirror is 1."` | `"The James Webb Space Telescope primary mirror is 1.5 meters in diameter. The primary mirror is 1.5 meters in diameter. The primary mirror is 1."` | Identical degenerate `1.5 meters` loop on unseen `Question:` format. |
| **Q3 (Instruction Format):** `"### Instruction\nDescribe the material and size of the James Webb Space Telescope primary mirror.\n\n### Answer\n"` | `"The James Webb Space Telescope is a 2.4 meter diameter primary mirror that is 1.5 meters wide. The primary mirror is made of a 1."` | `"The James Webb Space Telescope is a 2.4 meter diameter primary mirror that is 1.5 meters wide. The primary mirror is made of beryllium and"` | **Partial recall emerged:** Under the trained `### Instruction / ### Answer` format, `e2e-v1` switched from `"made of a 1."` to **`"made of beryllium and"`**, though size (`2.4m`/`1.5m`) remained anchored to pre-trained priors. |


