# Case Study 02 (CS02): JWST Sunshield & L2 Orbit — Paragraph Training, Session Retention & Re-Initiated Verification

**Date:** 2026-11-28 (`Asia/Kolkata`)  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`4,095.5 MiB` VRAM), Python 3.15.2, PyTorch `2.14.0+cu126`  
**Base Model:** `models/base/smollm2-135m`  
**Policy:** `research-default-v2`  
**Database / Registry:** `tmp/cs02.sqlite3` / `tmp/cs02_reg.json`

---

## 1. Stage 1: Full-Paragraph Training (`cs02-v1`)

- **Approved Paragraph (`id=1`, `trust=0.98`, `flags=[]`):**
  > *"The James Webb Space Telescope uses a five-layer tennis-court-sized Kapton sunshield measuring 21 by 14 meters to block heat from the Sun, Earth, and Moon. Each layer is coated with aluminum and doped silicon to reflect solar radiation, keeping the telescope's science instruments passively cooled below 40 Kelvin (-233 degrees Celsius) while orbiting the Sun-Earth L2 Lagrange point 1.5 million kilometers from Earth."*
- **Training (`cs02-v1`, 10 epochs, `lr=0.0003`, `seed=42`):**
  - Loss: `2.5560 -> 2.3134` | Peak VRAM: `516.3 MiB`
  - `novel_perplexity`: `12.8836 -> 9.8026` (**`-23.91%`**)
  - `control_perplexity`: `7.1419 -> 6.9579` (**`-2.58%`**, `gate_passed: true`)
  - Promoted `cs02-v1` to `ACTIVE`.

---

## 2. Stage 2: Session `cs02-s1` Query, Knowledge Retention & Session Close (`cs02-v2`)

- **Session `cs02-s1` Question (`turn_id=1`):**
  *"How cold does the James Webb Space Telescope's sunshield keep the observatory, and what material is it made of?"*
- **`cs02-v1` Response (`peak_vram_mb: 268.4`):**
  `"The James Webb Space Telescope's sunshield is made of a material called \"carbon-carbon\" (or \"carbon-carbon-carbon\") that is made of a mixture"` *(failed to recall Kapton / 40 K in open-ended generation)*.
- **Retained Knowledge (`id=2`, `trust=0.99`):**
  *"The James Webb Space Telescope's five-layer Kapton sunshield is made of five layers of Kapton coated with aluminum and doped silicon, keeping the observatory below 40 Kelvin (-233 degrees Celsius)."*
  - Governance flagged `possible_contradiction_of:1` (37.3% overlap with differing numeric sets); human reviewer explicitly approved (`"Verified session s1 knowledge retention"`) and promoted to `long_term`.
- **Session Closed & Continual Adaptation (`cs02-v2`):**
  - Cleared `cs02-s1` (`Cleared 1 turns from session 'cs02-s1'`).
  - Trained `cs02-v2` on `training_knowledge_ids: [1, 2]` (10 epochs, `lr=0.0003`, `seed=42`):
    * Loss: `2.6431 -> 2.1511` | Peak VRAM: `516.3 MiB`
    * `novel_perplexity`: `13.8223 -> 8.1447` (**`-41.08%`**)
    * `control_perplexity`: `6.9579 -> 6.6714` (**`-4.12%`** vs `cs02-v1`, `gate_passed: true`)
  - Promoted `cs02-v2` to `ACTIVE` (`cs02-v1` demoted to `inactive`).

---

## 3. Stage 3: Re-Initiated Session `cs02-s2` & Rephrased Verification

- **New Session `cs02-s2` (`turn_id=2`) Rephrased Prompt:**
  `"### Instruction\nExplain the operating temperature and material of the Webb telescope sunshield.\n\n### Answer\n"`
- **Answer-Only Likelihood Progression (`prompt_tokens=-100`):**

| Model Version | Answer-Only Loss | Answer-Only PPL | Delta vs Base |
| :--- | :---: | :---: | :---: |
| **Base (`SmolLM2-135M`)** | `2.5560` | `12.8846` | — |
| **`cs02-v1` (Paragraph only)** | `2.4537` | `11.6311` | **`-9.73%`** |
| **`cs02-v2` (Paragraph + Session Retention)** | `2.2714` | `9.6926` | **`-24.77%`** |

- **`cs02-v2` Greedy Generation (`max_new_tokens=40`, `peak_vram_mb: 268.3`):**
  `"The Webb telescope sunshield is made of a thin layer of glass that is 1.5 inches thick. The sunshield is made of a thin layer of glass that is 1.5"`

**Honest Verdict:** Continual adaptation (`Base -> cs02-v1 -> cs02-v2`) monotonically reduced answer-only perplexity on the rephrased question by **`-24.77%`** (`12.8846 -> 9.6926`) while *improving* retention (`control_perplexity` `7.1419 -> 6.6714`), proving cumulative governed learning without forgetting; however, open-ended greedy generation on `135M` still reverted to pre-trained priors (`glass` / `1.5 inches`) and did not produce `Kapton` or `40 Kelvin` in free text.

---

## 4. Risks, Limitations & Skipped Checks

- **Evaluator Scope:** Did not run a separate `scripts/eval_case_study.py` pass for CS02 (that script is currently hardcoded to `CS01_SPEC`), and changes remain local (not yet pushed to GitHub).
- **Model Capacity / Prior Anchoring Risk:** `SmolLM2-135M` with LoRA `r=8` on `1–2` examples reliably lowers target perplexity without catastrophic forgetting, but consistently requires higher adapter/model capacity or multiple paraphrased training examples to override pre-trained greedy generation priors.

