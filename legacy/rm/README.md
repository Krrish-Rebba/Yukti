# Dual-SLM Self-Adapting AI Implementation

This project implements an applied "Self-Adapting Learning-Based AI" using an asymmetric Teacher-Student dual-SLM architecture, exactly as detailed in the system prompt.

## End Goal and Completion Status

**End goal:** demonstrate and document a reproducible, edge-viable
Teacher-Student adaptation pipeline that can incorporate new knowledge on a
4 GB VRAM device while preserving prior capabilities. The completed research
is intended to supply the physical training and evaluation evidence for a
subsequent governed-learning system, rather than to make unguided adaptation
safe for production use.

**Current completion: approximately 90% of the original research prototype.**
The core pipeline, 15 case studies, physical LoRA artifacts, and comparative
findings have been produced. Remaining work is automated regression testing,
a clean reproducible experiment runner with pinned environments, and
integration with provenance-aware human governance before any production
deployment. This is a scope-completion estimate, not a claim of production
readiness or universal safety.

## Project Structure
- `main.py`: The core pipeline executing the 4 constraints sequentially.
- `requirements.txt`: Required dependencies.


## Key Features & Constraints Honored
1. **Hardware Constraints:** Designed specifically to fit within a 4GB VRAM environment (RTX 3050). The pipeline aggressively unloads models, performs garbage collection, and clears CUDA cache between phases so that Teacher and Student never coexist in VRAM.
2. **Phase 1 (Generation):** Loads the Teacher model in 4-bit, captures step-by-step reasoning texts along with raw token logits.
3. **Phase 2 (Governance Plane):** An algorithmic gatekeeper that evaluates token-level softmax probabilities to calculate High-Entropy Sum (HES) to identify quality representations and filter out low-entropy (potentially degenerate) responses.
4. **Phase 3 (Update):** Instantiates the raw Student model, configures it with LoRA adapters (targeting `q_proj` and `v_proj`, rank=8, alpha=16) and performs Supervised Fine-Tuning (SFT) over the curated generated dataset. Batch size is 1 with `gradient_accumulation_steps=4` to optimize memory.

*Note on Models*: The Original plan requested `SmolLM3-360M-Instruct` and `SmolLM3-135M-Base`. Given `SmolLM3` is not publicly available on Hugging Face yet, the highly similar `HuggingFaceTB/SmolLM2-360M-Instruct` and `HuggingFaceTB/SmolLM2-135M` variants have been used.

## Usage
Install dependencies:
```bash
pip install -r requirements.txt
```

Run the pipeline:
```bash
python main.py
```

## Checkpoints & Output Artifacts
All physical LoRA checkpoints, adapter weights, tokenizer configs, and step-by-step training telemetry logs are committed and version-controlled directly in this repository:
* **Tracked LoRA Checkpoints:** Checkpoint directories (`checkpoint-15/`) across Case Studies (`outputs_iter_CS1` to `CS9`, `CS11`, `CS13`, and `CS14`) contain the full training states (`trainer_state.json`, `adapter_model.safetensors`, `optimizer.pt`, `training_args.bin`).
* **Case Study 10 Exclusion Notice:** In **Case Study 10** (Full-Parameter Collapse test), the Student model was trained without a LoRA adapter, generating full dense parameter weights (`model.safetensors` ~269 MB) and full optimizer states (`optimizer.pt` ~538 MB) totaling ~773 MB. To strictly comply with GitHub's 100 MB per-file limit, the raw binary checkpoint weights for CS10 (`outputs_iter_CS10/checkpoint-15/`) are excluded from Git tracking via `.gitignore`. Complete training logs, loss explosions, and empirical collapse telemetry for CS10 remain fully documented in [`Findings/CaseStudy10.md`](Findings/CaseStudy10.md) and [`Findings/CaseStudy_Master_Data.xlsx`](Findings/CaseStudy_Master_Data.xlsx).

## Contributors
- [Krrish Rebba](https://github.com/Krrish-Rebba)
- [Pranav H C](https://github.com/Pranavhc)


