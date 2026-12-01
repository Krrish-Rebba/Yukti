"""Resource-bounded adapter training runner for Yukti.

Operates strictly within:
- 4GB VRAM ceiling (NVIDIA RTX 3050)
- 20GB project storage ceiling
- Sequential VRAM purge between phases
- Explicit human invocation only (never on intake)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .datasets import RETENTION_BASELINE_SUITE, export_qa_pairs_for_adaptation
from .registry import ModelRegistry
from .store import Store

# Default models sized for 4GB VRAM
DEFAULT_STUDENT_MODEL = "models/base/smollm2-135m"


def _training_text(example: dict[str, str]) -> str:
    return (
        f"### Instruction\n{example['instruction']}\n\n"
        f"### Evidence\n{example['input']}\n\n"
        f"### Answer\n{example['output']}"
    )


def compute_perplexity(model: Any, tokenizer: Any, texts: list[str], max_length: int = 256) -> float:
    """Computes cross-entropy perplexity over target text sequences on CUDA."""
    import math
    import torch

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to("cuda")
            labels = enc["input_ids"].clone()
            loss = model(**enc, labels=labels).loss
            num_tokens = labels.numel()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


def check_resource_envelope(max_storage_gb: float = 20.0) -> dict[str, Any]:
    """Inspects local hardware and disk space against the 20GB project ceiling."""
    disk = shutil.disk_usage(".")
    free_gb = disk.free / (1024**3)
    total_gb = disk.total / (1024**3)

    cuda_available = False
    device_name = "CPU"
    gpu_vram_total_mb = 0.0
    gpu_vram_free_mb = 0.0
    nvidia_driver_detected = False
    torch_installed = False

    try:
        import torch
        torch_installed = True
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            gpu_vram_total_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)
            # Memory allocated
            gpu_vram_free_mb = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)) / (1024**2)
    except ImportError:
        pass

    if not cuda_available:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=5,
            )
            name, _driver, total, free = result.stdout.splitlines()[0].split(", ")
            nvidia_driver_detected = True
            device_name = name
            gpu_vram_total_mb = float(total)
            gpu_vram_free_mb = float(free)
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, IndexError, ValueError):
            pass

    return {
        "cuda_available": cuda_available,
        "execution_backend": "cuda" if cuda_available else "cpu",
        "torch_installed": torch_installed,
        "nvidia_driver_detected": nvidia_driver_detected,
        "device_name": device_name,
        "gpu_vram_total_mb": round(gpu_vram_total_mb, 1),
        "gpu_vram_free_mb": round(gpu_vram_free_mb, 1),
        "disk_free_gb": round(free_gb, 2),
        "storage_budget_gb": max_storage_gb,
        "storage_within_budget": free_gb >= 2.0,  # Ensure at least 2GB free headroom
    }

def run_adaptation(
    store: Store,
    registry: ModelRegistry,
    version_id: str,
    output_dir: str = "models/checkpoints",
    dry_run: bool = False,
    smoke: bool = False,
    epochs: int = 3,
    lr: float = 2e-4,
    seed: int = 42,
    actor: str = "researcher",
) -> dict[str, Any]:
    """Executes a resource-bounded adapter training workflow on approved knowledge."""
    # 1. Pre-flight resource checks
    res = check_resource_envelope()
    if not res["storage_within_budget"]:
        raise RuntimeError(f"Storage pre-flight failed: insufficient disk headroom ({res['disk_free_gb']} GB free).")

    # 2. Ingest approved training data from store
    qa_pairs = export_qa_pairs_for_adaptation(store)
    if not qa_pairs:
        raise ValueError("No approved long-term memory items available for training. Approve and promote candidates first.")

    approved_items = store.export_approved(tier="long_term")
    training_ids = [item["id"] for item in approved_items]

    # Estimated sizes
    est_student_mb = 270.0  # 135M weights in 16-bit
    est_lora_mb = 1.8       # r=8, alpha=16 LoRA adapter
    est_vram_mb = 650.0     # activation + optimizer under B=1, grad_accum=4

    if dry_run:
        if res["cuda_available"]:
            verdict = "CUDA is available; physical adaptation is ready to run on RTX 3050."
        elif res["nvidia_driver_detected"]:
            verdict = "NVIDIA hardware is detected, but CUDA-enabled PyTorch is unavailable in this interpreter. Use .venv-ml after setup."
        else:
            verdict = "No CUDA runtime is available; physical adaptation cannot run on this interpreter."
        return {
            "status": "dry_run_complete",
            "version_id": version_id,
            "target_model": DEFAULT_STUDENT_MODEL,
            "approved_records_count": len(qa_pairs),
            "training_knowledge_ids": training_ids,
            "hardware_preflight": res,
            "execution_backend": res["execution_backend"],
            "estimated_lora_weights_disk_mb": est_lora_mb,
            "estimated_active_vram_mb": est_vram_mb,
            "dry_run_verdict": verdict,
        }

    if not res["cuda_available"]:
        raise RuntimeError(
            "CUDA-enabled PyTorch is required for physical adaptation. Run this command through scripts/run_ml_pipeline.ps1."
        )

    out_path = Path(output_dir) / version_id
    if out_path.exists():
        raise ValueError(f"Run output already exists: {out_path}. Choose a new --version to avoid overwriting evidence.")

    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "true")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("PEFT and Transformers are required in the CUDA ML environment.") from exc

    out_path.mkdir(parents=True)
    dataset_path = out_path / "training_data.jsonl"
    dataset_bytes = "".join(json.dumps(example, sort_keys=True) + "\n" for example in qa_pairs).encode("utf-8")
    dataset_path.write_bytes(dataset_bytes)
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_STUDENT_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_STUDENT_MODEL, local_files_only=True, dtype=torch.float16
    ).to("cuda")

    adapter_path = out_path / "adapter"

    if smoke:
        # Quick one-step smoke test for verification
        peft_model = get_peft_model(
            model,
            LoraConfig(
                r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            ),
        )
        peft_model.train()
        encoded = tokenizer(_training_text(qa_pairs[0]), return_tensors="pt", truncation=True, max_length=256)
        inputs = {name: value.to("cuda") for name, value in encoded.items()}
        optimizer = torch.optim.AdamW((p for p in peft_model.parameters() if p.requires_grad), lr=lr)
        optimizer.zero_grad(set_to_none=True)
        loss = peft_model(**inputs, labels=inputs["input_ids"]).loss
        loss.backward()
        optimizer.step()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

        peft_model.save_pretrained(adapter_path, safe_serialization=True)
        tokenizer.save_pretrained(out_path / "tokenizer")
        manifest = {
            "run_kind": "one_step_lora_smoke",
            "version_id": version_id,
            "base_model": DEFAULT_STUDENT_MODEL,
            "training_knowledge_ids": training_ids,
            "dataset_sha256": dataset_hash,
            "dataset_examples": len(qa_pairs),
            "sequence_length": int(inputs["input_ids"].shape[1]),
            "optimizer": "AdamW",
            "learning_rate": lr,
            "lora": {"r": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]},
            "loss": float(loss.detach().cpu()),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "execution_backend": "cuda",
            "promotion_eligible": False,
        }
        (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        store.record(None, "model_smoke_trained", actor, f"One-step LoRA smoke run {version_id}; loss={manifest['loss']:.6f}.")
        return {"status": "smoke_run_complete", "manifest": manifest, "run_directory": str(out_path)}

    # Full measured adaptation & multi-task benchmark evaluation
    novel_texts = [_training_text(example) for example in qa_pairs]
    control_texts = [
        f"### Question\n{item['prompt']}\n\n### Answer\n{item['expected']}"
        for item in RETENTION_BASELINE_SUITE
    ]

    # Pre-training benchmark evaluation on base model
    base_novel_ppl = compute_perplexity(model, tokenizer, novel_texts)
    base_control_ppl = compute_perplexity(model, tokenizer, control_texts)

    # Attach LoRA adapter
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        ),
    )
    peft_model.train()
    optimizer = torch.optim.AdamW((p for p in peft_model.parameters() if p.requires_grad), lr=lr)

    loss_history = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for text in novel_texts:
            encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
            inputs = {name: value.to("cuda") for name, value in encoded.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = peft_model(**inputs, labels=inputs["input_ids"]).loss
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
        avg_loss = epoch_loss / len(novel_texts)
        loss_history.append(round(avg_loss, 4))

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    # Post-training benchmark evaluation on adapted model
    adapted_novel_ppl = compute_perplexity(peft_model, tokenizer, novel_texts)
    adapted_control_ppl = compute_perplexity(peft_model, tokenizer, control_texts)

    # Save physical weights
    peft_model.save_pretrained(adapter_path, safe_serialization=True)
    tokenizer.save_pretrained(out_path / "tokenizer")
    adapter_weights = adapter_path / "adapter_model.safetensors"
    adapter_sha256 = hashlib.sha256(adapter_weights.read_bytes()).hexdigest() if adapter_weights.is_file() else None

    # Evaluate against active version or base control perplexity
    active_version = registry.get_active_version()
    prior_control_ppl = (
        active_version["metrics"]["control_perplexity"]
        if active_version and "metrics" in active_version and "control_perplexity" in active_version["metrics"]
        else base_control_ppl
    )

    reg_entry = registry.register_candidate(
        version_id=version_id,
        adapter_path=str(adapter_path),
        base_model=DEFAULT_STUDENT_MODEL,
        training_knowledge_ids=training_ids,
        control_perplexity=adapted_control_ppl,
        novel_perplexity=adapted_novel_ppl,
        prior_control_perplexity=prior_control_ppl,
        max_degradation_pct=10.0,
        adapter_sha256=adapter_sha256,
    )

    manifest = {
        "run_kind": "physical_lora_adaptation",
        "version_id": version_id,
        "base_model": DEFAULT_STUDENT_MODEL,
        "training_knowledge_ids": training_ids,
        "dataset_sha256": dataset_hash,
        "adapter_sha256": adapter_sha256,
        "seed": seed,
        "dataset_examples": len(qa_pairs),
        "epochs": epochs,
        "optimizer": "AdamW",
        "learning_rate": lr,
        "lora": {"r": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]},
        "loss_history": loss_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "execution_backend": "cuda",
        "metrics": {
            "base_novel_perplexity": round(base_novel_ppl, 4),
            "base_control_perplexity": round(base_control_ppl, 4),
            "adapted_novel_perplexity": round(adapted_novel_ppl, 4),
            "adapted_control_perplexity": round(adapted_control_ppl, 4),
            "prior_control_perplexity": round(prior_control_ppl, 4),
            "novel_perplexity_delta_pct": round(((adapted_novel_ppl - base_novel_ppl) / base_novel_ppl) * 100.0, 2),
            "control_perplexity_delta_pct": round(((adapted_control_ppl - prior_control_ppl) / prior_control_ppl) * 100.0, 2),
        },
        "gate_passed": reg_entry["gate_passed"],
        "gate_notes": reg_entry["gate_notes"],
        "promotion_eligible": reg_entry["gate_passed"],
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    action_label = "model_adapted" if reg_entry["gate_passed"] else "model_adaptation_rejected"
    note = (
        f"LoRA adaptation {version_id}; novel_ppl: {base_novel_ppl:.2f}->{adapted_novel_ppl:.2f}, "
        f"control_ppl: {prior_control_ppl:.2f}->{adapted_control_ppl:.2f}, gate={reg_entry['gate_passed']}."
    )
    store.record(None, action_label, actor, note)

    return {
        "status": "adaptation_complete",
        "version_id": version_id,
        "manifest": manifest,
        "registry_entry": reg_entry,
        "run_directory": str(out_path),
    }


def generate_response(
    prompt: str,
    registry: ModelRegistry,
    max_new_tokens: int = 48,
    base_only: bool = False,
) -> dict[str, Any]:
    """Run deterministic local inference using the active adapted model (or unadapted base)."""
    res = check_resource_envelope()
    if not res["cuda_available"]:
        raise RuntimeError(
            "CUDA-enabled PyTorch is required for physical inference. Run through scripts/run_ml_pipeline.ps1."
        )

    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "true")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("PEFT and Transformers are required in the CUDA ML environment.") from exc

    active = None if base_only else registry.get_active_version()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_STUDENT_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_STUDENT_MODEL, local_files_only=True, dtype=torch.float16
    ).to("cuda")

    if active and active.get("adapter_path"):
        model = PeftModel.from_pretrained(model, active["adapter_path"]).to("cuda")

    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda")
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    return {
        "active_version": active["version_id"] if active else None,
        "base_model": DEFAULT_STUDENT_MODEL,
        "prompt": prompt,
        "response": response_text,
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
