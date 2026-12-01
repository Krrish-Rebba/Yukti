"""Test physical LoRA adaptation and perplexity evaluation on RTX 3050."""

import math
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "true")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from yukti.datasets import CURATED_SCIENCE_KNOWLEDGE, RETENTION_BASELINE_SUITE


MODEL_PATH = "models/base/smollm2-135m"


def format_qa(instruction: str, evidence: str, answer: str) -> str:
    return f"### Instruction\n{instruction}\n\n### Evidence\n{evidence}\n\n### Answer\n{answer}"


def format_retention(item: dict) -> str:
    return f"### Question\n{item['prompt']}\n\n### Answer\n{item['expected']}"


def compute_perplexity(model, tokenizer, texts: list[str]) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to("cuda")
            labels = enc["input_ids"].clone()
            loss = model(**enc, labels=labels).loss
            num_tokens = labels.numel()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return 1

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, local_files_only=True, dtype=torch.float16
    ).to("cuda")

    novel_texts = [
        format_qa(item["text"], item["evidence"], item["text"])
        for item in CURATED_SCIENCE_KNOWLEDGE
    ]
    control_texts = [format_retention(item) for item in RETENTION_BASELINE_SUITE]

    # 1. Base model baseline evaluation
    base_novel_ppl = compute_perplexity(model, tokenizer, novel_texts)
    base_control_ppl = compute_perplexity(model, tokenizer, control_texts)
    print(f"Base Model Novel PPL:   {base_novel_ppl:.4f}")
    print(f"Base Model Control PPL: {base_control_ppl:.4f}")

    # 2. Attach LoRA
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.train()

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)

    # 3. Train for 3 epochs
    epochs = 3
    print(f"Training LoRA for {epochs} epochs over {len(novel_texts)} examples...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for text in novel_texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to("cuda")
            inputs = {k: v for k, v in enc.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=inputs["input_ids"]).loss
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_epoch_loss = epoch_loss / len(novel_texts)
        print(f"  Epoch {epoch+1}/{epochs} - Avg Loss: {avg_epoch_loss:.4f}")

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"Peak VRAM: {peak_vram_mb:.1f} MiB")

    # 4. Evaluate Adapted model
    adapted_novel_ppl = compute_perplexity(model, tokenizer, novel_texts)
    adapted_control_ppl = compute_perplexity(model, tokenizer, control_texts)
    print(f"Adapted Novel PPL:      {adapted_novel_ppl:.4f} (delta: {adapted_novel_ppl - base_novel_ppl:.4f})")
    print(f"Adapted Control PPL:    {adapted_control_ppl:.4f} (delta: {adapted_control_ppl - base_control_ppl:.4f})")

    control_pct_change = ((adapted_control_ppl - base_control_ppl) / base_control_ppl) * 100.0
    novel_pct_change = ((adapted_novel_ppl - base_novel_ppl) / base_novel_ppl) * 100.0
    print(f"Control PPL change:     {control_pct_change:+.2f}%")
    print(f"Novel PPL change:       {novel_pct_change:+.2f}%")

    gate_pass = control_pct_change <= 10.0
    print(f"Benchmark Gate Passed:  {gate_pass}")


if __name__ == "__main__":
    main()
