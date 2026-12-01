"""Read-only CUDA load gate for Yukti's local 135M base model."""

from __future__ import annotations

import os

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "true")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = "models/base/smollm2-135m"


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch is required for this GPU model-load gate.")

    torch.cuda.empty_cache()
    free_before, _ = torch.cuda.mem_get_info(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, local_files_only=True, dtype=torch.float16
    ).to("cuda").eval()
    tokens = tokenizer("Water is composed of", return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model(**tokens)
    free_after, _ = torch.cuda.mem_get_info(0)

    print(f"model_loaded={model.__class__.__name__}")
    print(f"logits_shape={tuple(output.logits.shape)}")
    print(f"cuda_free_before_mb={free_before / 1024 / 1024:.1f}")
    print(f"cuda_free_after_mb={free_after / 1024 / 1024:.1f}")
    print(f"cuda_used_mb={(free_before - free_after) / 1024 / 1024:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
