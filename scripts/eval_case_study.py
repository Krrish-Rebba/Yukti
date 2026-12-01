"""Reproducible, read-only factual & likelihood evaluator for Yukti case studies (CS01 & CS02)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "true")

BASE_MODEL = "models/base/smollm2-135m"

SPECS = {
    "CS01": {
        "prompt": (
            "### Instruction\n"
            "State the verified scientific fact regarding: The James Webb Space Telescope has a 6.5-meter primary mirro...\n\n"
            "### Evidence\n"
            "Source: https://science.nasa.gov/mission/webb/observatory/\n"
            "Evidence: Webb's primary mirror is 6.5 meters across and consists of 18 hexagonal segments made of beryllium coated with gold.\n\n"
            "### Answer\n"
        ),
        "target": "The James Webb Space Telescope has a 6.5-meter primary mirror made of 18 hexagonal gold-coated beryllium segments.",
        "completion_prompt": "The James Webb Space Telescope has a 6.5-meter primary mirror made of",
        "probe_token": " 18",
        "paraphrases": [
            {
                "id": "Q1",
                "prompt": "Question: What is the James Webb Space Telescope's primary mirror made of?\nAnswer:",
                "required_keywords": ["beryllium", "gold"],
            },
            {
                "id": "Q2",
                "prompt": "Question: How many hexagonal segments does the James Webb Space Telescope primary mirror have, and how wide is it?\nAnswer:",
                "required_keywords": ["18", "6.5"],
            },
            {
                "id": "Q3",
                "prompt": "### Instruction\nDescribe the material and size of the James Webb Space Telescope primary mirror.\n\n### Answer\n",
                "required_keywords": ["beryllium", "6.5"],
            },
        ],
    },
    "CS02": {
        "prompt": (
            "### Instruction\n"
            "Explain the operating temperature and material of the Webb telescope sunshield.\n\n"
            "### Answer\n"
        ),
        "target": "The James Webb Space Telescope's sunshield is made of five layers of Kapton coated with aluminum and doped silicon, keeping the observatory below 40 Kelvin (-233 degrees Celsius).",
        "completion_prompt": "The James Webb Space Telescope's sunshield is made of",
        "probe_token": " Kap",
        "paraphrases": [
            {
                "id": "Q1",
                "prompt": "### Instruction\nExplain the operating temperature and material of the Webb telescope sunshield.\n\n### Answer\n",
                "required_keywords": ["kapton", "40"],
            },
            {
                "id": "Q2",
                "prompt": "Question: How cold does the James Webb Space Telescope's sunshield keep the observatory, and what material is it made of?\nAnswer:",
                "required_keywords": ["kapton", "40"],
            },
        ],
    },
}


def evaluate(case_id: str, adapter_path: str | None) -> dict:
    import peft
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if case_id not in SPECS:
        raise ValueError(f"Unknown case_id '{case_id}'. Expected one of {list(SPECS)}.")
    spec = SPECS[case_id]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch is required for physical evaluation.")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, local_files_only=True, dtype=torch.float16).to("cuda")

    adapter_sha = None
    if adapter_path:
        weights = Path(adapter_path) / "adapter_model.safetensors"
        if weights.is_file():
            adapter_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
        model = PeftModel.from_pretrained(model, adapter_path).to("cuda")

    model.eval()

    full = tok(spec["prompt"] + spec["target"], return_tensors="pt").to("cuda")
    p_len = tok(spec["prompt"], return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :p_len] = -100
    with torch.inference_mode():
        answer_loss = float(model(**full, labels=labels).loss.item())

    c_in = tok(spec["completion_prompt"], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.generate(**c_in, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
        logits = model(**c_in).logits[0, -1]
        probs = torch.softmax(logits, dim=-1)
        tok_id = tok.encode(spec["probe_token"], add_special_tokens=False)[0]
        probe_prob = float(probs[tok_id].item())
    direct_completion = tok.decode(out[0][c_in["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    paraphrase_results = []
    for item in spec["paraphrases"]:
        inp = tok(item["prompt"], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            p_out = model.generate(**inp, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
        ans = tok.decode(p_out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ans_low = ans.casefold()
        matched = [kw for kw in item["required_keywords"] if kw.casefold() in ans_low]
        paraphrase_results.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "response": ans,
            "required_keywords": item["required_keywords"],
            "matched_keywords": matched,
            "passed": len(matched) == len(item["required_keywords"]),
        })

    return {
        "case_study": case_id,
        "command": " ".join(sys.argv),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "base_model": BASE_MODEL,
        "adapter_path": adapter_path,
        "adapter_sha256": adapter_sha,
        "token_mask_rule": "prompt_tokens=-100",
        "answer_only_loss": round(answer_loss, 4),
        "answer_only_ppl": round(math.exp(answer_loss), 4),
        "probe_token": spec["probe_token"],
        "probe_token_prob": round(probe_prob, 6),
        "direct_completion": direct_completion,
        "paraphrases": paraphrase_results,
        "factual_criteria_passed": all(r["passed"] for r in paraphrase_results),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only case study factual evaluator")
    ap.add_argument("--case", default="CS01", choices=list(SPECS), help="Case study ID (CS01 or CS02)")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--output", default="", help="Optional JSON output path")
    args = ap.parse_args()

    result = evaluate(args.case, args.adapter)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
