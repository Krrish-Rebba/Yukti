import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL_ID} on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model.to(DEVICE)
model.eval()

# Two distinct categories
PROMPTS = {
    "Regular / Common / Deterministic": [
        "What is 2 + 2?",
        "What is the capital of France?",
        "Write a python function that returns True.",
        "What color is a ripe banana?",
        "Repeat the word 'hello' three times."
    ],
    "Niche / Complex / Theoretical": [
        "Explain topological entanglement entropy in fractional quantum Hall states.",
        "Derive Bogoliubov mode mixing coefficients in the Dynamical Casimir Effect.",
        "How does non-Hermitian parity-time symmetry breaking alter exceptional points in open quantum systems?",
        "Analyze the epistemological tension between Bayesian confirmation theory and Goodman's grue paradox.",
        "Detail the biosynthetic pathway of daptomycin non-ribosomal peptide synthetase modules."
    ]
}

results = []

print("\n--- Running Raw Token-Level Entropy Analysis ---")
for category, tasks in PROMPTS.items():
    for task in tasks:
        messages = [{"role": "user", "content": task}]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_str, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=40,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False  # Deterministic greedy decoding for reproducibility
            )
            
        gen_tokens = outputs.sequences[0][inputs['input_ids'].shape[1]:]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        
        token_entropies = []
        token_strings = []
        
        for idx, score in enumerate(outputs.scores):
            probs = torch.softmax(score[0], dim=-1)
            log_probs = torch.log2(probs + 1e-10)
            entropy = -torch.sum(probs * log_probs).item()
            token_entropies.append(entropy)
            
            t_str = tokenizer.decode([gen_tokens[idx]])
            token_strings.append(t_str)
            
        entropies_arr = np.array(token_entropies)
        
        # Calculate HES (top 20% highest entropy tokens)
        cutoff_index = int(len(entropies_arr) * (1 - 0.2))
        sorted_entropies = np.sort(entropies_arr)
        hes_relative = float(np.sum(sorted_entropies[cutoff_index:]))
        
        mean_entropy = float(np.mean(entropies_arr))
        max_idx = int(np.argmax(entropies_arr))
        max_token = token_strings[max_idx]
        max_entropy = float(entropies_arr[max_idx])
        min_entropy = float(np.min(entropies_arr))
        
        item = {
            "category": category,
            "prompt": task,
            "generated_text": gen_text[:120] + "...",
            "mean_entropy_bits": round(mean_entropy, 4),
            "hes_top20_bits": round(hes_relative, 4),
            "max_entropy_bits": round(max_entropy, 4),
            "peak_token": repr(max_token),
            "min_entropy_bits": round(min_entropy, 4),
            "num_tokens": len(token_entropies),
            "raw_token_entropies": [round(x, 4) for x in token_entropies],
            "tokens": token_strings
        }
        results.append(item)
        print(f"[{category[:7]}] HES: {hes_relative:6.2f} bits | Mean: {mean_entropy:5.2f} bits | Prompt: '{task[:35]}...'")

# Save detailed results
os.makedirs("Findings", exist_ok=True)
json_path = "Findings/raw_entropy_comparison.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"\nRaw token entropy results saved to {json_path}")

# Generate visual plot
os.makedirs("Findings/plots", exist_ok=True)
plot_path = "Findings/plots/niche_vs_regular_entropy_comparison.png"

reg_items = [r for r in results if "Regular" in r["category"]]
niche_items = [r for r in results if "Niche" in r["category"]]

reg_hes = [r["hes_top20_bits"] for r in reg_items]
niche_hes = [r["hes_top20_bits"] for r in niche_items]

reg_mean = [r["mean_entropy_bits"] for r in reg_items]
niche_mean = [r["mean_entropy_bits"] for r in niche_items]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

labels_reg = [f"Reg {i+1}: {r['prompt'][:18]}..." for i, r in enumerate(reg_items)]
labels_niche = [f"Niche {i+1}: {r['prompt'][:18]}..." for i, r in enumerate(niche_items)]

x_reg = np.arange(len(reg_items))
x_niche = np.arange(len(niche_items))

# Subplot 1: HES (Top 20% Entropy Sum)
b1 = ax1.bar(x_reg, reg_hes, width=0.45, label="Regular Prompts", color="#4A90E2", edgecolor="#1F497D")
b2 = ax1.bar(x_niche + 5.5, niche_hes, width=0.45, label="Niche / Complex Prompts", color="#D0021B", edgecolor="#900010")

ax1.set_title("High-Entropy Sum (HES: Top 20% Tokens in Bits)", fontsize=11, fontweight="bold")
ax1.set_ylabel("HES (Bits of Information)", fontsize=10, fontweight="bold")
ax1.set_xticks(list(x_reg) + list(x_niche + 5.5))
ax1.set_xticklabels(labels_reg + labels_niche, rotation=45, ha="right", fontsize=8)
ax1.axhline(y=10.0, color="#7ED321", linestyle="--", linewidth=1.5, label="Governance Threshold (10.0 bits)")
ax1.legend(loc="upper left", fontsize=8)

for b in b1:
    ax1.annotate(f"{b.get_height():.1f}", xy=(b.get_x() + b.get_width()/2, b.get_height()), xytext=(0, 2), textcoords="offset points", ha='center', fontsize=7, fontweight='bold')
for b in b2:
    ax1.annotate(f"{b.get_height():.1f}", xy=(b.get_x() + b.get_width()/2, b.get_height()), xytext=(0, 2), textcoords="offset points", ha='center', fontsize=7, fontweight='bold')

# Subplot 2: Mean Token-Level Entropy
b3 = ax2.bar(x_reg, reg_mean, width=0.45, label="Regular Prompts", color="#50E3C2", edgecolor="#00796B")
b4 = ax2.bar(x_niche + 5.5, niche_mean, width=0.45, label="Niche / Complex Prompts", color="#F5A623", edgecolor="#D08000")

ax2.set_title("Mean Per-Token Entropy (Bits)", fontsize=11, fontweight="bold")
ax2.set_ylabel("Shannon Entropy: -sum(p * log2 p)", fontsize=10, fontweight="bold")
ax2.set_xticks(list(x_reg) + list(x_niche + 5.5))
ax2.set_xticklabels(labels_reg + labels_niche, rotation=45, ha="right", fontsize=8)
ax2.legend(loc="upper left", fontsize=8)

for b in b3:
    ax2.annotate(f"{b.get_height():.2f}", xy=(b.get_x() + b.get_width()/2, b.get_height()), xytext=(0, 2), textcoords="offset points", ha='center', fontsize=7, fontweight='bold')
for b in b4:
    ax2.annotate(f"{b.get_height():.2f}", xy=(b.get_x() + b.get_width()/2, b.get_height()), xytext=(0, 2), textcoords="offset points", ha='center', fontsize=7, fontweight='bold')

plt.tight_layout()
plt.savefig(plot_path)
plt.close()
print(f"Saved visualization plot: {plot_path}")
