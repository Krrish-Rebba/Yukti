import os
import json
import csv
import glob
import re

output_csv = "C:/Users/Krrish Rebba/OneDrive/ドキュメント/RM/Findings/CaseStudy_Extraction.csv"
data = []

for i in range(1, 15):
    if i == 12: 
        continue
    
    cs_name = f"CS{i}"
    steps = "N/A"
    
    start_loss = "N/A"
    final_loss = "N/A"
    start_acc = "N/A"
    final_acc = "N/A"
    start_grad = "N/A"
    final_grad = "N/A"
    final_entropy = "N/A"
    total_flos = "N/A"
    
    checkpoints = glob.glob(f"C:/Users/Krrish Rebba/OneDrive/ドキュメント/RM/outputs_iter_CS{i}/checkpoint-*/trainer_state.json")
    if checkpoints:
        latest_checkpoint = sorted(checkpoints, key=lambda x: int(re.search(r'checkpoint-(\d+)', x).group(1)))[-1]
        try:
            with open(latest_checkpoint, 'r', encoding='utf-8') as f:
                state = json.load(f)
                log_history = state.get("log_history", [])
                
                if log_history:
                    first_entry = next((e for e in log_history if "loss" in e), None)
                    if first_entry:
                        start_loss = round(first_entry.get("loss", 0), 4)
                        start_acc = round(first_entry.get("mean_token_accuracy", 0), 4)
                        start_grad = round(first_entry.get("grad_norm", 0), 4)
                    
                    last_entry = next((e for e in reversed(log_history) if "loss" in e), None)
                    if last_entry:
                        final_loss = round(last_entry.get("loss", 0), 4)
                        final_acc = round(last_entry.get("mean_token_accuracy", 0), 4)
                        final_grad = round(last_entry.get("grad_norm", 0), 4)
                        final_entropy = round(last_entry.get("entropy", 0), 4)
                        
                    steps = len([e for e in log_history if "loss" in e])
                
                total_flos = state.get("total_flos", "N/A")
        except Exception as e:
            pass

    orig_alg, orig_emp, true_alg, true_emp = "N/A", "N/A", "N/A", "N/A"
    md_path = f"C:/Users/Krrish Rebba/OneDrive/ドキュメント/RM/Findings/CaseStudy{i}.md"
    try:
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
            if i == 10:
                orig_alg = orig_emp = true_alg = true_emp = "Enormous/Collapse"
            else:
                alg_matches = re.findall(r'Algebra Perplexity:?[^\d]*([\d\.]+)', content, re.IGNORECASE)
                if len(alg_matches) == 1:
                    true_alg = alg_matches[0]
                elif len(alg_matches) >= 2:
                    orig_alg = alg_matches[0]
                    true_alg = alg_matches[-1]

                emp_matches = re.findall(r'Empathy Perplexity:?[^\d]*([\d\.]+)', content, re.IGNORECASE)
                if len(emp_matches) == 1:
                    true_emp = emp_matches[0]
                elif len(emp_matches) >= 2:
                    orig_emp = emp_matches[0]
                    true_emp = emp_matches[-1]
    except:
        pass

    data.append({
        "Case Study": cs_name,
        "Steps": steps,
        "Start Loss": start_loss,
        "Final Loss": final_loss,
        "Start Token Acc": start_acc,
        "Final Token Acc": final_acc,
        "Start Grad Norm": start_grad,
        "Final Grad Norm": final_grad,
        "Final Entropy": final_entropy,
        "Total FLOPS": total_flos,
        "Orig Alg PPL": orig_alg,
        "True Alg PPL": true_alg,
        "Orig Emp PPL": orig_emp,
        "True Emp PPL": true_emp
    })

with open(output_csv, 'w', newline='', encoding='utf-8') as f:
    headers = ["Case Study", "Steps", "Start Loss", "Final Loss", "Start Token Acc", "Final Token Acc", "Start Grad Norm", "Final Grad Norm", "Final Entropy", "Total FLOPS", "Orig Alg PPL", "True Alg PPL", "Orig Emp PPL", "True Emp PPL"]
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(data)

print("Finished extraction of ALL metrics!")
