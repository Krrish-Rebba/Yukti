import os

prompts_text = """
## Executed Input Prompts
During the physical execution of this case study via `main.py`, the following 5 unstructured prompts were ingested by the Teacher model:
1. "Explain the theory of relativity in simple terms."
2. "How do you bake a chocolate cake?"
3. "Write a python script to reverse a string."
4. "What is the capital of France and why is it famous?"
5. "Describe the process of photosynthesis."
"""

for i in range(1, 14):
    if i == 12:
        continue
    file_path = f"C:/Users/Krrish Rebba/OneDrive/ドキュメント/RM/Findings/CaseStudy{i}.md"
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        if "## Executed Input Prompts" not in content:
            # Insert before ## Conclusion or at the end
            if "## Conclusion" in content:
                content = content.replace("## Conclusion", prompts_text + "\n## Conclusion")
            else:
                content += "\n" + prompts_text
                
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)

print("Injected 5 questions into all CS files!")
