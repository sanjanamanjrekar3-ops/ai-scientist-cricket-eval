"""
Harness to generate 40 scientific abstracts using GitHub Models:
- Factor A: Model comparison (gpt-4o vs Meta-Llama-3.1-70B-Instruct)
- Factor B: Scaffolding (baseline vs scaffolded)
Fixed parameters: temperature=0.2, top_p=0.95, seeds=42..51
"""

import os
import sys
import json
import time
from openai import OpenAI
from prompts import (
    BASELINE_SYSTEM_PROMPT,
    BASELINE_USER_PROMPT,
    SCAFFOLDED_SYSTEM_PROMPT,
    SCAFFOLDED_USER_PROMPT
)

OUTPUT_DIR = "results/raw_generations"
SEEDS = list(range(42, 52))  # 10 runs per condition

# GitHub Models standard OpenAI-compatible endpoint
ENDPOINT = "https://models.inference.ai.azure.com"
TOKEN = os.environ.get("GITHUB_TOKEN")

if not TOKEN:
    print("FATAL ERROR: GITHUB_TOKEN environment variable is not set or empty!")
    print("Run: export GITHUB_TOKEN=\"ghp_your_actual_token\" before running this script.")
    sys.exit(1)

client = OpenAI(
    base_url=ENDPOINT,
    api_key=TOKEN,
)

def call_model(model_name: str, system_prompt: str, user_prompt: str, seed: int) -> str:
    """Call model endpoint with fixed decoding parameters."""
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        top_p=0.95,
        seed=seed
    )
    return response.choices[0].message.content

def run_experiment():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    conditions = [
        ("gpt-4o", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("gpt-4o", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
        ("Meta-Llama-3.1-70B-Instruct", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("Meta-Llama-3.1-70B-Instruct", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
    ]

    records = []
    run_idx = 1

    for model_name, cond_name, sys_p, usr_p in conditions:
        print(f"\n[+] Executing Condition: {model_name} | {cond_name}")
        for seed in SEEDS:
            run_id = f"RUN_{run_idx:02d}_{model_name}_{cond_name}_seed{seed}"
            print(f"  -> Generating {run_id}...")
            
            try:
                abstract = call_model(model_name, sys_p, usr_p, seed)
                print(f"     Success! ({len(abstract)} characters)")
            except Exception as e:
                print(f"     Error running {run_id}: {type(e).__name__} - {e}")
                abstract = f"ERROR: {e}"

            record = {
                "run_id": run_id,
                "model": model_name,
                "condition": cond_name,
                "seed": seed,
                "temperature": 0.2,
                "top_p": 0.95,
                "system_prompt": sys_p,
                "user_prompt": usr_p,
                "generated_text": abstract
            }
            records.append(record)
            run_idx += 1
            time.sleep(1)

    output_path = os.path.join(OUTPUT_DIR, "all_40_generations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"\nExecution finished! Saved {len(records)} runs to {output_path}")

if __name__ == "__main__":
    run_experiment()
