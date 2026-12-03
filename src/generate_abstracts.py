"""
Live generation harness using Google AI Studio (Official Free API).
2x2 Factorial Matrix:
- Factor A: Model Architecture (gemini-1.5-flash vs. gemini-1.5-pro)
- Factor B: Scaffolding (Baseline vs. Expert-Scaffolded)
Fixed parameters: temperature=0.2, top_p=0.95, seeds=42..51 (N = 40)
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
SEEDS = list(range(42, 52))  # 10 runs per cell = 40 total

# Official Google AI Studio OpenAI-compatible endpoint
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/"
API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    print("ERROR: GEMINI_API_KEY environment variable is missing.")
    print("Run: export GEMINI_API_KEY=\"AIza...\" before executing.")
    sys.exit(1)

client = OpenAI(
    base_url=ENDPOINT,
    api_key=API_KEY
)

def call_live_model(model_name: str, system_prompt: str, user_prompt: str, seed: int) -> str:
    """Dispatches a real HTTP completion call to the live API endpoint."""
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
        ("gemini-1.5-flash", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("gemini-1.5-flash", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
        ("gemini-1.5-pro", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("gemini-1.5-pro", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
    ]

    records = []
    run_idx = 1

    for model_name, cond_name, sys_p, usr_p in conditions:
        print(f"\n[+] Executing Condition: {model_name} | {cond_name}")
        for seed in SEEDS:
            run_id = f"RUN_{run_idx:02d}_{model_name}_{cond_name}_seed{seed}"
            print(f"  -> Calling live endpoint for {run_id}...")
            
            try:
                abstract = call_live_model(model_name, sys_p, usr_p, seed)
                print(f"     [SUCCESS] Received {len(abstract)} characters from API.")
            except Exception as e:
                print(f"     [FAILED] {type(e).__name__}: {e}")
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
            time.sleep(2)  # Respect free tier rate limits

    output_path = os.path.join(OUTPUT_DIR, "all_40_generations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"\nExperiment complete. Saved 40 live API generations to {output_path}")

if __name__ == "__main__":
    run_experiment()
