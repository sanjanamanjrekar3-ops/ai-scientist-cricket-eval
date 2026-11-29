"""
Harness to generate 40 scientific abstracts across a 2x2 factorial matrix:
- Factor A: Model (gpt-4o vs claude-3-5-sonnet)
- Factor B: Scaffolding (baseline vs scaffolded)
Fixed parameters: temperature=0.2, top_p=0.95, seeds=42..51
"""

import os
import json
import time
from prompts import (
    BASELINE_SYSTEM_PROMPT,
    BASELINE_USER_PROMPT,
    SCAFFOLDED_SYSTEM_PROMPT,
    SCAFFOLDED_USER_PROMPT
)

OUTPUT_DIR = "results/raw_generations"
SEEDS = list(range(42, 52))  # 10 runs per condition

def call_openai(system_prompt: str, user_prompt: str, seed: int) -> str:
    """Call OpenAI GPT-4o API."""
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-2024-08-06",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        top_p=0.95,
        seed=seed
    )
    return response.choices[0].message.content

def call_anthropic(system_prompt: str, user_prompt: str) -> str:
    """Call Anthropic Claude 3.5 Sonnet API."""
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1000,
        temperature=0.2,
        top_p=0.95,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}]
    )
    return response.content[0].text

def run_experiment():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    conditions = [
        ("gpt4o", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("gpt4o", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
        ("claude35", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("claude35", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
    ]

    records = []
    run_idx = 1

    for model_name, cond_name, sys_p, usr_p in conditions:
        print(f"Executing Condition: {model_name} | {cond_name}")
        for seed in SEEDS:
            run_id = f"RUN_{run_idx:02d}_{model_name}_{cond_name}_seed{seed}"
            print(f"  -> Generating {run_id}...")
            
            try:
                if model_name == "gpt4o":
                    abstract = call_openai(sys_p, usr_p, seed)
                else:
                    abstract = call_anthropic(sys_p, usr_p)
            except Exception as e:
                print(f"     Error running {run_id}: {e}")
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
            time.sleep(1)  # rate limit buffer

    output_path = os.path.join(OUTPUT_DIR, "all_40_generations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"\nExecution finished! Saved {len(records)} runs to {output_path}")

if __name__ == "__main__":
    run_experiment()
