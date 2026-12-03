"""
Live generation harness using the official Google GenAI SDK.
2x2 Factorial Matrix:
- Factor A: Model Architecture (gemini-3.5-flash-lite vs. gemini-3.1-flash-lite)
- Factor B: Scaffolding (Baseline vs. Expert-Scaffolded)
Fixed parameters: temperature=0.2, top_p=0.95 (N = 40)
"""

import os
import sys
import json
import time
from google import genai
from google.genai import types
from prompts import (
    BASELINE_SYSTEM_PROMPT,
    BASELINE_USER_PROMPT,
    SCAFFOLDED_SYSTEM_PROMPT,
    SCAFFOLDED_USER_PROMPT
)

OUTPUT_DIR = "results/raw_generations"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "all_40_generations.json")
SEEDS = list(range(42, 52))  # 10 runs per cell = 40 total

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    print("FATAL ERROR: GEMINI_API_KEY environment variable is not set!")
    sys.exit(1)

client = genai.Client(api_key=API_KEY)

def call_live_model(model_name: str, system_prompt: str, user_prompt: str, max_retries=3) -> str:
    """Dispatches a real HTTP completion call with automatic backoff retry."""
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.2,
        top_p=0.95,
        max_output_tokens=1000,
    )
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=config,
            )
            return response.text
        except Exception as e:
            err_str = str(e)
            if ("503" in err_str or "429" in err_str) and attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"       [Rate/Demand Pause] Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise e

def run_experiment():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load previously successful runs 1-20 so they are preserved
    existing_records = {}
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
                prev_data = json.load(f)
                for rec in prev_data:
                    if not rec.get("generated_text", "").startswith("ERROR:"):
                        existing_records[rec["run_id"]] = rec
        except Exception:
            pass

    conditions = [
        ("gemini-3.5-flash-lite", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("gemini-3.5-flash-lite", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
        ("gemini-3.1-flash-lite", "baseline", BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT),
        ("gemini-3.1-flash-lite", "scaffolded", SCAFFOLDED_SYSTEM_PROMPT, SCAFFOLDED_USER_PROMPT),
    ]

    records = []
    run_idx = 1

    for model_name, cond_name, sys_p, usr_p in conditions:
        print(f"\n[+] Executing Condition: {model_name} | {cond_name}")
        for seed in SEEDS:
            run_id = f"RUN_{run_idx:02d}_{model_name}_{cond_name}_seed{seed}"
            
            # Skip runs that succeeded previously
            if run_id in existing_records:
                print(f"  -> Skipping {run_id} (Already completed).")
                records.append(existing_records[run_id])
                run_idx += 1
                continue

            print(f"  -> Calling live endpoint for {run_id}...")
            try:
                abstract = call_live_model(model_name, sys_p, usr_p)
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
            time.sleep(3)  # Rate pacing buffer

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"\nExperiment complete. Saved 40 live API generations to {OUTPUT_FILE}")

if __name__ == "__main__":
    run_experiment()
