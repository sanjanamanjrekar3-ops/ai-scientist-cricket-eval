"""
Prepares the double-blind evaluation dataset:
1. Ingests all 40 raw generations.
2. Strips all model, prompt, and seed metadata.
3. Shuffles order randomly with a fixed seed.
4. Assigns anonymous IDs (ABS_01 to ABS_40).
5. Exports:
   - data/annotations/blinded_abstracts_for_raters.csv (public to raters)
   - data/annotations/unblinding_key.json (kept hidden until annotations are locked)
"""

import os
import json
import random
import pandas as pd

RAW_FILE = "results/raw_generations/all_40_generations.json"
ANNOTATIONS_DIR = "data/annotations"

def create_blinded_corpus():
    if not os.path.exists(RAW_FILE):
        print(f"Missing {RAW_FILE}. Run src/generate_abstracts.py first.")
        return

    with open(RAW_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Set deterministic shuffle seed
    random.seed(2026)
    shuffled_items = data.copy()
    random.shuffle(shuffled_items)

    unblinding_key = {}
    rater_records = []

    for idx, item in enumerate(shuffled_items, start=1):
        anon_id = f"ABS_{idx:02d}"
        unblinding_key[anon_id] = {
            "model": item["model"],
            "condition": item["condition"],
            "seed": item["seed"],
            "original_run_id": item["run_id"]
        }
        rater_records.append({
            "abstract_id": anon_id,
            "abstract_text": item["generated_text"],
            "annotator_1_valid_terms": "",
            "annotator_1_E1_hallucinated": "",
            "annotator_1_E2_drift": "",
            "annotator_1_E3_vagueness": "",
            "annotator_1_E4_contradiction": "",
            "annotator_2_valid_terms": "",
            "annotator_2_E1_hallucinated": "",
            "annotator_2_E2_drift": "",
            "annotator_2_E3_vagueness": "",
            "annotator_2_E4_contradiction": "",
            "notes": ""
        })

    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    # Save rater template CSV
    df = pd.DataFrame(rater_records)
    csv_path = os.path.join(ANNOTATIONS_DIR, "blinded_abstracts_for_raters.csv")
    df.to_csv(csv_path, index=False)

    # Save unblinding key
    key_path = os.path.join(ANNOTATIONS_DIR, "unblinding_key.json")
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(unblinding_key, f, indent=2)

    print(f"Blinded dataset generated:")
    print(f" -> Rater sheet: {csv_path}")
    print(f" -> Secret key: {key_path}")

if __name__ == "__main__":
    create_blinded_corpus()
