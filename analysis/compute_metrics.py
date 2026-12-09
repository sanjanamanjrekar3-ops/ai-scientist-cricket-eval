"""
Statistical Evaluation Engine for AI Scientist Domain Expertise Assessment.
Calculates:
1. Inter-Annotator Agreement (Cohen's Kappa) across raters.
2. Terminology Precision (TP) and Error Densities per experimental cell.
3. Two-Way ANOVA & non-parametric Mann-Whitney U tests.
4. 95% Bootstrap Confidence Intervals (B = 10,000).
"""

import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score
import statsmodels.api as sm
from statsmodels.formula.api import ols

def calculate_cohen_kappa(annotator1_labels, annotator2_labels):
    """Computes Cohen's Kappa between two rater categorical classifications."""
    kappa = cohen_kappa_score(annotator1_labels, annotator2_labels)
    return kappa

def bootstrap_ci(data, n_resamples=10000, ci=95):
    """Calculates non-parametric percentile bootstrap confidence intervals."""
    if len(data) == 0:
        return (np.nan, np.nan)
    boot_means = [np.mean(np.random.choice(data, size=len(data), replace=True)) for _ in range(n_resamples)]
    lower = np.percentile(boot_means, (100 - ci) / 2)
    upper = np.percentile(boot_means, 100 - (100 - ci) / 2)
    return lower, upper

def run_statistical_analysis(adjudicated_csv_path, unblinding_key_path):
    # Load adjudicated data and unblinding metadata
    df = pd.read_csv(adjudicated_csv_path)
    with open(unblinding_key_path, "r", encoding="utf-8") as f:
        unblinding_key = json.load(f)

    # Attach model and condition metadata
    df["model"] = df["abstract_id"].map(lambda x: unblinding_key[x]["model"])
    df["condition"] = df["abstract_id"].map(lambda x: unblinding_key[x]["condition"])

    # Compute Terminology Precision (TP)
    # TP = Valid / (Valid + E1 + E2 + E3 + E4)
    total_errors = df["E1"] + df["E2"] + df["E3"] + df["E4"]
    df["terminology_precision"] = df["valid_terms"] / (df["valid_terms"] + total_errors)
    df["terminology_precision"] = df["terminology_precision"].fillna(0.0)

    # Summary statistics per cell
    print("=== SUMMARY METRICS PER EXPERIMENTAL CELL ===")
    summary = df.groupby(["model", "condition"])["terminology_precision"].agg(["mean", "std", "count"])
    print(summary)

    # Compute 95% Bootstrap CIs per cell
    print("\n=== 95% BOOTSTRAP CONFIDENCE INTERVALS ===")
    for (model, cond), group in df.groupby(["model", "condition"]):
        low, high = bootstrap_ci(group["terminology_precision"].values)
        print(f"{model} | {cond}: Mean = {group['terminology_precision'].mean():.4f} [95% CI: {low:.4f}, {high:.4f}]")

    # Parametric Testing: Two-Way ANOVA
    print("\n=== TWO-WAY ANOVA: MODEL x PROMPT SCAFFOLDING ===")
    formula = "terminology_precision ~ C(model) + C(condition) + C(model):C(condition)"
    model_ols = ols(formula, data=df).fit()
    anova_table = sm.stats.anova_lm(model_ols, typ=2)
    print(anova_table)

    # Non-Parametric Pairwise Mann-Whitney U Tests
    print("\n=== POST-HOC MANN-WHITNEY U TESTS ===")
    baseline_tp = df[df["condition"] == "baseline"]["terminology_precision"]
    scaffolded_tp = df[df["condition"] == "scaffolded"]["terminology_precision"]
    u_stat, p_val = stats.mannwhitneyu(scaffolded_tp, baseline_tp, alternative="greater")
    print(f"Scaffolded vs. Baseline TP: U-statistic = {u_stat:.2f}, p-value = {p_val:.4e}")

if __name__ == "__main__":
    import sys
    adj_path = sys.argv[1] if len(sys.argv) > 1 else "results/adjudicated_master.csv"
    key_path = sys.argv[2] if len(sys.argv) > 2 else "data/annotations/unblinding_key.json"
    np.random.seed(42)
    run_statistical_analysis(adj_path, key_path)
