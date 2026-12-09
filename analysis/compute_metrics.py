"""
Statistical Evaluation Engine for AI Scientist Domain Expertise Assessment.
Calculates:
1. Inter-Annotator Agreement (Cohen's Kappa) across raters.
2. Terminology Precision (TP) and Error Densities per experimental cell.
3. Two-Way ANOVA (with partial eta-squared effect sizes) & non-parametric
   Mann-Whitney U tests (with rank-biserial correlation r).
4. Pairwise Cohen's d effect sizes and 95% Bootstrap Confidence Intervals (B = 10,000).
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
    return cohen_kappa_score(annotator1_labels, annotator2_labels)

def bootstrap_ci(data, n_resamples=10000, ci=95):
    """Calculates non-parametric percentile bootstrap confidence intervals."""
    if len(data) == 0:
        return (np.nan, np.nan)
    boot_means = [np.mean(np.random.choice(data, size=len(data), replace=True)) for _ in range(n_resamples)]
    lower = np.percentile(boot_means, (100 - ci) / 2)
    upper = np.percentile(boot_means, 100 - (100 - ci) / 2)
    return lower, upper

def cohens_d(group1, group2):
    """Calculates pooled-SD Cohen's d between two independent samples."""
    n1, n2 = len(group1), len(group2)
    s1, s2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return (np.mean(group1) - np.mean(group2)) / s_pooled

def rank_biserial_r(u_stat, n1, n2):
    """Calculates rank-biserial correlation r from Mann-Whitney U statistic."""
    return (2.0 * u_stat) / (n1 * n2) - 1.0

def run_statistical_analysis(adjudicated_csv_path, unblinding_key_path):
    np.random.seed(42)

    df = pd.read_csv(adjudicated_csv_path)
    with open(unblinding_key_path, "r", encoding="utf-8") as f:
        unblinding_key = json.load(f)

    df["model"] = df["abstract_id"].map(lambda x: unblinding_key[x]["model"])
    df["condition"] = df["abstract_id"].map(lambda x: unblinding_key[x]["condition"])

    total_errors = df["E1"] + df["E2"] + df["E3"] + df["E4"]
    df["terminology_precision"] = (df["valid_terms"] / (df["valid_terms"] + total_errors)).fillna(0.0)

    print("=== SUMMARY METRICS PER EXPERIMENTAL CELL ===")
    summary = df.groupby(["model", "condition"])["terminology_precision"].agg(["mean", "std", "count"])
    print(summary)

    print("\n=== 95% BOOTSTRAP CONFIDENCE INTERVALS ===")
    for (model, cond), group in df.groupby(["model", "condition"]):
        low, high = bootstrap_ci(group["terminology_precision"].values)
        print(f"{model} | {cond}: Mean = {group['terminology_precision'].mean():.4f} [95% CI: {low:.4f}, {high:.4f}]")

    print("\n=== TWO-WAY ANOVA: MODEL x PROMPT SCAFFOLDING (WITH PARTIAL ETA-SQUARED) ===")
    formula = "terminology_precision ~ C(model) + C(condition) + C(model):C(condition)"
    model_ols = ols(formula, data=df).fit()
    anova_table = sm.stats.anova_lm(model_ols, typ=2)
    ss_res = anova_table.loc["Residual", "sum_sq"]
    anova_table["partial_eta_sq"] = anova_table["sum_sq"] / (anova_table["sum_sq"] + ss_res)
    anova_table.loc["Residual", "partial_eta_sq"] = np.nan
    print(anova_table)

    print("\n=== PAIRWISE EFFECT SIZES (COHEN'S d) ===")
    g31_b = df[(df["model"] == "gemini-3.1-flash-lite") & (df["condition"] == "baseline")]["terminology_precision"].values
    g31_s = df[(df["model"] == "gemini-3.1-flash-lite") & (df["condition"] == "scaffolded")]["terminology_precision"].values
    g35_b = df[(df["model"] == "gemini-3.5-flash-lite") & (df["condition"] == "baseline")]["terminology_precision"].values
    g35_s = df[(df["model"] == "gemini-3.5-flash-lite") & (df["condition"] == "scaffolded")]["terminology_precision"].values

    print(f"Scaffolding vs. Baseline (gemini-3.1-flash-lite): d = {cohens_d(g31_s, g31_b):.4f}")
    print(f"Scaffolding vs. Baseline (gemini-3.5-flash-lite): d = {cohens_d(g35_s, g35_b):.4f}")
    print(f"3.5 vs. 3.1 (Baseline condition):                 d = {cohens_d(g35_b, g31_b):.4f}")
    print(f"3.5 vs. 3.1 (Scaffolded condition):               d = {cohens_d(g35_s, g31_s):.4f}")

    print("\n=== POST-HOC MANN-WHITNEY U TESTS (WITH RANK-BISERIAL r) ===")
    baseline_tp = df[df["condition"] == "baseline"]["terminology_precision"]
    scaffolded_tp = df[df["condition"] == "scaffolded"]["terminology_precision"]
    u_cond, p_cond = stats.mannwhitneyu(scaffolded_tp, baseline_tp, alternative="greater")
    r_cond = rank_biserial_r(u_cond, len(scaffolded_tp), len(baseline_tp))
    print(f"Scaffolded vs. Baseline TP: U = {u_cond:.2f}, p = {p_cond:.4e}, rank-biserial r = {r_cond:.4f}")

    m31_tp = df[df["model"] == "gemini-3.1-flash-lite"]["terminology_precision"]
    m35_tp = df[df["model"] == "gemini-3.5-flash-lite"]["terminology_precision"]
    u_mod, p_mod = stats.mannwhitneyu(m35_tp, m31_tp, alternative="greater")
    r_mod = rank_biserial_r(u_mod, len(m35_tp), len(m31_tp))
    print(f"Gemini 3.5 vs. 3.1 TP:      U = {u_mod:.2f}, p = {p_mod:.4e}, rank-biserial r = {r_mod:.4f}")

if __name__ == "__main__":
    import sys
    adj_path = sys.argv[1] if len(sys.argv) > 1 else "results/adjudicated_master.csv"
    key_path = sys.argv[2] if len(sys.argv) > 2 else "data/annotations/unblinding_key.json"
    run_statistical_analysis(adj_path, key_path)
