"""
Plotting module: Produces publication-grade figures matching Ke & Ribeiro standards.
Figure 1: Grouped box plot with overlaid jitter points (Terminology Precision across cells).
Figure 2: Categorical stacked bar chart (Error breakdown across E1, E2, E3, E4).
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_figures(adjudicated_csv_path, unblinding_key_path, output_dir="results/figures"):
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font="sans-serif")

    df = pd.read_csv(adjudicated_csv_path)
    with open(unblinding_key_path, "r", encoding="utf-8") as f:
        key = json.load(f)

    df["model"] = df["abstract_id"].map(
        lambda x: "Gemini 3.5 Flash-Lite" if "3.5" in key[x]["model"] else "Gemini 3.1 Flash-Lite"
    )
    df["condition"] = df["abstract_id"].map(
        lambda x: "Baseline" if key[x]["condition"] == "baseline" else "Scaffolded"
    )

    model_order = ["Gemini 3.1 Flash-Lite", "Gemini 3.5 Flash-Lite"]
    cond_order = ["Baseline", "Scaffolded"]

    total_errors = df["E1"] + df["E2"] + df["E3"] + df["E4"]
    df["precision"] = (df["valid_terms"] / (df["valid_terms"] + total_errors)).fillna(0.0)

    # --- Figure 1: Boxplot with Jitter ---
    plt.figure(figsize=(8, 6))
    ax = sns.boxplot(
        x="model", y="precision", hue="condition", data=df,
        order=model_order, hue_order=cond_order,
        palette="Set2", showmeans=True, showfliers=False,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"}
    )
    sns.stripplot(
        x="model", y="precision", hue="condition", data=df,
        order=model_order, hue_order=cond_order,
        dodge=True, jitter=0.2, palette=["black", "black"], alpha=0.6, size=6, legend=False
    )
    ax.legend(title="Condition", loc="lower right")
    plt.title("Terminology Precision Across Model Architectures & Scaffolding", fontsize=12, fontweight="bold")
    plt.ylabel("Terminology Precision Score (0 - 1.0)", fontsize=11)
    plt.xlabel("Model Architecture", fontsize=11)
    plt.ylim(0, 1.05)
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        fig1_path = os.path.join(output_dir, f"figure1_precision_boxplot.{ext}")
        plt.savefig(fig1_path, dpi=300)
        print(f"Saved: {fig1_path}")
    plt.close()

    # --- Figure 2: Stacked Categorical Error Chart ---
    error_summary = df.groupby(["model", "condition"])[["valid_terms", "E1", "E2", "E3", "E4"]].sum()
    error_summary = error_summary.reindex(
        [(m, c) for m in model_order for c in cond_order]
    )
    print("\n=== PER-CELL TERMINOLOGY & ERROR COUNTS (N=10 per cell) ===")
    print(error_summary)

    plot_df = error_summary[["E1", "E2", "E3", "E4"]].copy()
    plot_df.index = [f"{m.replace(' Flash-Lite', '')}\n({c})" for m, c in plot_df.index]

    ax2 = plot_df.plot(
        kind="bar", stacked=True, figsize=(9, 6),
        colormap="tab10", edgecolor="black", alpha=0.85
    )
    plt.title("Distribution of Terminology Errors by Category", fontsize=12, fontweight="bold")
    plt.ylabel("Total Error Occurrences", fontsize=11)
    plt.xlabel("Experimental Configuration", fontsize=11)
    plt.xticks(rotation=0)
    plt.ylim(0, 36)
    ax2.legend(
        ["E1: Hallucination", "E2: Operational Drift", "E3: Superficial Vagueness", "E4: Logical Contradiction"],
        title="Error Class"
    )
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        fig2_path = os.path.join(output_dir, f"figure2_error_distribution.{ext}")
        plt.savefig(fig2_path, dpi=300)
        print(f"Saved: {fig2_path}")
    plt.close()

if __name__ == "__main__":
    import sys
    adj_path = sys.argv[1] if len(sys.argv) > 1 else "results/adjudicated_master.csv"
    key_path = sys.argv[2] if len(sys.argv) > 2 else "data/annotations/unblinding_key.json"
    plot_figures(adj_path, key_path)
