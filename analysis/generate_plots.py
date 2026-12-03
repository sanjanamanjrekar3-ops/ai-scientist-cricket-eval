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

    df["model"] = df["abstract_id"].map(lambda x: "Gemini 3.5 Flash-Lite" if "flash-lite" in key[x]["model"] else "Gemini 2.0 Flash")
    df["condition"] = df["abstract_id"].map(lambda x: "Baseline" if key[x]["condition"] == "baseline" else "Scaffolded")

    total_errors = df["E1"] + df["E2"] + df["E3"] + df["E4"]
    df["precision"] = df["valid_terms"] / (df["valid_terms"] + total_errors)
    df["precision"] = df["precision"].fillna(0.0)

    # --- Figure 1: Boxplot with Jitter ---
    plt.figure(figsize=(8, 6))
    ax = sns.boxplot(
        x="model", y="precision", hue="condition", data=df,
        palette="Set2", showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"}
    )
    sns.stripplot(
        x="model", y="precision", hue="condition", data=df,
        dodge=True, jitter=0.2, color="black", alpha=0.6, size=6
    )
    handles, labels = ax.get_legend_handles_labels()
    plt.legend(handles[0:2], labels[0:2], title="Condition", loc="lower right")
    plt.title("Terminology Precision Across Model Architectures & Scaffolding", fontsize=12, fontweight="bold")
    plt.ylabel("Terminology Precision Score (0 - 1.0)", fontsize=11)
    plt.xlabel("Model Architecture", fontsize=11)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    fig1_path = os.path.join(output_dir, "figure1_precision_boxplot.pdf")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"Saved: {fig1_path}")

    # --- Figure 2: Stacked Categorical Error Chart ---
    error_summary = df.groupby(["model", "condition"])[["E1", "E2", "E3", "E4"]].sum()
    error_summary.plot(
        kind="bar", stacked=True, figsize=(9, 6),
        colormap="tab10", edgecolor="black", alpha=0.85
    )
    plt.title("Distribution of Terminology Errors by Category", fontsize=12, fontweight="bold")
    plt.ylabel("Total Error Occurrences", fontsize=11)
    plt.xlabel("Experimental Configuration", fontsize=11)
    plt.xticks(rotation=0)
    plt.legend(["E1: Hallucination", "E2: Drift", "E3: Vagueness", "E4: Contradiction"], title="Error Class")
    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "figure2_error_distribution.pdf")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"Saved: {fig2_path}")

if __name__ == "__main__":
    print("Plotting script ready for execution post-annotation.")
