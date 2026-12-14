# Evaluating Domain Expertise in AI Scientist Ideation: A Controlled Factorial Study on Quantitative Cricket Kinematics

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

**Authors:** Vedant Sanjeev Manjrekar & Omair Shaikh  
**Institution:** University of Aberdeen, Mumbai Campus  
**Course / Theme:** YC5003 Assessment 2 — Theme 1: Evaluation of Domain Expertise

---

## Overview

Autonomous "AI Scientist" frameworks increasingly rely on large language models (LLMs) to generate research hypotheses, experimental methodologies, and scientific abstracts. However, fluent academic prose can conceal hallucinated jargon, misapplied mathematical metrics, and physical contradictions.

This repository archives the complete, reproducible experimental pipeline, 60-term domain benchmark, double-blind annotation records, statistical analysis suite, and publication figures for our controlled **2 × 2 full-factorial evaluation ($N = 40$ abstracts; $n = 10$ per cell)** in **Quantitative Cricket Analytics and Spatio-Temporal Kinematics**:

- **Factor 1 — Model Architecture:** `gemini-3.1-flash-lite` vs. `gemini-3.5-flash-lite`
- **Factor 2 — Prompt Scaffolding:** Unconstrained **Baseline** (adapted from Sakana AI's `generate_ideas.py`) vs. **Expert-Scaffolded** (incorporating Ke & Ribeiro's domain-boundary principles, `arXiv:2507.03722`)
- **Fixed Decoding Configuration:** `temperature = 0.2`, `top_p = 0.95`, `max_output_tokens = 1000` via the official Google GenAI SDK

---

## Key Findings

### Terminology Precision & Error Decomposition (Tables 2 & 4)

| Model | Condition | Mean TP | SD | 95% Bootstrap CI | Valid Terms | $E_1$ | $E_2$ | $E_3$ | $E_4$ | Total Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini 3.1 Flash-Lite | Baseline | 0.6605 | 0.0613 | [0.6242, 0.6962] | 53 | 9 | 0 | 17 | 1 | 27 |
| Gemini 3.1 Flash-Lite | Scaffolded | 0.7919 | 0.0474 | [0.7637, 0.8185] | 115 | 6 | **13** | 12 | 0 | 31 |
| Gemini 3.5 Flash-Lite | Baseline | 0.8296 | 0.0848 | [0.7803, 0.8809] | 63 | 4 | 5 | 4 | 1 | 14 |
| Gemini 3.5 Flash-Lite | Scaffolded | **0.9325** | 0.0540 | [0.9014, 0.9648] | **132** | 4 | 3 | **1** | 2 | **10** |
| **Corpus Total ($N=40$)** | **All Cells** | **0.804** | **0.116** | — | **363** | **23** | **21** | **34** | **4** | **82** |

### Core Statistical Results (Table 3 & Section 4.1)
- **Type II Two-Way ANOVA:** Highly significant main effects for **Model Architecture** ($F(1,36) = 59.55,\; p = 3.86 \times 10^{-9},\; \eta_p^2 = 0.623$) and **Prompt Scaffolding** ($F(1,36) = 34.09,\; p = 1.14 \times 10^{-6},\; \eta_p^2 = 0.486$), with no significant interaction ($F(1,36) = 0.51,\; p = 0.4811,\; \eta_p^2 = 0.014$).
- **Non-Parametric Corroboration (One-Sided Mann–Whitney $U$):** Scaffolded vs. Baseline ($U = 317.0,\; p = 7.97 \times 10^{-4},\; r = 0.585$) and Gemini 3.5 vs. 3.1 ($U = 363.5,\; p = 5.00 \times 10^{-6},\; r = 0.818$).
- **Pre-Adjudication Inter-Annotator Reliability (`results/kappa_report.txt`):** Substantial agreement on valid domain term counts ($\kappa_w = 0.6120$); fair-to-moderate agreement on $E_1$ ($\kappa_{\text{bin}} = 0.4301$, exact $23/40$), $E_2$ ($\kappa_{\text{bin}} = 0.3689$, exact $23/40$), and $E_3$ ($\kappa_w = 0.4667$, $\kappa_{\text{bin}} = 0.4180$, exact $20/40$); and $90.0\%$ exact agreement ($36/40$) on rare $E_4$ contradictions ($\kappa = -0.0390$, low-prevalence paradox).
- **The Operational Drift Trade-Off:** Scaffolding more than doubles valid domain terms on both models ($2.17\times$ on Gemini 3.1; $2.10\times$ on Gemini 3.5), yet triggers a sharp surge in operational misapplication ($E_2: 0 \rightarrow 13$) on Gemini 3.1, whereas Gemini 3.5 absorbs structural constraints cleanly ($\text{TP} = 0.933$, total errors $14 \rightarrow 10$).

---

## Repository Structure

```text
ai-scientist-cricket-eval/
├── analysis/
│   ├── compute_metrics.py                       # IRR (kappa), Type II ANOVA, 10k bootstrap CIs, Cohen's d, Mann-Whitney U
│   └── generate_plots.py                        # Generates Figure 1 & Figure 2 (.pdf and .png)
├── data/
│   ├── annotations/
│   │   ├── annotations_combined.csv             # Pre-adjudication dual passes & adjudicated counts
│   │   ├── blinded_abstracts_for_raters.csv    # Anonymized corpus (ABS_01–ABS_40) for blinded scoring
│   │   ├── blinded_abstracts_template.csv       # Blank rater scoring template
│   │   └── unblinding_key.json                  # Anonymous ID -> (Model, Condition, Run) mapping
│   ├── lexicon_60_terms.json                    # 60-term ground-truth lexicon (3 pillars × 20 terms)
│   └── seeds.txt                                # 30 verified canonical seed papers (10 per pillar)
├── docs/
│   └── codebook.md                              # Mutually exclusive E1–E4 error annotation codebook
├── results/
│   ├── figures/
│   │   ├── figure1_precision_boxplot.pdf        # Figure 1: Terminology Precision across cells (vector)
│   │   ├── figure1_precision_boxplot.png        # Figure 1: High-DPI preview
│   │   ├── figure2_error_distribution.pdf       # Figure 2: Stacked E1–E4 error distribution (vector)
│   │   └── figure2_error_distribution.png       # Figure 2: High-DPI preview
│   ├── raw_generations/
│   │   └── all_40_generations.json              # Verbatim logged API outputs (RUN_01–RUN_40)
│   ├── adjudicated_master.csv                   # Final consensus-adjudicated master table
│   ├── kappa_report.txt                         # Pre-adjudication Cohen's kappa IRR audit (Section 4.1)
│   └── statistical_report.txt                   # Full ANOVA, bootstrap CI, Cohen's d & Mann-Whitney U report (Tables 2–4)
├── src/
│   ├── generate_abstracts.py                    # Live Google GenAI API generation harness (Table 1)
│   ├── prepare_blinded_dataset.py               # Deterministic blinding & shuffling script (random.seed(2026))
│   └── prompts.py                               # Baseline & Expert-Scaffolded prompt templates
├── CONTRIBUTIONS.md                             # Detailed 50/50 author contribution statement
├── LICENSE                                      # MIT License
├── README.md
└── requirements.txt                             # Pinned Python dependencies
```

---

## Reproducing the Results

Run all commands below from the root `ai-scientist-cricket-eval/` directory.

### 1. Environment Setup
```bash
git clone [https://github.com/sanjanamanjrekar3-ops/ai-scientist-cricket-eval.git](https://github.com/sanjanamanjrekar3-ops/ai-scientist-cricket-eval.git)
cd ai-scientist-cricket-eval
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (Git Bash):
# source .venv/Scripts/activate
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt

### 2. Reproduce Statistical Reports & Figures (No API Key Required)
All paper numbers (`results/kappa_report.txt`, `results/statistical_report.txt`, Tables 2–4) and publication plots (`results/figures/`, Figures 1–2) can be regenerated directly from the archived datasets:
```bash
# Recompute IRR (kappa), cell summaries, 10,000-resample bootstrap CIs, Type II ANOVA, and Mann-Whitney U
python analysis/compute_metrics.py

# Regenerate Figure 1 and Figure 2 (.pdf and .png) into results/figures/
python analysis/generate_plots.py
```

### 3. Re-Run Live API Generation (Optional)
Re-executing live generation requires a Gemini API key set as an environment variable (never commit `.env` or API keys):
```bash
export GEMINI_API_KEY="your_api_key_here"
python src/generate_abstracts.py
python src/prepare_blinded_dataset.py
```
*Note: Because replicate runs use low-temperature stochastic sampling (`temperature = 0.2`) without server-side deterministic seeding, re-running live generation produces new text samples while preserving distributional trends. The exact 40 abstracts analyzed in the paper are preserved verbatim in `results/raw_generations/all_40_generations.json`.*

---

## Citation & Ethical Disclosure

If you build upon this benchmark or lexicon, please cite the accompanying manuscript:

```bibtex
@misc{manjrekar2026cricket,
  author = {Manjrekar, Vedant Sanjeev and Shaikh, Omair},
  title  = {Evaluating Domain Expertise in {AI} Scientist Ideation: A Controlled Factorial Study on Quantitative Cricket Kinematics},
  year   = {2026},
  note   = {YC5003 Assessment 2, University of Aberdeen, Mumbai Campus}
}
```

All outputs analyzed in this repository are synthetic API-generated scientific abstracts containing no human-subject data or proprietary tracking feeds. See the **Ethical Considerations** section of the manuscript and [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) for full AI-transparency and authorship disclosures.
