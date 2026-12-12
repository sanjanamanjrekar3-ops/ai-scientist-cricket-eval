# Individual Contributions

**Project:** Evaluating Domain Expertise in AI Scientist Ideation: A Controlled Factorial Study on Quantitative Cricket Kinematics  
**Course:** YC5003 Assessment 2 — Theme 1: Evaluation of Domain Expertise  
**Institution:** University of Aberdeen, Mumbai Campus  

Both authors contributed **equally (50% / 50%)** to the conceptualization, experimental implementation, blinded annotation, statistical analysis, and manuscript writing of this study.

---

## Author Breakdown

### Vedant Sanjeev Manjrekar — 50%
`vedant.manjrekarMSCAI26@abdn.in`

- **CRediT Roles:** Conceptualization (equal), Methodology (lead), Software (equal), Formal Analysis (lead), Investigation (equal), Visualization (lead), Writing – Original Draft (equal), Writing – Review & Editing (equal).
- **Experimental Design & Prompts:** Co-designed the balanced $2 \times 2$ full-factorial evaluation protocol (`gemini-3.1-flash-lite` vs. `gemini-3.5-flash-lite`; Baseline vs. Expert-Scaffolded) and implemented the prompt templates (`src/prompts.py`).
- **Domain Lexicon Construction:** Built the 60-term ground-truth lexicon across Ball Kinematics & Tracking Physics, Probabilistic Match Valuation, and Machine Learning & Spatial Architectures (`data/lexicon_60_terms.json`).
- **Generation, Statistics & Plotting Pipelines:** Implemented the Google GenAI SDK generation harness (`src/generate_abstracts.py`, logging `results/raw_generations/all_40_generations.json`), statistical analysis suite (`analysis/compute_metrics.py`, generating `results/statistical_report.txt` with Type II Two-Way ANOVA, partial $\eta_p^2$, 10,000-resample 95% bootstrap CIs, pairwise Cohen's $d$, and Mann–Whitney $U$), and publication figure pipeline (`analysis/generate_plots.py`, generating `results/figures/`).
- **Blinded Annotation & Adjudication:** Co-annotated all 40 blinded abstracts and participated in consensus adjudication (`data/annotations/annotations_combined.csv`, `results/adjudicated_master.csv`).
- **Manuscript Writing:** Drafted the Abstract, Introduction, Methodology, and Results sections.

---

### Omair Shaikh — 50%
`omair.shaikhMSCAI26@abdn.in`

- **CRediT Roles:** Conceptualization (equal), Data Curation (lead), Methodology (supporting), Software (equal), Validation (lead), Investigation (equal), Writing – Original Draft (equal), Writing – Review & Editing (equal).
- **Literature Corpus & Bibliography:** Curated and verified the 30-paper canonical seed corpus across all three domain pillars (`data/seeds.txt`) and compiled the verified IEEE reference bibliography (`mybib.bib`).
- **Error Taxonomy Formalization:** Formalized the mutually exclusive four-class error codebook ($E_1$ Hallucinated Jargon, $E_2$ Operational Drift, $E_3$ Superficial Vagueness, $E_4$ Logical Contradiction) (`docs/codebook.md`).
- **Blinding & Reliability Audit:** Implemented the deterministic double-blind shuffling and anonymization pipeline (`src/prepare_blinded_dataset.py`, producing `data/annotations/` and `data/annotations/unblinding_key.json` under `random.seed(2026)`) and conducted the pre-adjudication inter-rater reliability audit (`results/kappa_report.txt`, quadratic-weighted and binary Cohen's $\kappa$).
- **Independent Annotation & Qualitative Analysis:** Served as independent co-annotator and consensus adjudicator across all 40 blinded abstracts, and led the qualitative failure-mode analysis of adjudicated $E_1$–$E_4$ errors.
- **Manuscript Writing & Documentation:** Drafted the Background and Related Work, Discussion, and Conclusion sections, and coordinated repository documentation (`README.md`, `CONTRIBUTIONS.md`).

---

## Workstream Matrix

| Workstream & Repository Artifacts | Primary Lead | Shared / Reviewed By |
| :--- | :--- | :--- |
| Factorial Protocol & Prompt Scaffolding (`src/prompts.py`) | Vedant Sanjeev Manjrekar | Omair Shaikh |
| 60-Term Ground-Truth Lexicon (`data/lexicon_60_terms.json`) | Vedant Sanjeev Manjrekar | Omair Shaikh |
| 30-Paper Seed Corpus & IEEE Bibliography (`data/seeds.txt`, `mybib.bib`) | Omair Shaikh | Vedant Sanjeev Manjrekar |
| $E_1$–$E_4$ Error Codebook (`docs/codebook.md`) | Omair Shaikh | Vedant Sanjeev Manjrekar |
| API Generation, Statistical Suite & Figures (`src/generate_abstracts.py`, `analysis/`, `results/figures/`) | Vedant Sanjeev Manjrekar | Omair Shaikh |
| Blinding Pipeline & Pre-Adjudication $\kappa$ Audit (`src/prepare_blinded_dataset.py`, `data/annotations/`, `results/kappa_report.txt`) | Omair Shaikh | Vedant Sanjeev Manjrekar |
| Double-Blind Annotation & Consensus Adjudication (`results/adjudicated_master.csv`) | Equal (Both Authors) | Equal (Both Authors) |
| Manuscript Drafting, Verification & Final Editing (`paper.tex`) | Equal (Both Authors) | Equal (Both Authors) |

---

## AI Usage & Accountability Disclosure

In accordance with course AI-transparency requirements:
1. **`gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`** served strictly as the experimental systems under evaluation.
2. **Generative AI assistants (Gemini and Claude)** assisted with Python script scaffolding, initial blinded pass coding against our human-authored 60-term lexicon and $E_1$–$E_4$ rubric, and LaTeX formatting.
3. **Both student authors** designed the experimental protocol, independently verified all 40 adjudicated records, bibliographic citations, and statistical outputs, and accept full joint responsibility for all scientific claims in the manuscript and repository.
