# Evaluating AI Scientist Systems in Quantitative Cricket Analytics

**Course:** Evaluation of AI Systems (Assessment 2 - Group Research Project)  
**Theme:** Theme 1: Evaluation of Domain Expertise  
**Target Domain:** Quantitative Cricket Analytics & Spatio-Temporal Kinematics  

---

## 1. Project Overview
This repository contains the evaluation framework assessing whether autonomous **AI Scientist systems** (based on Sakana AI's architecture) use domain-specific technical terminology correctly when generating research ideas and paper abstracts.

Rather than casual fan commentary or match trivia, this evaluation targets formal, quantitative sports science across three pillars:
1. **Ball Kinematics & Tracking Physics** (aerodynamic drag, Magnus lift force, seam angle, restitution, release velocity).
2. **Probabilistic Match Valuation** (Markov-chain Win Probability Added [WPA], Duckworth-Lewis-Stern [DLS] resource decay, Leverage Index).
3. **Machine Learning & Spatial Architectures** (spatio-temporal GNNs, Voronoi field occupancy tessellations, sequence-to-sequence trajectory transformers).

---

## 2. Experimental Architecture (2 × 2 Factorial Matrix)
We evaluate 40 generated scientific abstracts ($N = 10$ per cell) generated under strict parameters ($\text{temp} = 0.2$, $\text{top\_p} = 0.95$, fixed seeds 42–51):
* **Cell 1:** OpenAI `gpt-4o` + Unconstrained Baseline Prompt
* **Cell 2:** OpenAI `gpt-4o` + Expert-Scaffolded Prompt (Ke & Ribeiro A6/D1 design)
* **Cell 3:** Meta `Meta-Llama-3.1-70B-Instruct` + Unconstrained Baseline Prompt
* **Cell 4:** Meta `Meta-Llama-3.1-70B-Instruct` + Expert-Scaffolded Prompt

---

## 3. Repository Structure
* `data/`
  * `lexicon_60_terms.json`: 60 canonical ground-truth domain terms with mathematical units, bounds, and citations.
  * `seeds.txt`: 30 peer-reviewed reference papers establishing ground truth.
* `docs/`
  * `codebook.md`: 4-category operational error taxonomy (E1: Hallucination, E2: Drift, E3: Vagueness, E4: Contradiction).
* `requirements.txt`: Pinned scientific and statistical dependencies.

---

## 4. Individual Contributions
* **Vedant Sanjeev Manjrekar:** Research framing, repository architecture, construction of the 60-term ground-truth lexicon and boundary matrix, implementation of the Sakana AI generation harness.
* **Project Partner:** Seed paper collection, formalization of the 4-category annotation codebook, pilot calibration, and co-annotation of generated abstracts.

---

## 5. Setup & Environment
Install pinned dependencies:
```bash
pip install -r requirements.txt
