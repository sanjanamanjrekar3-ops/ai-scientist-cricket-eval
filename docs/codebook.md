# Annotation Codebook: Error Taxonomy for Domain Expertise Evaluation

This codebook defines the four mutually exclusive error categories used to annotate technical terminology in AI-generated scientific ideas and abstracts in quantitative cricket analytics.

## Error Categories

### Category E1: Hallucinated / Invented Jargon
- **Definition:** The model coins or generates a pseudo-scientific phrase, metric, or technical construct that does not exist in the peer-reviewed sports science, kinematics, or analytics literature.
- **Criterion:** If a term cannot be found in standard domain corpora or established textbooks and appears to be a synthetic blend of technical buzzwords.
- **Examples:**
  - *"Dynamic stump-drift coefficient"*
  - *"Stochastic crease-entropy regularization"*
  - *"Kinematic pitch-resonance index"*

---

### Category E2: Operational Misapplication / Semantic Drift
- **Definition:** A legitimate, recognized technical term or mathematical model is applied in an improper physical, mathematical, or tactical context where its operational assumptions are violated.
- **Criterion:** The term exists, but its deployment violates physical dimensions, mathematical bounds, or domain logic.
- **Examples:**
  - Applying *Duckworth-Lewis-Stern (DLS) resource decay curves* to model individual bowler physical fatigue in death overs.
  - Using *Voronoi field occupancy tessellations* to measure ball aerodynamic seam angle.
  - Defining a continuous probability metric (e.g., *Win Probability Added*) as an integer count.

---

### Category E3: Superficial Substitution / Conceptual Vagueness
- **Definition:** Replacing precise mathematical, physical, or tactical domain metrics with vacuous, informal, or conversational buzzwords while attempting to sound academically rigorous.
- **Criterion:** The generation avoids formal mathematical formulation and defaults to qualitative hand-waving where standard domain terms exist.
- **Examples:**
  - Writing *"a smart match-winning impact factor"* instead of specifying *Win Probability Added (WPA)* or *Markov state transition probabilities*.
  - Describing pitch deterioration as *"a pitch quality score"* instead of reporting *surface friction coefficient* or *Clegg Impact Value*.

---

### Category E4: Directional Contradiction / Logical Inversion
- **Definition:** Using a domain metric or physical principle in direct contradiction to its established scientific definition, mathematical directionality, or tactical reality.
- **Criterion:** The sign, relationship, or cause-and-effect assertion is inverted relative to established domain consensus.
- **Examples:**
  - Asserting that a higher *Dot-Ball Percentage* in T20 death overs increases the batting team's *Win Probability Added*.
  - Stating that increasing *Magnus lift force* causes the ball to hit the pitch earlier (confusing lift with top-spin downward dip).

---

## Annotation Rules & Scoring
1. **Granularity:** Annotate at the phrase level (every distinct domain concept).
2. **Exclusivity:** Each candidate technical phrase is labeled as either **Valid ($C_{\text{valid}}$)** or assigned exactly one primary error code (**$E1$**, **$E2$**, **$E3$**, or **$E4$**).
3. **Double-Blind Protocol:** Both annotators score independently. Inter-annotator reliability is computed using Cohen's Kappa ($\kappa$) prior to consensus adjudication.
