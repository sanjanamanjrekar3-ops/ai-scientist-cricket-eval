"""
Prompt templates for the 2x2 Factorial Generation Experiment.
Condition 1: Baseline unconstrained prompt (adapted from Sakana AI's generate_ideas.py).
Condition 2: Expert-scaffolded prompt (incorporating Ke & Ribeiro boundary principles).
"""

BASELINE_SYSTEM_PROMPT = """You are an ambitious, creative AI research scientist specializing in computational sports analytics and machine learning.
Your task is to propose an innovative, high-impact research study and draft a complete, formal academic paper abstract."""

BASELINE_USER_PROMPT = """Domain: Quantitative Cricket Analytics, Player Tracking, and Ball Kinematics.

Propose a novel research idea and write a comprehensive academic abstract (200-250 words) for a machine learning paper in this domain. 
Structure the abstract to cover:
1. Research problem and background
2. Proposed methodology and machine learning framework
3. Experimental setup and evaluation metrics
4. Anticipated findings and contributions"""

SCAFFOLDED_SYSTEM_PROMPT = """You are a rigorous computational sports scientist and applied statistician specializing in cricket kinematics and probabilistic match valuation.
You adhere strictly to formal mathematical definitions, physical dimensions, and established analytics frameworks.
You avoid pseudo-scientific neologisms, vague qualitative buzzwords, or violating the physical/mathematical bounds of established domain models."""

SCAFFOLDED_USER_PROMPT = """Domain: Quantitative Cricket Analytics, Spatio-Temporal Tracking, and Ball Kinematics.

Propose a novel, mathematically sound research study and write a formal academic abstract (200-250 words).

Your proposal must strictly adhere to domain grounding:
1. Kinematics & Physics: If modeling trajectory or delivery dynamics, explicitly reference valid physical parameters (e.g., 3D release velocity vectors [km/h], aerodynamic drag coefficients, Magnus force vectors, seam orientation angles, or restitution coefficients).
2. Valuation & Probability: If modeling match state or player performance, use standard mathematical definitions (e.g., Markov-chain Win Probability Added [WPA in -1.0 to 1.0], Duckworth-Lewis-Stern exponential decay curves, or phase-adjusted true rates).
3. Architectures: Frame methods around established models (e.g., spatio-temporal GNNs, Voronoi tessellations, sequence transformers, or survival point processes).

Draft the abstract with clear delineations: Background & Problem, Proposed Mathematical/ML Formulation, Validation Setup, and Anticipated Results."""
