"""Numerical constants shared by more than one module.

``EPS_NORM`` guards unit-vector normalization denominators (quaternions, view
directions); ``EPS_DEPTH`` guards the perspective division. Module-specific
constants live next to their consumer, and every training hyperparameter is a
``TrainerConfig`` field.
"""

EPS_NORM: float = 1e-8
EPS_DEPTH: float = 1e-6

# ── Camera / rendering (Kerbl et al. §4)
NEAR_PLANE: float = 0.2

# ── Spherical harmonics (Kerbl et al. §5.1): 16 coefficients per channel
SH_DEGREE: int = 3
