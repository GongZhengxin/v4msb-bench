"""Evaluation pipeline — 5 main axes, 3 supplementary axes (Stage 3+), 8 controls (Stage 3+).

Stage 2 ships only the 5 main axes:

* :mod:`v4msb_bench.evaluation.main_axes.b1_psth_baseline` — PSTH baseline
  (Metric A trajectory + Metric B image-tuning, noise-corrected).
* :mod:`v4msb_bench.evaluation.main_axes.b2_phase_reordering` — within-trial
  early-vs-late phase Jaccard reordering, with within-phase split-half floor
  normalization (unclipped Wilcoxon canonical post-D2).
* :mod:`v4msb_bench.evaluation.main_axes.b3_dimensionality` — population
  effective dimensionality D_eff(t) (participation ratio), alpha(t)
  (power-law exponent), cumvar at K=10.
* :mod:`v4msb_bench.evaluation.main_axes.b5_cross_temporal` — cross-area
  cross-temporal RSA matrix M[t_V4, t_MSB], asymmetry index AI, ridge lag.
* :mod:`v4msb_bench.evaluation.main_axes.b7_covariance` — within-area
  population covariance C(t) similarity (RV coefficient + top-K subspace
  alignment) over peak/late windows.
"""

from v4msb_bench.evaluation.controls import (
    evaluate_t1a,
    evaluate_t1b,
    evaluate_t1d,
    evaluate_t1e,
    evaluate_t2d,
    evaluate_t3a,
    evaluate_t3b,
    evaluate_t3c,
    evaluate_t3d,
)
from v4msb_bench.evaluation.main_axes.b1_psth_baseline import evaluate_b1
from v4msb_bench.evaluation.main_axes.b2_phase_reordering import evaluate_b2
from v4msb_bench.evaluation.main_axes.b3_dimensionality import evaluate_b3
from v4msb_bench.evaluation.main_axes.b5_cross_temporal import evaluate_b5
from v4msb_bench.evaluation.main_axes.b7_covariance import evaluate_b7
from v4msb_bench.evaluation.supp_axes import evaluate_b4, evaluate_b4b, evaluate_b6

__all__ = [
    "evaluate_b1", "evaluate_b2", "evaluate_b3", "evaluate_b5", "evaluate_b7",
    "evaluate_b4", "evaluate_b4b", "evaluate_b6",
    "evaluate_t1a", "evaluate_t1b", "evaluate_t1d", "evaluate_t1e", "evaluate_t2d",
    "evaluate_t3a", "evaluate_t3b", "evaluate_t3c", "evaluate_t3d",
]
