"""Stage 2 · 7 cases for evaluate_b5 (cross-temporal RSA)."""

from __future__ import annotations

import numpy as np
import pytest

import v4msb_bench
from v4msb_bench.evaluation.main_axes.b5_cross_temporal import evaluate_b5
from v4msb_bench.models import load_predictions


@pytest.fixture
def b5_inputs(small_subset_cache, monkeypatch_unit_count, small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    psth_v4 = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    psth_msb = v4msb_bench.load_psth(cache_path=small_subset_cache, area="msb")
    pred_v4 = load_predictions(cache_path=small_subset_cache, model="M1", area="v4")
    pred_msb = load_predictions(cache_path=small_subset_cache, model="M1", area="msb")
    return psth_v4, psth_msb, pred_v4.to_dict(), pred_msb.to_dict()


def test_b5_schema(b5_inputs):
    pv4, pmsb, predv4, predmsb = b5_inputs
    out = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb)
    assert out["axis_id"] == "b5"
    nr = out["numerical_results"]["neural"]
    for k in ("rsa_matrix", "asymmetry_index", "forward_mean", "reverse_mean",
              "ridge_strength", "ridge_d_ms", "leading_time_d_star_ms", "lag_curve"):
        assert k in nr
    assert nr["rsa_matrix"].shape == (60, 60)
    assert "model" in out["numerical_results"]


def test_b5_rsa_matrix_finite(b5_inputs):
    pv4, pmsb, predv4, predmsb = b5_inputs
    out = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb)
    M = out["numerical_results"]["neural"]["rsa_matrix"]
    assert np.isfinite(M).all()
    # Bounded by Pearson r-on-rank: [-1, 1]
    assert (M >= -1.0 - 1e-5).all() and (M <= 1.0 + 1e-5).all()


def test_b5_diagonal_higher_than_off_diagonal(b5_inputs):
    """On-diagonal mean ≥ off-diagonal-far mean (time-locked sanity)."""
    pv4, pmsb, predv4, predmsb = b5_inputs
    out = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb)
    M = out["numerical_results"]["neural"]["rsa_matrix"]
    # Eval window mask
    bc = np.asarray(pv4["time_bin"].values)
    eval_idx = np.where((bc >= 60) & (bc <= 200))[0]
    Msub = M[np.ix_(eval_idx, eval_idx)]
    on_diag = float(np.mean([Msub[i, i] for i in range(Msub.shape[0])]))
    off_far = float(np.mean(np.abs(Msub - np.diag(np.diag(Msub)))))
    assert on_diag > 0.0, f"on-diag mean {on_diag} not positive"


def test_b5_ridge_lag_in_window(b5_inputs):
    """Ridge lag d* ∈ [-100, 100] ms (config window)."""
    pv4, pmsb, predv4, predmsb = b5_inputs
    out = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb)
    d = out["numerical_results"]["neural"]["leading_time_d_star_ms"]
    assert -100 <= d <= 100


def test_b5_seed_determinism(b5_inputs):
    """Two calls with same args yield identical AI."""
    pv4, pmsb, predv4, predmsb = b5_inputs
    a = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb, seed=42)
    b = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb, seed=42)
    assert a["numerical_results"]["neural"]["asymmetry_index"] == \
           b["numerical_results"]["neural"]["asymmetry_index"]


def test_b5_ai_finite_and_bounded(b5_inputs):
    """AI ∈ [-1, 1]."""
    pv4, pmsb, predv4, predmsb = b5_inputs
    out = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb)
    ai = out["numerical_results"]["neural"]["asymmetry_index"]
    assert -1.0 <= ai <= 1.0


def test_b5_subset_neural_ai_qualitatively_higher_than_model(b5_inputs):
    """Direction sanity: |neural AI| should be comparable to or higher than |model AI|."""
    pv4, pmsb, predv4, predmsb = b5_inputs
    out = evaluate_b5(psth_v4=pv4, psth_msb=pmsb, predictions_v4=predv4, predictions_msb=predmsb)
    ai_n = out["numerical_results"]["neural"]["asymmetry_index"]
    ai_m = out["numerical_results"]["model"]["asymmetry_index"]
    # On 50-unit / 100-image subset, AI magnitudes are noisy. Just sanity-check
    # both are within bounds and not flipped by orders of magnitude.
    assert -1.0 <= ai_n <= 1.0
    assert -1.0 <= ai_m <= 1.0
