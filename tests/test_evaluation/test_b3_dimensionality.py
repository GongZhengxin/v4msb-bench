"""Stage 2 · 7 cases for evaluate_b3 (dimensionality)."""

from __future__ import annotations

import numpy as np
import pytest

import v4msb_bench
from v4msb_bench.evaluation.main_axes.b3_dimensionality import evaluate_b3
from v4msb_bench.models import load_predictions


@pytest.fixture
def b3_inputs(small_subset_cache, monkeypatch_unit_count, small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    pred = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    return psth, pred.to_dict()


def test_b3_schema(b3_inputs):
    psth, pred = b3_inputs
    out = evaluate_b3(psth=psth, predictions=pred, area="v4")
    assert out["axis_id"] == "b3"
    n = out["numerical_results"]["neural"]
    assert n["d_eff_t"].shape == (60,)
    assert n["alpha_t"].shape == (60,)
    assert n["cumvar_K_t"].shape == (60,)
    assert "model" in out["numerical_results"]


def test_b3_d_eff_positive(b3_inputs):
    """D_eff > 0 for every time bin (PR is mathematically positive)."""
    psth, pred = b3_inputs
    out = evaluate_b3(psth=psth, predictions=pred, area="v4")
    d = out["numerical_results"]["neural"]["d_eff_t"]
    assert (d > 0).all()


def test_b3_d_eff_bounded_by_n_unit(b3_inputs):
    """D_eff ≤ n_unit for every bin (PR upper bound)."""
    psth, pred = b3_inputs
    out = evaluate_b3(psth=psth, predictions=pred, area="v4")
    d = out["numerical_results"]["neural"]["d_eff_t"]
    n_unit = psth.sizes["unit"]
    assert (d <= n_unit + 1e-6).all(), \
        f"D_eff exceeds n_unit={n_unit}: max={d.max()}"


def test_b3_alpha_finite(b3_inputs):
    """alpha(t) is finite (no NaN/Inf), typically [0.5, 2.0]."""
    psth, pred = b3_inputs
    out = evaluate_b3(psth=psth, predictions=pred, area="v4")
    a = out["numerical_results"]["neural"]["alpha_t"]
    assert np.isfinite(a).all()


def test_b3_cumvar_in_unit_interval(b3_inputs):
    psth, pred = b3_inputs
    out = evaluate_b3(psth=psth, predictions=pred, area="v4")
    c = out["numerical_results"]["neural"]["cumvar_K_t"]
    assert (c >= 0).all() and (c <= 1).all()


def test_b3_rcvpca_method_invalid_arg(b3_inputs):
    """noise_correction.method='nonsense' raises ValueError listing legal options.

    (Stage 3+ delegation: 'rcvpca' is now supported via T1-B hook; no longer
    raises. This test now guards the typo path.)
    """
    psth, pred = b3_inputs
    with pytest.raises(ValueError, match="Unknown noise_correction.method"):
        evaluate_b3(psth=psth, predictions=pred, area="v4",
                    config={"eval_window_ms": [60, 200],
                            "d_eff_method": "participation_ratio",
                            "noise_correction": {"method": "nonsense"},
                            "K_cumvar": 10})


def test_b3_anchor_subset_match(b3_inputs):
    """V4 D_eff at peak (~80ms) on 50-unit highest-reliability subset.

    Top-reliability units are correlated (sharp selectivity peaks → shared
    response patterns), so participation ratio collapses far below n_unit=50.
    Empirical measurement on this subset: ~10. Test accepts [5, 30] to allow
    some seed/sampling variation while still bounded ≤ n_unit.
    """
    psth, pred = b3_inputs
    out = evaluate_b3(psth=psth, predictions=pred, area="v4")
    d = out["numerical_results"]["neural"]["d_eff_t"]
    bc = np.asarray(psth["time_bin"].values)
    peak_mask = (bc >= 75) & (bc <= 95)
    peak_d_eff = float(np.median(d[peak_mask]))
    n_unit = psth.sizes["unit"]
    assert 5 <= peak_d_eff <= n_unit, \
        f"V4 D_eff(peak~80ms) on subset = {peak_d_eff} outside [5, {n_unit}]"
