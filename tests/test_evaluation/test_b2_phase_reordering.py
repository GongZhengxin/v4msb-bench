"""Stage 2 · 8 cases for evaluate_b2 (phase reordering)."""

from __future__ import annotations

import numpy as np
import pytest

import v4msb_bench
from v4msb_bench.evaluation.main_axes.b2_phase_reordering import evaluate_b2
from v4msb_bench.models import load_predictions


@pytest.fixture
def b2_inputs(small_subset_cache, monkeypatch_unit_count, small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    pred = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    floor = v4msb_bench.load_b2_floor(cache_path=small_subset_cache, area="v4")
    return psth, pred.to_dict(), floor


def test_b2_schema(b2_inputs):
    psth, pred, floor = b2_inputs
    out = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    assert out["axis_id"] == "b2"
    nr = out["numerical_results"]
    for k in ("d_floor_median", "neural_d_drift_obs_median", "model_d_drift_obs_median",
              "neural_d_drift_norm_clip_median", "model_d_drift_norm_clip_median",
              "wilcoxon_clipped_p", "wilcoxon_unclipped_p", "canonical_path", "canonical_p"):
        assert k in nr


def test_b2_d_floor_range(b2_inputs):
    psth, pred, floor = b2_inputs
    out = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    nr = out["numerical_results"]
    assert 0.0 <= nr["d_floor_median"] <= 1.0
    arr = nr["d_floor_per_unit"]
    assert (arr >= 0.0).all() and (arr <= 1.0).all()


def test_b2_clipped_vs_unclipped_consistency(b2_inputs):
    """Clipped median should be in [0, 1]; unclipped can be outside."""
    psth, pred, floor = b2_inputs
    out = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    nr = out["numerical_results"]
    assert 0.0 <= nr["neural_d_drift_norm_clip_median"] <= 1.0
    assert 0.0 <= nr["model_d_drift_norm_clip_median"] <= 1.0


def test_b2_wilcoxon_canonical_unclipped_default(b2_inputs):
    """Default config canonical_path is unclipped (post-D2)."""
    psth, pred, floor = b2_inputs
    out = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    assert out["numerical_results"]["canonical_path"] == "unclipped"


def test_b2_wilcoxon_p_in_unit_interval(b2_inputs):
    """Wilcoxon p ∈ [0, 1] OR NaN when the difference distribution is degenerate.

    On the 50-unit subset the clipped path can produce all-zero diffs (because
    every diff is clipped to [0, 1] and ties on a small sample); scipy returns
    NaN in that case and we accept it as a documented subset artifact.
    """
    psth, pred, floor = b2_inputs
    out = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    nr = out["numerical_results"]
    p_clip = nr["wilcoxon_clipped_p"]
    p_unclip = nr["wilcoxon_unclipped_p"]
    assert np.isnan(p_clip) or (0.0 <= p_clip <= 1.0)
    # Unclipped (canonical) must always be in [0, 1] because differences can't all be 0.
    assert 0.0 <= p_unclip <= 1.0


def test_b2_seed_determinism(b2_inputs):
    """No random ops in B2 evaluate (d_floor pre-computed); two calls bit-identical."""
    psth, pred, floor = b2_inputs
    a = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    b = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    assert a["numerical_results"]["wilcoxon_unclipped_p"] == b["numerical_results"]["wilcoxon_unclipped_p"]
    assert np.array_equal(a["numerical_results"]["d_floor_per_unit"],
                           b["numerical_results"]["d_floor_per_unit"])


def test_b2_anchor_subset_match(b2_inputs):
    """V4 d_floor median on subset within tolerance of full anchor 0.8844."""
    psth, pred, floor = b2_inputs
    out = evaluate_b2(psth=psth, predictions=pred, d_floor=floor, area="v4")
    med = out["numerical_results"]["d_floor_median"]
    # subset top-50 reliable units; d_floor is per-unit, top-reliable units have
    # tighter floors → expect slightly above full anchor; allow ±15%.
    assert 0.75 < med < 1.0, f"V4 d_floor_median {med} far from anchor 0.8844"


def test_b2_d_floor_shape_check(b2_inputs):
    """Wrong-area floor injection raises ValueError."""
    from v4msb_bench.evaluation.main_axes.b2_phase_reordering import evaluate_b2 as eval_b2
    psth, pred, _ = b2_inputs
    # Use intentionally wrong-shape floor.
    import xarray as xr
    bad_floor = xr.DataArray(np.zeros(99, dtype=np.float64), dims=("unit",),
                              coords={"unit": np.arange(99)},
                              attrs={"area": "v4"})
    with pytest.raises(ValueError, match="d_floor shape"):
        eval_b2(psth=psth, predictions=pred, d_floor=bad_floor, area="v4")
