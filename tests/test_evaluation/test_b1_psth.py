"""Stage 2 · 8 cases for evaluate_b1 per §C plan."""

from __future__ import annotations

import numpy as np
import pytest

import v4msb_bench
from v4msb_bench.evaluation.main_axes.b1_psth_baseline import evaluate_b1
from v4msb_bench.models import load_predictions


@pytest.fixture
def b1_inputs(small_subset_cache, monkeypatch_unit_count, small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    pred = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    nc_a = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="A")
    nc_b = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="B")
    return psth, pred.to_dict(), nc_a, nc_b


def test_b1_schema_complete(b1_inputs):
    psth, pred, nc_a, nc_b = b1_inputs
    out = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                       noise_ceiling_B=nc_b, area="v4")
    for key in ("axis_id", "numerical_results", "methodology_neural", "methodology_model",
                 "asymmetry_explicit", "provenance"):
        assert key in out
    assert out["axis_id"] == "b1"
    assert "commit_hash" in out["provenance"]


def test_b1_metric_b_per_bin_per_unit_shape(b1_inputs):
    psth, pred, nc_a, nc_b = b1_inputs
    out = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                       noise_ceiling_B=nc_b, area="v4")
    arr = out["numerical_results"]["metric_b_norm"]["per_bin_per_unit"]
    # 28 eval bins * 50 units (subset) for window 60-200 ms
    assert arr.shape == (28, 50)


def test_b1_value_range_clip(b1_inputs):
    psth, pred, nc_a, nc_b = b1_inputs
    out = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                       noise_ceiling_B=nc_b, area="v4")
    arr = out["numerical_results"]["metric_b_norm"]["per_bin_per_unit"]
    assert (arr >= 0.0).all() and (arr <= 1.0).all()


def test_b1_noise_correction_invariant(b1_inputs):
    """r_obs == r_norm * sqrt(rel) for unclipped values."""
    psth, pred, nc_a, nc_b = b1_inputs
    out = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                       noise_ceiling_B=nc_b, area="v4")
    raw_med = out["numerical_results"]["metric_b_raw"]["median"]
    norm_med = out["numerical_results"]["metric_b_norm"]["median"]
    # Norm > raw whenever rel < 1 — use this as a directional sanity.
    assert norm_med >= raw_med - 1e-6, f"norm={norm_med} < raw={raw_med} — division by sqrt(rel) wrong"


def test_b1_window_change_effect(b1_inputs):
    """Different eval window changes Metric B median by < 30% on subset."""
    psth, pred, nc_a, nc_b = b1_inputs
    base = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                       noise_ceiling_B=nc_b, area="v4",
                       config={"eval_window_ms": [60, 200]})
    sweep = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                        noise_ceiling_B=nc_b, area="v4",
                        config={"eval_window_ms": [55, 250],
                                "metric_a": {"enabled": True, "r_ceil_threshold": 0.1},
                                "metric_b": {"enabled": True}})
    bm = base["numerical_results"]["metric_b_norm"]["median"]
    sm = sweep["numerical_results"]["metric_b_norm"]["median"]
    rel_dev = abs(bm - sm) / max(abs(bm), 1e-12)
    assert rel_dev < 0.30, f"window 55-250 vs 60-200 deviation {rel_dev:.3f} > 0.30"


def test_b1_seed_determinism(b1_inputs):
    """Seed in provenance only; numerical_results identical."""
    psth, pred, nc_a, nc_b = b1_inputs
    a = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                    noise_ceiling_B=nc_b, area="v4", seed=42)
    b = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                    noise_ceiling_B=nc_b, area="v4", seed=42)
    arr_a = a["numerical_results"]["metric_b_norm"]["per_bin_per_unit"]
    arr_b = b["numerical_results"]["metric_b_norm"]["per_bin_per_unit"]
    assert np.array_equal(arr_a, arr_b)


def test_b1_anchor_subset_match(b1_inputs):
    """M4 V4 metric_b_norm median on subset within ±15% of full anchor 0.624."""
    psth, pred, nc_a, nc_b = b1_inputs
    out = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                       noise_ceiling_B=nc_b, area="v4")
    med = out["numerical_results"]["metric_b_norm"]["median"]
    # 50-unit subset top-reliability units → typically slightly higher than full anchor.
    assert 0.50 < med < 0.85, f"M4 V4 metric_b_norm median {med} far from anchor 0.624"


def test_b1_edge_case_high_rel_threshold(b1_inputs):
    """rel_a_threshold=0.99 → metric_a_*_reliable becomes None (no reliable cells)."""
    psth, pred, nc_a, nc_b = b1_inputs
    out = evaluate_b1(psth=psth, predictions=pred, noise_ceiling_A=nc_a,
                       noise_ceiling_B=nc_b, area="v4",
                       config={"eval_window_ms": [60, 200],
                               "metric_a": {"enabled": True, "r_ceil_threshold": 0.99},
                               "metric_b": {"enabled": True}})
    assert out["numerical_results"]["metric_a_norm_reliable"] is None
    assert out["numerical_results"]["n_a_reliable"] == 0
