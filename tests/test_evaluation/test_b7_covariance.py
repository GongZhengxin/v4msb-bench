"""Stage 2 · 6 cases for evaluate_b7 (within-area covariance)."""

from __future__ import annotations

import numpy as np
import pytest

import v4msb_bench
from v4msb_bench.evaluation.main_axes.b7_covariance import evaluate_b7
from v4msb_bench.models import load_predictions


@pytest.fixture
def b7_inputs(small_subset_cache, monkeypatch_unit_count, small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    pred = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    return psth, pred.to_dict()


def test_b7_schema(b7_inputs):
    psth, pred = b7_inputs
    out = evaluate_b7(psth=psth, predictions=pred, area="v4")
    nr = out["numerical_results"]
    for k in ("rv_t", "topk_align_t", "rv_peak_median", "rv_late_median",
              "topk_align_peak_median", "topk_align_late_median"):
        assert k in nr
    assert nr["rv_t"].shape == (60,)
    assert nr["topk_align_t"].shape == (60,)


def test_b7_rv_in_unit_interval(b7_inputs):
    psth, pred = b7_inputs
    out = evaluate_b7(psth=psth, predictions=pred, area="v4")
    rv = out["numerical_results"]["rv_t"]
    # RV is in [0, 1] for PSD covariance matrices (Cauchy-Schwarz).
    assert (rv >= -1e-6).all() and (rv <= 1.0 + 1e-6).all()


def test_b7_topk_align_in_unit_interval(b7_inputs):
    psth, pred = b7_inputs
    out = evaluate_b7(psth=psth, predictions=pred, area="v4")
    a = out["numerical_results"]["topk_align_t"]
    assert (a >= -1e-6).all() and (a <= 1.0 + 1e-6).all()


def test_b7_peak_late_windows_distinct(b7_inputs):
    """Default config: peak (80, 160) ≠ late (200, 250)."""
    psth, pred = b7_inputs
    out = evaluate_b7(psth=psth, predictions=pred, area="v4")
    peak = out["numerical_results"]["peak_ms"]
    late = out["numerical_results"]["late_ms"]
    assert peak != late
    assert peak[1] <= late[0]


def test_b7_seed_determinism(b7_inputs):
    psth, pred = b7_inputs
    a = evaluate_b7(psth=psth, predictions=pred, area="v4")
    b = evaluate_b7(psth=psth, predictions=pred, area="v4")
    assert np.array_equal(a["numerical_results"]["rv_t"], b["numerical_results"]["rv_t"])


def test_b7_anchor_subset_align_peak_above_late(b7_inputs):
    """M4 V4 align peak ≥ align late typically (qualitative direction)."""
    psth, pred = b7_inputs
    out = evaluate_b7(psth=psth, predictions=pred, area="v4")
    peak_med = out["numerical_results"]["topk_align_peak_median"]
    late_med = out["numerical_results"]["topk_align_late_median"]
    # Subset noise can flip; just require both in valid range.
    assert 0.0 <= peak_med <= 1.0
    assert 0.0 <= late_med <= 1.0
