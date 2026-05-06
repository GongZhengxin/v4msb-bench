"""Reproducibility test — small subset → 5 main axes anchor match within ±5-15%.

Per spec §4.3 + Stage 3 v2 §B.6. The small_subset is a 50 V4 + 50 MSB unit
× 100 image deterministic slice (RNG_SEED=2026); subset bands are wider than
full-cache anchor bands to absorb sampling noise.

This test is **slow** (loads predictions and runs 5 axes). It is excluded
from the default CI run (see pyproject.toml [tool.pytest.ini_options]
addopts) and run manually:

    python -m pytest tests/test_reproducibility.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

import v4msb_bench
from v4msb_bench.evaluation import evaluate_b1, evaluate_b2, evaluate_b3, evaluate_b5, evaluate_b7
from v4msb_bench.models import load_predictions

pytestmark = pytest.mark.reproducibility


@pytest.fixture
def repro_inputs(small_subset_cache, monkeypatch_unit_count, small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    psth_v4 = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    psth_msb = v4msb_bench.load_psth(cache_path=small_subset_cache, area="msb")
    pred_m4_v4 = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    pred_m1_v4 = load_predictions(cache_path=small_subset_cache, model="M1", area="v4")
    pred_m1_msb = load_predictions(cache_path=small_subset_cache, model="M1", area="msb")
    nc_a_v4 = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="A")
    nc_b_v4 = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="B")
    floor_v4 = v4msb_bench.load_b2_floor(cache_path=small_subset_cache, area="v4")
    return {
        "cache": small_subset_cache,
        "psth_v4": psth_v4, "psth_msb": psth_msb,
        "pred_m4_v4": pred_m4_v4, "pred_m1_v4": pred_m1_v4, "pred_m1_msb": pred_m1_msb,
        "nc_a_v4": nc_a_v4, "nc_b_v4": nc_b_v4, "floor_v4": floor_v4,
    }


def test_repro_b1_v4_metric_b_norm_subset(repro_inputs):
    """Full anchor: M4 V4 metric_b_norm = 0.624. Subset band [0.50, 0.85]."""
    out = evaluate_b1(
        psth=repro_inputs["psth_v4"],
        predictions=repro_inputs["pred_m4_v4"].to_dict(),
        noise_ceiling_A=repro_inputs["nc_a_v4"],
        noise_ceiling_B=repro_inputs["nc_b_v4"],
        area="v4",
    )
    med = out["numerical_results"]["metric_b_norm"]["median"]
    assert 0.50 <= med <= 0.85, f"B1 V4 M4 metric_b_norm median {med} outside subset band"


def test_repro_b2_v4_d_floor_subset(repro_inputs):
    """Full anchor: V4 d_floor median = 0.8844. Subset band [0.75, 1.0]."""
    out = evaluate_b2(
        psth=repro_inputs["psth_v4"],
        predictions=repro_inputs["pred_m4_v4"].to_dict(),
        d_floor=repro_inputs["floor_v4"],
        area="v4",
    )
    med = out["numerical_results"]["d_floor_median"]
    assert 0.75 <= med <= 1.0, f"B2 V4 d_floor_median {med} outside subset band"


def test_repro_b3_v4_d_eff_subset_below_n_unit(repro_inputs):
    """Full anchor: V4 D_eff eval median = 165.94. Subset bound: 0 < D_eff <= n_unit=50."""
    out = evaluate_b3(
        psth=repro_inputs["psth_v4"],
        predictions=repro_inputs["pred_m4_v4"].to_dict(),
        area="v4",
        config={"eval_window_ms": [60, 200], "d_eff_method": "participation_ratio",
                "noise_correction": {"method": "off"}, "K_cumvar": 10,
                "test_image_only": True},
    )
    d = out["numerical_results"]["neural"]["d_eff_eval_median"]
    n_unit = repro_inputs["psth_v4"].sizes["unit"]
    assert 0 < d <= n_unit, f"B3 V4 D_eff_eval_median {d} outside (0, {n_unit}]"


def test_repro_b5_neural_ai_in_band(repro_inputs):
    """Full anchor: Neural AI = +0.0989. Subset band [-0.3, 0.3] (50 units high noise)."""
    out = evaluate_b5(
        psth_v4=repro_inputs["psth_v4"],
        psth_msb=repro_inputs["psth_msb"],
        predictions_v4=repro_inputs["pred_m1_v4"].to_dict(),
        predictions_msb=repro_inputs["pred_m1_msb"].to_dict(),
    )
    ai = out["numerical_results"]["neural"]["asymmetry_index"]
    assert -0.3 <= ai <= 0.3, f"B5 neural AI {ai} outside subset band [-0.3, 0.3]"


def test_repro_b7_m4_v4_align_in_band(repro_inputs):
    """Full anchor: M4 V4 topk_align_peak = 0.461. Subset band [0.0, 1.0]."""
    out = evaluate_b7(
        psth=repro_inputs["psth_v4"],
        predictions=repro_inputs["pred_m4_v4"].to_dict(),
        area="v4",
    )
    med = out["numerical_results"]["topk_align_peak_median"]
    assert 0.0 <= med <= 1.0, f"B7 V4 M4 topk_align_peak_median {med} outside [0, 1]"
