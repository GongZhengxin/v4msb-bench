"""B7 — within-area population covariance C(t) similarity.

Ported from ``paper_v4msb/scripts/eval_b7_covariance.py``. Computes per-area:

* **C(t)** = z-scored population covariance per time bin.
* **RV coefficient(t)** between neural C_n(t) and model C_m(t).
* **Top-K subspace alignment(t)** (Grassmann) between top-K eigenvectors.

Reports peak (80-160 ms) and late (200-250 ms) window medians per axis.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from v4msb_bench.data.loader import Area
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    population_covariance_per_t,
    predictions_to_uib,
    psth_to_uic,
    rv_coefficient,
    time_window_mask,
    topk_subspace_alignment,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b7"


def _default_config() -> dict[str, Any]:
    return {
        "windows": {
            "peak_ms": [80, 160],
            "late_ms": [200, 250],
        },
        "K_subspace": 10,
    }


def evaluate_b7(
    *,
    psth: xr.DataArray,
    predictions: dict,
    area: Area,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate B7 covariance similarity for one (model, area)."""
    cfg = {**_default_config(), **(config or {})}
    peak_ms = tuple(cfg["windows"]["peak_ms"])
    late_ms = tuple(cfg["windows"]["late_ms"])
    K = int(cfg["K_subspace"])

    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)
    psth_arr = psth_to_uic(psth)
    _, yp_iub, bc_pred = predictions_to_uib(predictions)
    if not np.allclose(bc, bc_pred):
        raise ValueError("B7: psth and predictions have different time_bin coords.")

    # Slice both to the common image set (test 993). Predictions are already on
    # test set; we slice neural to that set.
    test_imgs = np.asarray(predictions["y_test"]["image"].values, dtype=np.int64)
    psth_imgs = np.asarray(psth["image"].values, dtype=np.int64)
    img_keep = np.isin(psth_imgs, test_imgs)
    psth_test = psth_arr[:, img_keep, :]

    C_n = population_covariance_per_t(psth_test)
    C_m = population_covariance_per_t(yp_iub)

    n_bin = C_n.shape[0]
    rv = np.array([rv_coefficient(C_n[t], C_m[t]) for t in range(n_bin)])
    align = np.array([topk_subspace_alignment(C_n[t], C_m[t], k=K) for t in range(n_bin)])
    assert_no_nan_inf(rv, "B7 RV(t)")
    assert_no_nan_inf(align, "B7 top-K alignment(t)")

    peak_mask = time_window_mask(bc, peak_ms)
    late_mask = time_window_mask(bc, late_ms)
    rv_peak = float(np.median(rv[peak_mask]))
    rv_late = float(np.median(rv[late_mask]))
    align_peak = float(np.median(align[peak_mask]))
    align_late = float(np.median(align[late_mask]))

    numerical_results: dict[str, Any] = {
        "rv_t": rv.astype(np.float64),
        "topk_align_t": align.astype(np.float64),
        "rv_peak_median": rv_peak,
        "rv_late_median": rv_late,
        "rv_drop_peak_to_late": rv_peak - rv_late,
        "topk_align_peak_median": align_peak,
        "topk_align_late_median": align_late,
        "topk_align_drop_peak_to_late": align_peak - align_late,
        "K_subspace": K,
        "peak_ms": list(peak_ms),
        "late_ms": list(late_ms),
    }

    methodology_neural = (
        "Per-bin z-scored population covariance C(t) on PSTH (n_unit, n_image, n_bin). "
        "Each unit is z-scored across image; outer product yields covariance per bin. "
        "RV coefficient = trace(C_n C_m) / sqrt(trace(C_n²) trace(C_m²)) per bin. "
        "Top-K subspace alignment = ||V_n.T @ V_m||_F² / K (Grassmann similarity)."
    )
    methodology_model = (
        "Identical C(t) computation on model yp_test (993 test images). "
        "Per-bin RV + top-K alignment between C_n(t) and C_m(t)."
    )
    asymmetry_explicit = [
        "SYMMETRIC: same z-scoring + covariance + RV + Grassmann pipeline on both sides.",
        "Window choice 80-160 ms peak / 200-250 ms late selected per Conwell 2024 + "
        "stimulus-driven peak literature.",
    ]

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "model_id": predictions.get("model_id") or predictions["y_test"].attrs.get("model"),
        "numerical_results": numerical_results,
        "methodology_neural": methodology_neural,
        "methodology_model": methodology_model,
        "asymmetry_explicit": asymmetry_explicit,
        "null_distribution": None,
        "provenance": make_provenance(
            config_snapshot=cfg,
            extra={"axis_id": AXIS_ID, "area": area, "seed": seed},
        ),
    }
