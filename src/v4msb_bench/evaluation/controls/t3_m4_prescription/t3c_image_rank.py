"""T3-C — image-rank correlation early vs late (smoothing in V4 anchor 0.74)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr

from v4msb_bench.data.loader import Area, load_model_predictions, load_psth
from v4msb_bench.evaluation._common import (
    predictions_to_uib,
    psth_to_uic,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t3c"


def _image_rank_corr_per_unit(arr: np.ndarray, bc: np.ndarray,
                               early: tuple[float, float], late: tuple[float, float]) -> np.ndarray:
    """Per-unit Spearman correlation between early-mean and late-mean image
    response rankings."""
    early_mask = time_window_mask(bc, early)
    late_mask = time_window_mask(bc, late)
    early_resp = arr[:, :, early_mask].mean(axis=2)  # (n_unit, n_image)
    late_resp = arr[:, :, late_mask].mean(axis=2)
    n_unit = arr.shape[0]
    out = np.zeros(n_unit)
    for u in range(n_unit):
        if np.std(early_resp[u]) == 0 or np.std(late_resp[u]) == 0:
            out[u] = float("nan")
            continue
        r, _ = spearmanr(early_resp[u], late_resp[u])
        out[u] = r if np.isfinite(r) else float("nan")
    return out


def evaluate_t3c(
    cache_path: str | None = None,
    *,
    area: Area = "v4",
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Image-rank corr early-vs-late on M3 + M4 + neural."""
    cfg = config or {}
    early = tuple(cfg.get("early_phase_ms", [60, 130]))
    late = tuple(cfg.get("late_phase_ms", [130, 200]))

    psth = load_psth(cache_path, area=area)
    psth_arr = psth_to_uic(psth)
    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)

    pred_m3 = load_model_predictions(cache_path, model="M3", area=area)
    pred_m4 = load_model_predictions(cache_path, model="M4", area=area)
    _, yp_m3, _ = predictions_to_uib(pred_m3)
    _, yp_m4, _ = predictions_to_uib(pred_m4)

    # Slice neural to test images for fair comparison.
    test_imgs = pred_m3["y_test"]["image"].values
    psth_imgs = psth["image"].values
    keep = np.isin(psth_imgs, test_imgs)
    psth_test = psth_arr[:, keep, :]

    rank_neural = _image_rank_corr_per_unit(psth_test, bc, early, late)
    rank_m3 = _image_rank_corr_per_unit(yp_m3, bc, early, late)
    rank_m4 = _image_rank_corr_per_unit(yp_m4, bc, early, late)

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "rank_corr_neural_median": float(np.nanmedian(rank_neural)),
            "rank_corr_m3_median": float(np.nanmedian(rank_m3)),
            "rank_corr_m4_median": float(np.nanmedian(rank_m4)),
            "anchor": {
                "neural_v4": 0.27, "m3_v4": 0.71, "m4_v4": 0.74,
                "interpretation": "M4 over-smoothing → much higher rank consistency",
            },
        },
        "methodology_neural": (
            "Per-unit Spearman correlation between mean-response ranking in early "
            "(60-130 ms) vs late (130-200 ms) windows."
        ),
        "methodology_model": "Same Spearman pipeline applied to model predictions.",
        "asymmetry_explicit": [
            "Direction expected: rank_m4 > rank_m3 > rank_neural (smoothing → "
            "higher early-late ranking consistency)."
        ],
        "null_distribution": None,
        "provenance": make_provenance(extra={"axis_id": AXIS_ID, "area": area}),
    }
