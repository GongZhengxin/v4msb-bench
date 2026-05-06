"""T3-D — Two-branch ensemble alpha-sweep pilot."""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_model_predictions, load_psth
from v4msb_bench.evaluation._common import (
    pearson_r_per_bin_unit,
    predictions_to_iub_y_yp,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t3d"


def evaluate_t3d(
    cache_path: str | None = None,
    *,
    area: Area = "v4",
    alpha_grid: list[float] | None = None,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-branch ensemble: yhat = (1-alpha)*M3 + alpha*M4; sweep alpha."""
    if alpha_grid is None:
        alpha_grid = [0.0, 0.25, 0.5, 0.75, 1.0]

    pred_m3 = load_model_predictions(cache_path, model="M3", area=area)
    pred_m4 = load_model_predictions(cache_path, model="M4", area=area)
    y, yp_m3, _ = predictions_to_iub_y_yp(pred_m3)
    _, yp_m4, _ = predictions_to_iub_y_yp(pred_m4)

    median_r_per_alpha: dict[str, float] = {}
    for alpha in alpha_grid:
        yp_mix = (1.0 - alpha) * yp_m3 + alpha * yp_m4
        r = pearson_r_per_bin_unit(y, yp_mix)
        median_r_per_alpha[f"{alpha:.2f}"] = float(np.nanmedian(r))

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "median_r_per_alpha": median_r_per_alpha,
            "alpha_grid": alpha_grid,
            "best_alpha": max(median_r_per_alpha, key=median_r_per_alpha.get),
            "anchor": {"interpretation": "post-hoc ensemble; marginal gain expected"},
        },
        "methodology_neural": "Not applicable — T3-D is post-hoc ensemble pilot.",
        "methodology_model": (
            "yhat_alpha = (1-alpha) * yp_M3 + alpha * yp_M4; per-bin median "
            "Pearson r vs neural y_test over n_image."
        ),
        "asymmetry_explicit": [
            "Marginal gain expected; true two-branch architecture requires "
            "separate trained features per branch (not post-hoc weighted sum)."
        ],
        "null_distribution": None,
        "provenance": make_provenance(extra={"axis_id": AXIS_ID, "area": area}),
    }
