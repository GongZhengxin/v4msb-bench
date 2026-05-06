"""T3-A — M4 vs M3 dominant-mode alignment peak (+20.13% anchor)."""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_model_predictions, load_psth
from v4msb_bench.evaluation.main_axes.b7_covariance import evaluate_b7
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t3a"


def evaluate_t3a(
    cache_path: str | None = None,
    *,
    area: Area = "v4",
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """M4 vs M3 alignment peak/late deltas via B7 RV + Grassmann."""
    psth = load_psth(cache_path, area=area)
    pred_m3 = load_model_predictions(cache_path, model="M3", area=area)
    pred_m4 = load_model_predictions(cache_path, model="M4", area=area)
    out_m3 = evaluate_b7(psth=psth, predictions={**pred_m3, "model_id": "M3"}, area=area, config=config, seed=seed)
    out_m4 = evaluate_b7(psth=psth, predictions={**pred_m4, "model_id": "M4"}, area=area, config=config, seed=seed)

    a_m3_peak = out_m3["numerical_results"]["topk_align_peak_median"]
    a_m4_peak = out_m4["numerical_results"]["topk_align_peak_median"]
    a_m3_late = out_m3["numerical_results"]["topk_align_late_median"]
    a_m4_late = out_m4["numerical_results"]["topk_align_late_median"]
    delta_peak_pct = (a_m4_peak - a_m3_peak) / max(a_m3_peak, 1e-12) * 100.0
    delta_late_pct = (a_m4_late - a_m3_late) / max(a_m3_late, 1e-12) * 100.0

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "m3_align_peak": a_m3_peak,
            "m4_align_peak": a_m4_peak,
            "m3_align_late": a_m3_late,
            "m4_align_late": a_m4_late,
            "delta_peak_pct": delta_peak_pct,
            "delta_late_pct": delta_late_pct,
            "anchor": {"abstract_v4_peak_pct": 20.13, "abstract_msb_peak_pct": 26.91},
        },
        "methodology_neural": "Reuses B7 axis pipeline.",
        "methodology_model": "M4 vs M3 align peak/late delta = (a_M4 - a_M3) / a_M3.",
        "asymmetry_explicit": ["Quantifies the raised-cosine basis prescription gain."],
        "null_distribution": None,
        "provenance": make_provenance(extra={"axis_id": AXIS_ID, "area": area}),
    }
