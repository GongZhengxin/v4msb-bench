"""T3-B — M4 temporal ACF half-decay (over-smoothing)."""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_model_predictions
from v4msb_bench.evaluation._common import predictions_to_uib
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t3b"


def _half_decay_lag_ms(acf: np.ndarray, bin_step_ms: float = 5.0) -> float:
    """First lag where ACF drops below 0.5 of lag-0 value."""
    a0 = acf[0]
    if a0 <= 0:
        return float("nan")
    rel = acf / a0
    below = np.where(rel < 0.5)[0]
    if len(below) == 0:
        return float("nan")
    return float(below[0] * bin_step_ms)


def _temporal_acf_per_unit(yp: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Per-unit temporal ACF averaged over images.

    Parameters
    ----------
    yp : ndarray (n_unit, n_image, n_bin)
    """
    n_unit, n_image, n_bin = yp.shape
    acf = np.zeros((n_unit, max_lag + 1))
    for u in range(n_unit):
        # Center per image, accumulate ACF across images.
        x = yp[u] - yp[u].mean(axis=1, keepdims=True)  # (n_image, n_bin)
        denom = (x ** 2).sum(axis=1)
        denom = np.where(denom == 0, 1.0, denom)
        for lag in range(max_lag + 1):
            num = (x[:, : n_bin - lag] * x[:, lag:]).sum(axis=1)
            acf[u, lag] = (num / denom).mean()
    return acf


def evaluate_t3b(
    cache_path: str | None = None,
    *,
    area: Area = "v4",
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """M4 vs M3 ACF half-decay (over-smoothing direction)."""
    pred_m3 = load_model_predictions(cache_path, model="M3", area=area)
    pred_m4 = load_model_predictions(cache_path, model="M4", area=area)
    _, yp_m3, _ = predictions_to_uib(pred_m3)
    _, yp_m4, _ = predictions_to_uib(pred_m4)

    acf_m3 = _temporal_acf_per_unit(yp_m3, max_lag=15)
    acf_m4 = _temporal_acf_per_unit(yp_m4, max_lag=15)
    half_m3 = float(np.median([_half_decay_lag_ms(acf_m3[u]) for u in range(acf_m3.shape[0])]))
    half_m4 = float(np.median([_half_decay_lag_ms(acf_m4[u]) for u in range(acf_m4.shape[0])]))

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "m3_acf_half_decay_ms": half_m3,
            "m4_acf_half_decay_ms": half_m4,
            "m4_minus_m3_ms": half_m4 - half_m3,
            "anchor": {"m4_qualitative": "20 ms", "m3_qualitative": "10-15 ms",
                        "neural_qualitative": "5 ms"},
        },
        "methodology_neural": "Not applicable — T3-B is model over-smoothing diagnostic.",
        "methodology_model": (
            "Per-unit temporal ACF averaged over 993 test images; half-decay lag = "
            "first lag where ACF drops below 0.5 × ACF(0); median over units."
        ),
        "asymmetry_explicit": [
            "M4 raised-cosine basis over-smooths temporal predictions; expect "
            "half_m4 > half_m3 ≥ neural anchor 5 ms."
        ],
        "null_distribution": None,
        "provenance": make_provenance(extra={"axis_id": AXIS_ID, "area": area}),
    }
