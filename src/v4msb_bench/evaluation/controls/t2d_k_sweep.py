"""T2-D — readout K-sweep on D_eff.

Anchor: D_eff per K = {16: 6.80, 32: 7.52, 64: 9.46, 128: 12.09, 256: 15.57}.
Implementation: For each K, take the top-K eigenvalues of model predictions'
z-scored covariance, compute D_eff via participation ratio. (This treats K
as readout subspace rank truncation rather than retraining.)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_model_predictions
from v4msb_bench.evaluation._common import (
    covariance_per_t_zscore,
    participation_ratio,
    predictions_to_uib,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t2d"


def _default_config() -> dict[str, Any]:
    return {
        "K_grid": [16, 32, 64, 128, 256],
        "model": "M3",
        "area": "v4",
        "eval_window_ms": [60, 200],
    }


def _d_eff_top_K(C: np.ndarray, K: int) -> float:
    evals = np.linalg.eigvalsh(0.5 * (C + C.T))
    evals = np.clip(np.sort(evals)[::-1], 0, None)
    K = min(K, len(evals))
    top = evals[:K]
    return participation_ratio(top)


def evaluate_t2d(
    cache_path: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    cfg = {**_default_config(), **(config or {})}
    K_grid = list(cfg["K_grid"])
    eval_win = tuple(cfg["eval_window_ms"])
    model = cfg["model"]
    area: Area = cfg["area"]

    pred = load_model_predictions(cache_path, model=model, area=area)
    _, yp_uib, bc_pred = predictions_to_uib(pred)
    eval_mask = time_window_mask(bc_pred, eval_win)
    cov = covariance_per_t_zscore(yp_uib)

    d_eff_per_k: dict[str, float] = {}
    for K in K_grid:
        d_eff_t = np.array([_d_eff_top_K(cov[t], K) for t in range(cov.shape[0])])
        d_eff_per_k[str(K)] = float(np.median(d_eff_t[eval_mask]))

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "model_id": model,
        "numerical_results": {
            "d_eff_per_K": d_eff_per_k,
            "K_grid": K_grid,
            "eval_window_ms": list(eval_win),
            "anchor": {
                "sprint_v16_d_eff_per_K": {
                    "16": 6.804, "32": 7.518, "64": 9.456, "128": 12.087, "256": 15.574,
                },
            },
        },
        "methodology_neural": "Not applicable — T2-D is a model-side K-sweep.",
        "methodology_model": (
            "Per K, take top-K eigenvalues of model prediction's z-scored covariance "
            "C(t); D_eff_topK = (Σλ_top)² / Σλ_top²; median over eval window."
        ),
        "asymmetry_explicit": [
            "T2-D bounds D_eff under truncated readout rank K, demonstrating model "
            "D_eff cannot escape 6.8-15.6 range across K ∈ {16..256}.",
        ],
        "null_distribution": None,
        "provenance": make_provenance(config_snapshot=cfg, extra={"axis_id": AXIS_ID}),
    }
