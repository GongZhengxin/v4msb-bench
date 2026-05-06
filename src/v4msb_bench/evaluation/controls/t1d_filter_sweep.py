"""T1-D — reliability filter sweep on D_eff."""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_psth, load_reliability_mask, load_test_split
from v4msb_bench.evaluation._common import (
    compute_eigenmetrics_per_t,
    covariance_per_t_zscore,
    psth_to_uic,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t1d"


def _default_config() -> dict[str, Any]:
    return {
        "thresholds": [0.10, 0.13, 0.16, 0.20, 0.25, 0.30],
        "eval_window_ms": [60, 200],
        "area": "v4",
    }


def evaluate_t1d(
    cache_path: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    cfg = {**_default_config(), **(config or {})}
    eval_win = tuple(cfg["eval_window_ms"])
    area: Area = cfg["area"]
    thresholds = list(cfg["thresholds"])

    psth = load_psth(cache_path, area=area)
    psth_arr = psth_to_uic(psth)
    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)
    eval_mask = time_window_mask(bc, eval_win)

    split = load_test_split(cache_path)
    test_imgs = split["test_image_ids"]
    psth_imgs = np.asarray(psth["image"].values, dtype=np.int64)
    psth_arr = psth_arr[:, np.isin(psth_imgs, test_imgs), :]

    d_eff_per_threshold: dict[str, float] = {}
    for th in thresholds:
        try:
            sel = load_reliability_mask(cache_path, area=area, threshold=float(th))
            unit_ids = sel.values  # post-filter unit IDs
            psth_full_unit_ids = np.arange(1, psth_arr.shape[0] + 1, dtype=np.int64)
            keep = np.isin(psth_full_unit_ids, unit_ids)
            psth_sub = psth_arr[keep]
            cov = covariance_per_t_zscore(psth_sub)
            d_eff, _, _ = compute_eigenmetrics_per_t(cov)
            d_eff_per_threshold[f"{th:.2f}"] = float(np.median(d_eff[eval_mask]))
        except ValueError as e:
            d_eff_per_threshold[f"{th:.2f}"] = float("nan")

    valid = [v for v in d_eff_per_threshold.values() if np.isfinite(v) and v > 0]
    fold_change = max(valid) / max(min(valid), 1e-12) if valid else float("nan")

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "d_eff_per_threshold": d_eff_per_threshold,
            "fold_change": fold_change,
            "thresholds": thresholds,
            "eval_window_ms": list(eval_win),
            "anchor": {"sprint_v16_fold_change_v4": 1.6131},
        },
        "methodology_neural": (
            "Reliability threshold sweep over [0.10, 0.30]; per threshold compute "
            "post-filter unit set, then z-scored covariance + participation ratio "
            "D_eff per bin; median over eval window. fold_change = max / min."
        ),
        "methodology_model": "Not applicable.",
        "asymmetry_explicit": ["Sensitivity check on the reliability threshold default 0.16."],
        "null_distribution": None,
        "provenance": make_provenance(config_snapshot=cfg, extra={"axis_id": AXIS_ID}),
    }
