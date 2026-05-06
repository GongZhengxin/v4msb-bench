"""B1 — PSTH baseline (Metric A trajectory + Metric B image-tuning).

Ported from ``paper_v4msb/scripts/eval_b1_dual_axis_v2.py``. Reproduces the
canonical computation exactly: Metric A (per-(unit, image) trajectory r over
the eval window, restricted to reliable cells with rel_A > 0.1) and Metric B
(per-(unit, time_bin) image-tuning r), each with optional noise correction
``r_norm = clip(r_obs / sqrt(rel), 0, 1)``.

Per spec §2.4, the public API is :func:`evaluate_b1` returning a dict with
``axis_id``, ``numerical_results``, ``methodology_neural``,
``methodology_model``, ``asymmetry_explicit``, ``provenance``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from v4msb_bench.data.loader import Area
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    noise_correct_clip,
    pearson_r_per_bin_unit,
    pearson_r_per_image_unit,
    predictions_to_iub_y_yp,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b1"


def _default_config() -> dict[str, Any]:
    return {
        "eval_window_ms": [60, 200],
        "metric_a": {"enabled": True, "r_ceil_threshold": 0.1},
        "metric_b": {"enabled": True},
    }


def evaluate_b1(
    *,
    psth: xr.DataArray,
    predictions: dict,
    noise_ceiling_A: xr.DataArray,  # (image, unit) split-A
    noise_ceiling_B: xr.DataArray,  # (time_bin, unit) split-B
    area: Area,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate B1 PSTH-baseline (Metric A + Metric B) for one (model, area).

    Parameters
    ----------
    psth : xr.DataArray
        Neural PSTH for the area, dims ``("unit", "image", "time_bin")``. Used
        only for axis_id provenance + dim-validation; numerical computation
        uses ``predictions["y_test"]`` (which is the test-image slice of
        ``psth``).
    predictions : dict
        Output of :func:`v4msb_bench.data.load_model_predictions`. Must
        contain ``y_test`` and ``yp_test``.
    noise_ceiling_A : xr.DataArray
        Per-(image, unit) trajectory split-half reliability — divisor for
        Metric A noise correction.
    noise_ceiling_B : xr.DataArray
        Per-(time_bin, unit) image-tuning split-half reliability — divisor
        for Metric B noise correction.
    area : "v4" | "msb"
    config : dict | None
        Optional override of :func:`_default_config`.
    seed : int
        For provenance (no random ops in B1).

    Returns
    -------
    dict
        Keys per §2.4 schema.
    """
    cfg = {**_default_config(), **(config or {})}
    eval_win = tuple(cfg["eval_window_ms"])
    rel_a_thresh = float(cfg["metric_a"]["r_ceil_threshold"])

    # Extract arrays (image, time_bin, unit) layout matching predictions.npz.
    y, yp, bc = predictions_to_iub_y_yp(predictions)
    eval_mask = time_window_mask(bc, eval_win)
    n_image, n_bin, n_unit = y.shape

    # ---------------- Metric B: per-(time_bin, unit) image-tuning r ----------------
    r_b = pearson_r_per_bin_unit(y, yp)  # (n_bin, n_unit)
    r_b_eval = r_b[eval_mask]
    rel_b = np.asarray(noise_ceiling_B.values, dtype=np.float64)  # (n_bin, n_unit)
    rel_b_eval = rel_b[eval_mask]
    r_b_norm = noise_correct_clip(r_b_eval, rel_b_eval)

    # ---------------- Metric A: per-(image, unit) trajectory r over eval window ----------------
    y_eval = y[:, eval_mask, :]
    yp_eval = yp[:, eval_mask, :]
    r_a = pearson_r_per_image_unit(y_eval, yp_eval)  # (n_image, n_unit)
    rel_a = np.asarray(noise_ceiling_A.values, dtype=np.float64)  # (n_image, n_unit)
    reliable_mask = rel_a > rel_a_thresh
    n_a_total = int(r_a.size)
    n_a_reliable = int(reliable_mask.sum())
    if n_a_reliable == 0:
        r_a_norm_reliable = np.array([], dtype=np.float64)
        r_a_raw_reliable = np.array([], dtype=np.float64)
    else:
        r_a_raw_reliable = r_a[reliable_mask]
        r_a_norm_reliable = noise_correct_clip(r_a_raw_reliable, rel_a[reliable_mask])

    # ---------------- NaN / Inf sanity ----------------
    assert_no_nan_inf(r_b_eval, "B1 raw r_b")
    assert_no_nan_inf(r_b_norm, "B1 norm r_b")
    if n_a_reliable > 0:
        assert_no_nan_inf(r_a_raw_reliable, "B1 raw r_a (reliable)")
        assert_no_nan_inf(r_a_norm_reliable, "B1 norm r_a (reliable)")

    numerical_results: dict[str, Any] = {
        "metric_b_raw": {
            "median": float(np.nanmedian(r_b_eval)),
            "mean": float(np.nanmean(r_b_eval)),
            "frac_gt_0.2": float((r_b_eval > 0.2).mean()),
        },
        "metric_b_norm": {
            "median": float(np.nanmedian(r_b_norm)),
            "mean": float(np.nanmean(r_b_norm)),
            "frac_gt_0.4": float((r_b_norm > 0.4).mean()),
            "per_bin_per_unit": r_b_norm.astype(np.float32),
        },
        "metric_a_raw_reliable": (
            {
                "median": float(np.nanmedian(r_a_raw_reliable)),
                "mean": float(np.nanmean(r_a_raw_reliable)),
            }
            if n_a_reliable > 0
            else None
        ),
        "metric_a_norm_reliable": (
            {
                "median": float(np.nanmedian(r_a_norm_reliable)),
                "mean": float(np.nanmean(r_a_norm_reliable)),
                "frac_gt_0.4": float((r_a_norm_reliable > 0.4).mean()),
            }
            if n_a_reliable > 0
            else None
        ),
        "n_a_reliable": n_a_reliable,
        "n_a_total": n_a_total,
        "eval_window_ms": list(eval_win),
        "n_unit": int(n_unit),
        "n_image": int(n_image),
    }

    methodology_neural = (
        "Metric B: per-(unit, time_bin) Pearson r over n_image=993 test stimuli; "
        "noise-corrected r/sqrt(rel_B), clipped [0, 1]. "
        "Metric A: per-(unit, image) Pearson r over the eval window's n_eval_bin "
        "time bins, restricted to reliable cells where reliability_A > 0.1; "
        "noise-corrected r/sqrt(rel_A), clipped [0, 1]. Eval window 60-200 ms canonical."
    )
    methodology_model = (
        "Identical Metric A + B applied to model predictions yp_test; same noise-"
        "ceiling divisors as neural."
    )
    asymmetry_explicit = [
        "SYMMETRIC: same r computation + same noise-ceiling divisor on neural and model sides.",
        "INCONS-6 disambiguation: r_ceil_A (per-(image, unit)) is the appropriate divisor for "
        "Metric A; r_ceil_B (per-(time_bin, unit)) for Metric B.",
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
