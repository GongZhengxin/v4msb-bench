"""B5 — cross-area cross-temporal RSA matrix + asymmetry index + ridge lag.

Ported from ``paper_v4msb/scripts/diag_d_path1_cross_area_RSA.py``. Computes:

* **M[t_V4, t_MSB]** = Spearman ρ between V4 RDM(t_V4) and MSB RDM(t_MSB),
  per-bin upper-triangle 1-Pearson RDMs.
* **AI** (asymmetry index) = (mean upper - mean lower) / (mean upper + mean
  lower) over the eval window with |Δt| > 10 ms.
* **on-diag mean** + **forward ridge strength** + **forward ridge d_ms**.
* **leading-time index d*** = argmax_d ⟨M[t, t+d]⟩ over eval window.

Cross-area axis: takes V4 + MSB neural PSTH and (optionally) V4 + MSB model
predictions. Model is computed in the same convention.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from v4msb_bench.evaluation._common import (
    asymmetry_index,
    assert_no_nan_inf,
    compute_rdm_per_t_triu,
    cross_area_rsa_matrix,
    leading_time_index,
    predictions_to_uib,
    psth_to_uic,
    ridge_sharpness,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b5"


def _default_config() -> dict[str, Any]:
    return {
        "eval_window_ms": [60, 200],
        "asymmetry_threshold_ms": 10,
        "lag_range_ms": [-80, 80],
        "ridge_max_d_ms": 60,
        "test_image_only": True,
    }


def _compute_axis_metrics(rdm_v4: np.ndarray, rdm_msb: np.ndarray, bc: np.ndarray, cfg: dict) -> dict[str, Any]:
    M = cross_area_rsa_matrix(rdm_v4, rdm_msb)
    eval_win = tuple(cfg["eval_window_ms"])
    threshold_ms = float(cfg["asymmetry_threshold_ms"])
    lag_range = tuple(cfg["lag_range_ms"])
    ridge_max_d = float(cfg["ridge_max_d_ms"])
    ai, fwd, rev = asymmetry_index(M, bc, eval_win, threshold_ms=threshold_ms)
    on_diag, ridge, ridge_d = ridge_sharpness(M, bc, eval_win, max_d_ms=ridge_max_d)
    d_star, lag_curve, lag_axis = leading_time_index(M, bc, eval_win, lag_range_ms=lag_range)
    return {
        "rsa_matrix": M.astype(np.float32),
        "asymmetry_index": ai,
        "forward_mean": fwd,
        "reverse_mean": rev,
        "on_diag_mean": on_diag,
        "ridge_strength": ridge,
        "ridge_d_ms": ridge_d,
        "leading_time_d_star_ms": d_star,
        "lag_curve": lag_curve.astype(np.float64),
        "lag_axis_ms": lag_axis.astype(np.float64),
    }


def evaluate_b5(
    *,
    psth_v4: xr.DataArray,
    psth_msb: xr.DataArray,
    predictions_v4: dict | None = None,
    predictions_msb: dict | None = None,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate B5 cross-temporal RSA on neural V4-MSB pair (and optional models)."""
    cfg = {**_default_config(), **(config or {})}

    bc = np.asarray(psth_v4["time_bin"].values, dtype=np.float64)
    bc_msb = np.asarray(psth_msb["time_bin"].values, dtype=np.float64)
    if not np.array_equal(bc, bc_msb):
        raise ValueError("B5: V4 and MSB PSTH have different time_bin coords.")

    psth_v4_arr = psth_to_uic(psth_v4)
    psth_msb_arr = psth_to_uic(psth_msb)

    # Slice to common test images if requested (paper convention: 993 test).
    if cfg["test_image_only"]:
        v4_imgs = np.asarray(psth_v4["image"].values)
        msb_imgs = np.asarray(psth_msb["image"].values)
        common = np.intersect1d(v4_imgs, msb_imgs)
        if predictions_v4 is not None:
            test_imgs = np.asarray(predictions_v4["y_test"]["image"].values)
            common = np.intersect1d(common, test_imgs)
        v4_keep = np.isin(v4_imgs, common)
        msb_keep = np.isin(msb_imgs, common)
        psth_v4_arr = psth_v4_arr[:, v4_keep, :]
        psth_msb_arr = psth_msb_arr[:, msb_keep, :]

    # Neural side
    rdm_v4_n = compute_rdm_per_t_triu(psth_v4_arr)
    rdm_msb_n = compute_rdm_per_t_triu(psth_msb_arr)
    neural_metrics = _compute_axis_metrics(rdm_v4_n, rdm_msb_n, bc, cfg)
    assert_no_nan_inf(np.array([neural_metrics["asymmetry_index"]]), "B5 neural AI")

    numerical_results: dict[str, Any] = {"neural": neural_metrics}

    if predictions_v4 is not None and predictions_msb is not None:
        _, yp_v4_uib, _ = predictions_to_uib(predictions_v4)
        _, yp_msb_uib, _ = predictions_to_uib(predictions_msb)
        rdm_v4_m = compute_rdm_per_t_triu(yp_v4_uib)
        rdm_msb_m = compute_rdm_per_t_triu(yp_msb_uib)
        model_metrics = _compute_axis_metrics(rdm_v4_m, rdm_msb_m, bc, cfg)
        numerical_results["model"] = model_metrics

    methodology_neural = (
        "Per-bin upper-triangle 1-Pearson RDM in image-pair space using z-scored "
        "population vector. Cross-area RSA M[t_V4, t_MSB] = Spearman ρ on rank-"
        "transformed RDM upper triangles. Asymmetry index AI = (upper - lower) / "
        "(upper + lower) with |Δt| > 10 ms threshold over eval window 60-200 ms; "
        "positive AI = V4 leads MSB. Forward ridge strength = max over d ∈ [5, 60] ms "
        "of mean(M[t, t+d]). Leading-time d* = argmax_d ⟨M[t, t+d]⟩ over [-80, +80] ms."
    )
    methodology_model = (
        "Identical RDM + cross-area RSA pipeline applied to model V4 + MSB predictions. "
        "Same z-score-by-image normalization."
    )
    asymmetry_explicit = [
        "SYMMETRIC at axis-construction level: RDM + Spearman pipeline identical "
        "for neural and model.",
        "By-construction caveat: model V4 and MSB share the same DNN backbone, so "
        "model AI is bounded by readout-learned differential — narrative anchor 'shared "
        "backbone drives both readouts in parallel without a generative cross-area "
        "channel'.",
    ]

    return {
        "axis_id": AXIS_ID,
        "area": "v4-msb",
        "numerical_results": numerical_results,
        "methodology_neural": methodology_neural,
        "methodology_model": methodology_model,
        "asymmetry_explicit": asymmetry_explicit,
        "null_distribution": None,  # permutation null is Stage-3 (T1-C control)
        "provenance": make_provenance(
            config_snapshot=cfg,
            extra={"axis_id": AXIS_ID, "seed": seed},
        ),
    }
