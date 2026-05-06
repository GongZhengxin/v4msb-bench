"""B2 — within-trial early-vs-late phase selectivity reordering.

Ported from ``paper_v4msb/scripts/diag_c_drift_floor.py`` + the post-D2
unclipped switch from ``sprint_v18_2/t1.8.2e_b2_unclipped_wilcoxon.py``.

Key methodological choices (post-D2 user disposition):

* **Unclipped is canonical** for the paired Wilcoxon hypothesis test
  (preserves abstract "p ≤ 10⁻¹³" verbatim).
* **Clipped path retained** as visualization-friendly normalization secondary.
* d_floor (per-unit, within-phase split-half) is **shipped pre-computed** —
  computing it from scratch requires per-trial raster which is not part of
  the v0.1 cache.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from scipy.stats import wilcoxon

from v4msb_bench.data.loader import Area
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    normalize_drift_clipped,
    normalize_drift_unclipped,
    predictions_to_uib,
    psth_to_uic,
    selectivity_drift_observed,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b2"


def _default_config() -> dict[str, Any]:
    return {
        "eval_window_ms": [60, 200],
        "early_phase_ms": [60, 130],
        "late_phase_ms": [130, 200],
        "top_k_images": 50,
        "wilcoxon": {"use_clipped": False},
    }


def evaluate_b2(
    *,
    psth: xr.DataArray,
    predictions: dict,
    d_floor: xr.DataArray,
    area: Area,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate B2 phase-reordering for one (model, area)."""
    cfg = {**_default_config(), **(config or {})}
    early = tuple(cfg["early_phase_ms"])
    late = tuple(cfg["late_phase_ms"])
    top_k = int(cfg["top_k_images"])
    use_clipped = bool(cfg["wilcoxon"]["use_clipped"])

    psth_arr = psth_to_uic(psth)  # (n_unit, n_image, n_bin)
    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)

    # Predictions: (n_unit, n_image, n_bin) for axis-consistent processing.
    # Note y_test is the ground-truth slice on test images only — but B2 in the
    # canonical pipeline computes d_drift on the FULL PSTH (n_unit × 10072 ×
    # 60). For per-(model, area) evaluation against neural, we must compute
    # d_drift_obs on neural full PSTH AND on model yp_test where the image
    # axis is just the test 993. Sprint convention: model d_drift uses model
    # yp_test (n_image=993) and neural d_drift uses full neural PSTH
    # (n_image=10072). The two distributions are then compared via Wilcoxon
    # (paired across units).
    _, yp_iub, bc_pred = predictions_to_uib(predictions)
    n_unit_pred = yp_iub.shape[0]

    n_unit_psth = psth_arr.shape[0]
    if n_unit_pred != n_unit_psth:
        raise ValueError(
            f"B2: predictions n_unit={n_unit_pred} != psth n_unit={n_unit_psth}; "
            "model and neural caches are inconsistent."
        )

    d_floor_arr = np.asarray(d_floor.values, dtype=np.float64)
    if d_floor_arr.shape != (n_unit_psth,):
        raise ValueError(
            f"B2: d_floor shape {d_floor_arr.shape} != ({n_unit_psth},) for area={area}"
        )

    # Neural d_drift_obs on FULL PSTH (10072 images).
    d_drift_neural = selectivity_drift_observed(
        psth_arr, bc, early_window_ms=early, late_window_ms=late, top_k=top_k
    )
    # Model d_drift_obs on yp_test (993 images).
    d_drift_model = selectivity_drift_observed(
        yp_iub, bc_pred, early_window_ms=early, late_window_ms=late, top_k=top_k
    )

    # Normalize against neural d_floor (per spec — model uses neural floor for
    # fair noise-floor anchoring).
    d_neural_clip = normalize_drift_clipped(d_drift_neural, d_floor_arr)
    d_model_clip = normalize_drift_clipped(d_drift_model, d_floor_arr)
    d_neural_unclip = normalize_drift_unclipped(d_drift_neural, d_floor_arr)
    d_model_unclip = normalize_drift_unclipped(d_drift_model, d_floor_arr)

    # Wilcoxon: paired (model under-predicts neural drift), one-sided "less".
    # Both clipped and unclipped paths reported; unclipped is canonical (D2).
    wilc_clip = wilcoxon(d_model_clip, d_neural_clip, alternative="less")
    wilc_unclip = wilcoxon(d_model_unclip, d_neural_unclip, alternative="less")

    assert_no_nan_inf(d_drift_neural, "B2 d_drift_neural")
    assert_no_nan_inf(d_drift_model, "B2 d_drift_model")
    assert_no_nan_inf(d_floor_arr, "B2 d_floor")

    canonical_p = float(wilc_unclip.pvalue) if not use_clipped else float(wilc_clip.pvalue)
    canonical_path = "unclipped" if not use_clipped else "clipped"

    numerical_results: dict[str, Any] = {
        "d_floor_median": float(np.median(d_floor_arr)),
        "d_floor_per_unit": d_floor_arr.astype(np.float32),
        "neural_d_drift_obs_median": float(np.median(d_drift_neural)),
        "model_d_drift_obs_median": float(np.median(d_drift_model)),
        "neural_d_drift_norm_clip_median": float(np.median(d_neural_clip)),
        "model_d_drift_norm_clip_median": float(np.median(d_model_clip)),
        "neural_d_drift_norm_unclip_median": float(np.median(d_neural_unclip)),
        "model_d_drift_norm_unclip_median": float(np.median(d_model_unclip)),
        "wilcoxon_clipped_p": float(wilc_clip.pvalue),
        "wilcoxon_clipped_statistic": float(wilc_clip.statistic),
        "wilcoxon_unclipped_p": float(wilc_unclip.pvalue),
        "wilcoxon_unclipped_statistic": float(wilc_unclip.statistic),
        "canonical_path": canonical_path,
        "canonical_p": canonical_p,
        "early_phase_ms": list(early),
        "late_phase_ms": list(late),
        "top_k_images": top_k,
        "n_unit": int(n_unit_psth),
    }

    methodology_neural = (
        "Within-phase split-half drift floor d_floor (50 random 6/6 trial splits, "
        "RNG_SEED=42, top-50 image set Jaccard distance averaged over early "
        "(60-110 ms) + late (150-200 ms) windows; **shipped pre-computed in cache**). "
        "d_drift_obs = top-50 Jaccard between early-mean and late-mean PSTH per unit. "
        "d_drift_norm = (d_obs - d_floor) / (1 - d_floor); unclipped retains signed "
        "values, clipped truncates to [0, 1] for visualization."
    )
    methodology_model = (
        "Same d_drift_obs computation on model yp_test (993 test images); model uses "
        "NEURAL d_floor (deterministic model has no trial noise). Paired Wilcoxon model "
        "vs neural d_drift_norm, alternative='less'. **Unclipped is canonical** post-D2."
    )
    asymmetry_explicit = [
        "ASYMMETRIC by design: neural side absorbs trial-noise via d_floor; model side "
        "uses neural floor for fair comparison (model is deterministic).",
        "Bias-direction: against models — strengthens narrative if model still under-predicts.",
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
