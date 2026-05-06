"""B3 — population eigenspectrum geometry (D_eff, alpha, cumvar K=10).

Ported from ``paper_v4msb/scripts/eval_b3_eigenspectrum.py``.

The noise-corrected D_eff (T1-B rcvPCA) is **not** part of v0.1 main-axis
output — it is a Stage-3 control. v0.1 ``evaluate_b3`` returns the raw
participation-ratio D_eff. ``config["noise_correction"]["method"]`` accepts
``"off"`` only in v0.1; ``"rcvpca"`` raises :class:`NotImplementedError`
pointing at the Stage 3 control module.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from v4msb_bench.data.loader import Area
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    compute_eigenmetrics_per_t,
    covariance_per_t_zscore,
    predictions_to_uib,
    psth_to_uic,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b3"


def _default_config() -> dict[str, Any]:
    return {
        "eval_window_ms": [60, 200],
        "d_eff_method": "participation_ratio",
        "noise_correction": {"method": "off"},
        "K_cumvar": 10,
        "test_image_only": True,  # canonical anchor: D_eff computed on 993 test stim only
    }


def evaluate_b3(
    *,
    psth: xr.DataArray,
    predictions: dict | None,
    area: Area,
    test_image_ids: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate B3 dimensionality for one area.

    Parameters
    ----------
    psth : xr.DataArray
        Neural PSTH for the area (full 10072 images).
    predictions : dict | None
        Optional model predictions (from :func:`load_model_predictions`); if
        provided, model D_eff(t) is computed alongside neural and the neural
        side is sliced to the predictions' test image set.
    test_image_ids : np.ndarray | None
        If given, slice neural PSTH to these image IDs. Used when
        ``predictions`` is None and ``config['test_image_only']`` is True.
    """
    cfg = {**_default_config(), **(config or {})}
    eval_win = tuple(cfg["eval_window_ms"])
    K = int(cfg["K_cumvar"])
    test_image_only = bool(cfg["test_image_only"])

    nc_method = cfg["noise_correction"]["method"]
    if nc_method not in ("off", "rcvpca"):
        raise ValueError(
            f"Unknown noise_correction.method={nc_method!r}; expected 'off' or 'rcvpca'."
        )

    psth_arr = psth_to_uic(psth)  # (n_unit, n_image, n_bin)
    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)
    eval_mask = time_window_mask(bc, eval_win)

    # Slice neural PSTH to test images (canonical convention).
    if test_image_only:
        if predictions is not None:
            ids = np.asarray(predictions["y_test"]["image"].values, dtype=np.int64)
        elif test_image_ids is not None:
            ids = np.asarray(test_image_ids, dtype=np.int64)
        else:
            # Fallback: load test split from same cache as the PSTH (uses default
            # cache resolution).
            from v4msb_bench.data import load_test_split

            split = load_test_split()
            ids = split["test_image_ids"]
        psth_imgs = np.asarray(psth["image"].values, dtype=np.int64)
        keep = np.isin(psth_imgs, ids)
        psth_arr = psth_arr[:, keep, :]

    # Neural metrics
    C_n = covariance_per_t_zscore(psth_arr)
    D_n, alpha_n, cv_n = compute_eigenmetrics_per_t(C_n, K=K)
    assert_no_nan_inf(D_n, "B3 neural D_eff")

    numerical_results: dict[str, Any] = {
        "neural": {
            "d_eff_t": D_n.astype(np.float64),
            "alpha_t": alpha_n.astype(np.float64),
            "cumvar_K_t": cv_n.astype(np.float64),
            "d_eff_eval_median": float(np.median(D_n[eval_mask])),
            "alpha_eval_median": float(np.median(alpha_n[eval_mask])),
            "cumvar_K_eval_median": float(np.median(cv_n[eval_mask])),
            "K_cumvar": K,
        },
    }

    # noise_correction.method='rcvpca' delegates to T1-B (Stage 3 hook).
    if nc_method == "rcvpca":
        from v4msb_bench.evaluation.controls.t1b_rcvpca import evaluate_t1b
        t1b_out = evaluate_t1b(
            cache_path=None,
            config={"area": area, "eval_window_ms": list(eval_win),
                    "n_split": 50, "rng_seed": 2026},
        )
        numerical_results["neural"]["d_eff_nc"] = float(t1b_out["numerical_results"]["d_eff_nc"])
        numerical_results["neural"]["d_eff_nc_method"] = "rcvpca (T1-B)"

    # Optional model side
    if predictions is not None:
        _, yp_iub, bc_pred = predictions_to_uib(predictions)
        # yp shape (n_unit, n_image, n_bin)
        C_m = covariance_per_t_zscore(yp_iub)
        D_m, alpha_m, cv_m = compute_eigenmetrics_per_t(C_m, K=K)
        eval_mask_pred = time_window_mask(bc_pred, eval_win)
        gap = float(np.median(D_n[eval_mask_pred] - D_m[eval_mask_pred]))
        numerical_results["model"] = {
            "d_eff_t": D_m.astype(np.float64),
            "alpha_t": alpha_m.astype(np.float64),
            "cumvar_K_t": cv_m.astype(np.float64),
            "d_eff_eval_median": float(np.median(D_m[eval_mask_pred])),
            "alpha_eval_median": float(np.median(alpha_m[eval_mask_pred])),
            "cumvar_K_eval_median": float(np.median(cv_m[eval_mask_pred])),
            "d_eff_gap_neural_minus_model": gap,
        }

    methodology_neural = (
        "Per-bin z-scored covariance C(t) on PSTH (n_unit, n_image, n_bin); "
        "D_eff(t) = (Σλ)² / Σλ² (Tilbury 2025 participation-ratio convention); "
        "alpha(t) = power-law exponent fit on rank 5..min(50, N/3) range; "
        "cumvar at K=10 = Σ_{k=1}^{10} λ_k / Σλ. Eval window 60-200 ms canonical. "
        "Noise correction (method=off): raw D_eff (sample-bound). For noise-"
        "corrected D_eff = 61 (paper anchor), use Stage-3 control t1b_rcvpca."
    )
    methodology_model = (
        "Same per-bin z-scored covariance + eigenmetric extraction applied to "
        "model yp_test (993 test images)."
    )
    asymmetry_explicit = [
        "ASYMMETRIC: neural raw D_eff includes trial-noise inflation; model is "
        "deterministic (no trial noise). The abstract anchor 'D_eff = 166 raw, "
        "or 61 noise-corrected' uses Stage-3 control for the 61.",
    ]

    return {
        "axis_id": AXIS_ID,
        "area": area,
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
