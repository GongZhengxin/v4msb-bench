"""B4 — RDM trajectory length L (dual-metric: 1-Pearson canonical + crossnobis).

Per F1-F5 verification (sign-flip Option A): cross-metric canonical statistic
is **compression below null = (null_mean − L) / null_mean** ∈ [0, 1].

* 1-Pearson: computed from PSTH directly (cheap, ~10 sec).
* Crossnobis: loaded from pre-computed derived artifact (b4_crossnobis_rdm.npz).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from v4msb_bench.data.loader import Area, load_b4_crossnobis_rdm
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    compute_rdm_per_t_triu,
    psth_to_uic,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b4"


def _trajectory_length(rdm_triu: np.ndarray) -> float:
    """L = Σ_t ‖RDM(t+1) − RDM(t)‖_F (full-matrix Frobenius convention).

    Canonical sprint convention (and F1 v2 crossnobis): full symmetric
    (n_image, n_image) RDM Frobenius norm. For an upper-tri vector v of an
    n×n symmetric matrix with zero diagonal, ‖M‖_F = √2 · ‖v‖₂. We work
    with the upper-tri vector for memory efficiency and apply the √2 factor.
    """
    diffs = np.diff(rdm_triu, axis=0)
    return float(np.sqrt(2.0) * np.linalg.norm(diffs, axis=1).sum())


def _time_shuffle_null(rdm_triu: np.ndarray, n_perm: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n_bin = rdm_triu.shape[0]
    Ls = np.zeros(n_perm)
    for p in range(n_perm):
        order = rng.permutation(n_bin)
        Ls[p] = _trajectory_length(rdm_triu[order])
    return float(Ls.mean()), float(Ls.std())


def _b4_pearson_path(
    psth: xr.DataArray,
    eval_window_ms: tuple[float, float],
    n_perm: int,
    seed: int,
    cache_path: str | None = None,
) -> dict[str, Any]:
    """Compute 1-Pearson trajectory L + null on test-image slice.

    Canonical sprint convention: RDM computed on n_image=993 test stim only.
    """
    from v4msb_bench.data.loader import load_test_split
    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)
    psth_arr = psth_to_uic(psth)
    eval_mask = time_window_mask(bc, eval_window_ms)

    # Slice to NSD test images (993 of 10072) per canonical convention.
    split = load_test_split(cache_path)
    test_imgs = split["test_image_ids"]
    psth_imgs = np.asarray(psth["image"].values, dtype=np.int64)
    img_keep = np.isin(psth_imgs, test_imgs)
    psth_eval = psth_arr[:, img_keep, :][:, :, eval_mask]
    rdm_triu = compute_rdm_per_t_triu(psth_eval)
    L = _trajectory_length(rdm_triu)
    null_mean, null_std = _time_shuffle_null(rdm_triu, n_perm, seed)
    z = (L - null_mean) / max(null_std, 1e-12)
    compression = (null_mean - L) / max(null_mean, 1e-12)
    return {
        "L_pearson": float(L),
        "null_mean": float(null_mean),
        "null_std": float(null_std),
        "z_score": float(z),
        "compression_below_null": float(compression),
    }


def _b4_crossnobis_path(
    cache_path: str | None,
    area: Area,
    n_perm: int,
    seed: int,
) -> dict[str, Any]:
    """Compute crossnobis trajectory L from pre-computed RDM derived artifact."""
    payload = load_b4_crossnobis_rdm(cache_path, area=area)
    rdm_triu = payload["rdm_triu"]
    L = _trajectory_length(rdm_triu)
    null_mean, null_std = _time_shuffle_null(rdm_triu, n_perm, seed)
    z = (L - null_mean) / max(null_std, 1e-12)
    compression = (null_mean - L) / max(null_mean, 1e-12)
    return {
        "L_crossnobis": float(L),
        "null_mean": float(null_mean),
        "null_std": float(null_std),
        "z_score": float(z),
        "compression_below_null": float(compression),
    }


def evaluate_b4(
    cache_path: str | None = None,
    *,
    psth: xr.DataArray,
    area: Area,
    n_perm: int = 1000,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """B4 dual-metric: 1-Pearson canonical + crossnobis sensitivity."""
    cfg = config or {}
    eval_win = tuple(cfg.get("eval_window_ms", [60, 250]))

    pearson = _b4_pearson_path(psth, eval_win, n_perm, seed, cache_path=cache_path)
    try:
        crossnobis = _b4_crossnobis_path(cache_path, area, n_perm, seed)
    except (FileNotFoundError, ValueError) as e:
        crossnobis = {"error": str(e)}

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "pearson": pearson,
            "crossnobis": crossnobis,
        },
        "methodology_neural": (
            "1-Pearson (canonical, post-D2 path-D): per-bin upper-tri 1-Pearson "
            "RDM in image-pair space; L = Σ_t ‖RDM(t+1) − RDM(t)‖_F. "
            "Crossnobis (sensitivity): pre-computed RDM derived from raster + "
            "LedoitWolf-shrunk Sigma_hat (loaded from b4_crossnobis_rdm.npz). "
            "Cross-metric canonical statistic: compression_below_null = "
            "(null_mean − L) / null_mean ∈ [0, 1]."
        ),
        "methodology_model": (
            "Same 1-Pearson path applied to model predictions when supplied via the "
            "evaluate function caller's loop (model L not in this function's "
            "single-area scope)."
        ),
        "asymmetry_explicit": [
            "Dual-metric robustness check post-F1-F5; sign-flipped to compression "
            "framing per Option A user decision."
        ],
        "null_distribution": {"n_perm": n_perm, "seed": seed, "method": "time_shuffle"},
        "provenance": make_provenance(config_snapshot=cfg, extra={"axis_id": AXIS_ID, "area": area}),
    }
