"""T1-A — random-feature ridge readout architectural ceiling on D_eff.

Anchor: D_eff_random_test = 215 (sprint v1.6 T1-A control2; alpha=100, n_features=10000).
Implementation: random Gaussian features → ridge regression → fit-set covariance →
eigvalsh → participation ratio.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_psth, load_test_split
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    covariance_per_t_zscore,
    participation_ratio,
    psth_to_uic,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t1a"


def _default_config() -> dict[str, Any]:
    return {
        "n_features": 10000,
        "K_readout": 32,
        "alpha": 100.0,
        "rng_seed": 42,
        "eval_window_ms": [60, 200],
        "area": "v4",
    }


def evaluate_t1a(
    cache_path: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Random-feature ceiling D_eff (~215 anchor)."""
    cfg = {**_default_config(), **(config or {})}
    if seed is not None:
        cfg["rng_seed"] = int(seed)
    rng = np.random.default_rng(int(cfg["rng_seed"]))
    n_features = int(cfg["n_features"])
    alpha = float(cfg["alpha"])
    eval_win = tuple(cfg["eval_window_ms"])
    area: Area = cfg["area"]

    psth = load_psth(cache_path, area=area)
    psth_arr = psth_to_uic(psth)  # (n_unit, n_image, n_bin)
    n_unit, n_image, n_bin = psth_arr.shape
    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)

    # Use NSD test images only (paper convention).
    split = load_test_split(cache_path)
    test_imgs = split["test_image_ids"]
    psth_imgs = np.asarray(psth["image"].values, dtype=np.int64)
    keep = np.isin(psth_imgs, test_imgs)
    psth_test = psth_arr[:, keep, :]
    n_test = psth_test.shape[1]

    # Random Gaussian features: F shape (n_test, n_features). For each time bin,
    # ridge-regress unit responses onto F: w = (F.T F + alpha I)^{-1} F.T y.
    F = rng.standard_normal((n_test, n_features)).astype(np.float32) / np.sqrt(n_features)
    eval_mask = time_window_mask(bc, eval_win)
    eval_idx = np.where(eval_mask)[0]

    # For efficiency: precompute (F.T F + alpha I)^{-1} F.T once.
    FtF = F.T @ F
    Areg = FtF + alpha * np.eye(n_features, dtype=np.float32)
    Ftproj = np.linalg.solve(Areg, F.T)  # (n_features, n_test)

    # Per bin: y_bin (n_unit, n_test); w = Ftproj @ y.T (n_features, n_unit);
    # yhat = F @ w (n_test, n_unit). Then compute D_eff on yhat as (image, unit).
    d_eff_per_bin = np.zeros(n_bin)
    for t in range(n_bin):
        y = psth_test[:, :, t].T  # (n_test, n_unit)
        w = Ftproj @ y  # (n_features, n_unit)
        yhat = F @ w  # (n_test, n_unit)
        # Z-score per unit across images.
        mu = yhat.mean(axis=0, keepdims=True)
        sd = yhat.std(axis=0, keepdims=True)
        sd = np.where(sd == 0, 1.0, sd)
        yz = (yhat - mu) / sd
        cov = yz.T @ yz / max(n_test - 1, 1)
        evals = np.linalg.eigvalsh(0.5 * (cov + cov.T))
        evals = np.clip(np.sort(evals)[::-1], 0, None)
        d_eff_per_bin[t] = participation_ratio(evals)
    assert_no_nan_inf(d_eff_per_bin, "T1-A d_eff_per_bin")

    d_eff_random_test = float(np.median(d_eff_per_bin[eval_mask]))

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "d_eff_random_test": d_eff_random_test,
            "d_eff_random_per_bin": d_eff_per_bin,
            "n_features": n_features,
            "alpha": alpha,
            "rng_seed": int(cfg["rng_seed"]),
            "eval_window_ms": list(eval_win),
            "anchor": {"sprint_v16_anchor": 214.91, "interpretation": "architectural ceiling"},
        },
        "methodology_neural": (
            f"Random Gaussian features F (n_test, {n_features}); ridge regression "
            f"alpha={alpha}; per bin: yhat = F (F.T F + alpha I)^-1 F.T y; "
            f"D_eff(yhat) via z-scored covariance + participation ratio. "
            "Median over eval-window bins."
        ),
        "methodology_model": "Not applicable — T1-A is architectural-ceiling control.",
        "asymmetry_explicit": [
            "T1-A bounds how high D_eff can climb from the readout pipeline alone "
            "(frozen random features + ridge), benchmarking model D_eff against "
            "the architectural ceiling rather than the neural floor.",
        ],
        "null_distribution": None,
        "provenance": make_provenance(config_snapshot=cfg, extra={"axis_id": AXIS_ID}),
    }
