"""T1-B — rcvPCA noise-corrected effective dimensionality.

⭐ **Critical**: this module is the abstract anchor source for
"D_eff = 166 raw, or 61 after cross-validated removal of trial-noise".

Algorithm (independently verified against sprint v1.6 + F1-F5 verification):

* 50 random 6/6 trial-half splits per stim (RNG_SEED=2026; F1 verification
  used same seed to reproduce D_eff_V4_nc = 61.0103).
* Per split, per bin, compute trial-averaged PSTH for half-1 and half-2 from
  raster: ``h1[t]`` and ``h2[t]``, each shape ``(n_unit, n_image)``.
* z-score per unit across images, per half: ``X1z(t)``, ``X2z(t)``.
* Cross-validated covariance: ``C_cv(t) = X1z @ X2z.T / (n_image - 1)``.
* Symmetrize: ``C_sym = 0.5 * (C_cv + C_cv.T)``.
* Eigvalsh, sort descending, clip ≥ 0.
* Participation ratio ``D_eff(t) = (Σλ)² / Σλ²``.
* Average over splits, median over eval window.

**Anchor**: D_eff_V4_nc = 61.0103 same-seed bitwise (RNG_SEED=2026,
n_split=50, eval_window_ms=[60, 200], 28 eval bins). Tolerance band
[60.8, 61.3] for floating-point rounding buffer only.

**No pre-computed shortcut**: ``evaluate_t1b`` ALWAYS computes from raster;
loading a pre-computed cache is intentionally NOT exposed (T1-B is the
abstract anchor source — must reproduce from-scratch per spec §A v2).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_raster
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    participation_ratio,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t1b"
DEFAULT_RNG_SEED = 2026  # F1 verification same-seed reproduce target
DEFAULT_N_SPLIT = 50


def _default_config() -> dict[str, Any]:
    return {
        "eval_window_ms": [60, 200],
        "area": "v4",
        "n_split": DEFAULT_N_SPLIT,
        "rng_seed": DEFAULT_RNG_SEED,
    }


def _cross_validated_d_eff_per_bin(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """Cross-validated D_eff per time bin via half-1 vs half-2 covariance.

    Parameters
    ----------
    h1, h2 : ndarray (n_unit, n_image, n_bin)

    Returns
    -------
    ndarray (n_bin,) — D_eff per bin.
    """
    n_unit, n_image, n_bin = h1.shape
    out = np.zeros(n_bin)
    for t in range(n_bin):
        x1 = h1[:, :, t]
        x2 = h2[:, :, t]
        # z-score per unit across images, per half.
        mu1 = x1.mean(axis=1, keepdims=True)
        sd1 = x1.std(axis=1, keepdims=True)
        sd1 = np.where(sd1 == 0, 1.0, sd1)
        mu2 = x2.mean(axis=1, keepdims=True)
        sd2 = x2.std(axis=1, keepdims=True)
        sd2 = np.where(sd2 == 0, 1.0, sd2)
        x1z = (x1 - mu1) / sd1
        x2z = (x2 - mu2) / sd2
        # Cross-half covariance — the noise-correction step.
        c_cv = x1z @ x2z.T / max(n_image - 1, 1)
        c_sym = 0.5 * (c_cv + c_cv.T)
        evals = np.linalg.eigvalsh(c_sym)
        evals = np.clip(np.sort(evals)[::-1], 0, None)
        out[t] = participation_ratio(evals)
    return out


def evaluate_t1b(
    cache_path: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """rcvPCA noise-corrected D_eff for one area.

    Parameters
    ----------
    cache_path : str | None
        Cache path override (forwarded to :func:`load_raster`).
    config : dict | None
        Override default config (eval_window_ms, area, n_split, rng_seed).
    seed : int | None
        If given, overrides ``config["rng_seed"]``. The F1 verification
        anchor 61.0103 is at seed=2026.
    """
    cfg = {**_default_config(), **(config or {})}
    if seed is not None:
        cfg["rng_seed"] = int(seed)
    eval_win = tuple(cfg["eval_window_ms"])
    area: Area = cfg["area"]  # type: ignore[assignment]
    n_split = int(cfg["n_split"])
    rng_seed = int(cfg["rng_seed"])

    raster_payload = load_raster(cache_path, area=area)
    raster = np.asarray(raster_payload["raster_5ms"], dtype=np.int32)  # (n_unit, n_test_trial, 60)
    trial_stim = raster_payload["trial_stim_index"]
    bin_centers_ms = raster_payload["bin_centers_ms"]

    n_unit, n_trial, n_bin = raster.shape
    unique_test_stim = np.sort(np.unique(trial_stim))
    n_stim = len(unique_test_stim)

    # Map stim_index -> list of trial indices.
    stim_to_trials: dict[int, np.ndarray] = {}
    for s in unique_test_stim:
        stim_to_trials[int(s)] = np.where(trial_stim == s)[0]

    # 50 split-half cross-validated D_eff.
    rng = np.random.default_rng(rng_seed)
    d_cv_acc = np.zeros(n_bin, dtype=np.float64)
    d_h_acc = np.zeros(n_bin, dtype=np.float64)
    n_split_used = 0

    for _ in range(n_split):
        h1 = np.zeros((n_unit, n_stim, n_bin), dtype=np.float32)
        h2 = np.zeros((n_unit, n_stim, n_bin), dtype=np.float32)
        for i, s in enumerate(unique_test_stim):
            trial_idx = stim_to_trials[int(s)]
            n_rep = len(trial_idx)
            if n_rep < 2:
                continue
            perm = rng.permutation(n_rep)
            half = n_rep // 2
            h1_idx = trial_idx[perm[:half]]
            h2_idx = trial_idx[perm[half:2 * half]]
            # Trial-mean per stim, per half. Convert spike count to firing rate
            # (Hz) by dividing by 5 ms bin width and multiplying by 1000.
            h1_sum = raster[:, h1_idx, :].mean(axis=1)
            h2_sum = raster[:, h2_idx, :].mean(axis=1)
            h1[:, i] = (h1_sum / 5.0 * 1000.0).astype(np.float32)
            h2[:, i] = (h2_sum / 5.0 * 1000.0).astype(np.float32)

        d_cv = _cross_validated_d_eff_per_bin(h1, h2)
        d_cv_acc += d_cv

        # Half-only D_eff (uncorrected reference).
        d_h = np.zeros(n_bin)
        for t in range(n_bin):
            x = h1[:, :, t]
            mu = x.mean(axis=1, keepdims=True)
            sd = x.std(axis=1, keepdims=True)
            sd = np.where(sd == 0, 1.0, sd)
            xz = (x - mu) / sd
            c = xz @ xz.T / max(n_stim - 1, 1)
            evals = np.linalg.eigvalsh(0.5 * (c + c.T))
            evals = np.clip(np.sort(evals)[::-1], 0, None)
            d_h[t] = participation_ratio(evals)
        d_h_acc += d_h
        n_split_used += 1

    d_cv_mean = d_cv_acc / max(n_split_used, 1)
    d_h_mean = d_h_acc / max(n_split_used, 1)
    eval_mask = time_window_mask(bin_centers_ms, eval_win)
    d_eff_nc = float(np.median(d_cv_mean[eval_mask]))
    d_eff_half = float(np.median(d_h_mean[eval_mask]))

    assert_no_nan_inf(d_cv_mean, "T1-B d_cv_mean")
    assert_no_nan_inf(d_h_mean, "T1-B d_h_mean")

    numerical_results = {
        "d_eff_nc": d_eff_nc,
        "d_eff_half_uncorrected": d_eff_half,
        "d_cv_per_bin": d_cv_mean,
        "d_h_per_bin": d_h_mean,
        "n_split": n_split_used,
        "rng_seed": rng_seed,
        "eval_window_ms": list(eval_win),
        "n_unit": int(n_unit),
        "n_test_stim": int(n_stim),
        "anchor": {
            "abstract_text_value": 61,
            "f1_verification_value": 61.0103,
            "f1_verification_rng_seed": 2026,
            "tolerance_same_seed_band": [60.8, 61.3],
            "documentation_cross_seed_band": [49, 73],
        },
    }
    methodology_neural = (
        "rcvPCA: 50 random 6/6 trial-half splits per stim (RNG_SEED=2026 — F1 verification "
        "anchor); per split per bin, trial-mean PSTH per half scaled to Hz; z-score per unit "
        "across images per half; cross-validated covariance C_cv = X1z @ X2z.T / (n_image-1); "
        "symmetrize; eigvalsh, clip>=0, participation ratio. Aggregate over splits (mean), "
        "median over eval-window bins."
    )
    asymmetry_explicit = [
        "Cross-validated covariance is the noise-correction technique that decomposes "
        "(signal+noise) covariance into (signal × signal) cross-half covariance, removing "
        "trial-noise contributions to D_eff.",
        "T1-B is the abstract anchor source for 'D_eff_nc=61 / 8-fold gap'.",
    ]

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": numerical_results,
        "methodology_neural": methodology_neural,
        "methodology_model": "Not applicable — T1-B is neural-only baseline.",
        "asymmetry_explicit": asymmetry_explicit,
        "null_distribution": None,
        "provenance": make_provenance(
            config_snapshot=cfg,
            extra={"axis_id": AXIS_ID, "area": area, "rng_seed": rng_seed},
        ),
    }
