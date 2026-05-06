"""Shared computational primitives used across all evaluation axes.

Functions are pure numpy — no joblib / sklearn / torch dependencies — to keep
the eval pipeline lightweight and reviewer-installable on minimal Python envs.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.stats import rankdata

# ---------------------------------------------------------------------------
# Time-axis helpers
# ---------------------------------------------------------------------------


def time_window_mask(bin_centers_ms: np.ndarray, window_ms: tuple[float, float]) -> np.ndarray:
    """Boolean mask over the time-bin axis for ``bc ∈ [w_lo, w_hi]`` (inclusive)."""
    lo, hi = window_ms
    return (bin_centers_ms >= lo) & (bin_centers_ms <= hi)


# ---------------------------------------------------------------------------
# Pearson correlations
# ---------------------------------------------------------------------------


def pearson_r_per_bin_unit(y: np.ndarray, yp: np.ndarray) -> np.ndarray:
    """Per-(time_bin, unit) Pearson r over the image axis.

    Parameters
    ----------
    y, yp : ndarray of shape (n_image, n_bin, n_unit)

    Returns
    -------
    ndarray of shape (n_bin, n_unit)
    """
    yc = y - y.mean(0, keepdims=True)
    yp_c = yp - yp.mean(0, keepdims=True)
    num = (yc * yp_c).sum(0)
    den = np.sqrt((yc ** 2).sum(0) * (yp_c ** 2).sum(0))
    return num / np.maximum(den, 1e-12)


def pearson_r_per_image_unit(y_eval: np.ndarray, yp_eval: np.ndarray) -> np.ndarray:
    """Per-(image, unit) Pearson r over the time-bin axis (eval window).

    Parameters
    ----------
    y_eval, yp_eval : ndarray of shape (n_image, n_eval_bin, n_unit)

    Returns
    -------
    ndarray of shape (n_image, n_unit)
    """
    yc = y_eval - y_eval.mean(1, keepdims=True)
    yp_c = yp_eval - yp_eval.mean(1, keepdims=True)
    num = (yc * yp_c).sum(1)
    den = np.sqrt((yc ** 2).sum(1) * (yp_c ** 2).sum(1))
    return num / np.maximum(den, 1e-12)


# ---------------------------------------------------------------------------
# Noise correction (B1)
# ---------------------------------------------------------------------------


def noise_correct_clip(r_obs: np.ndarray, rel: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Noise-corrected Pearson r: ``clip(r_obs / sqrt(rel), 0, 1)``."""
    sqrt_rel = np.sqrt(np.maximum(rel, eps))
    return np.clip(r_obs / sqrt_rel, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Eigenspectrum / dimensionality (B3)
# ---------------------------------------------------------------------------


def covariance_per_t_zscore(psth: np.ndarray) -> np.ndarray:
    """Per-bin z-scored covariance.

    Parameters
    ----------
    psth : ndarray of shape (n_unit, n_image, n_bin)

    Returns
    -------
    ndarray of shape (n_bin, n_unit, n_unit), float32
    """
    n_unit, n_image, n_bin = psth.shape
    out = np.zeros((n_bin, n_unit, n_unit), dtype=np.float32)
    for t in range(n_bin):
        x = psth[:, :, t]  # (n_unit, n_image)
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        sd[sd == 0] = 1.0
        x_z = (x - mu) / sd
        out[t] = x_z @ x_z.T / max(n_image - 1, 1)
    return out


def participation_ratio(eigvals: np.ndarray) -> float:
    """D_eff = (Σλ)² / Σλ²."""
    s1 = float(eigvals.sum())
    s2 = float((eigvals ** 2).sum())
    return float((s1 * s1) / max(s2, 1e-12))


def power_law_alpha(eigvals: np.ndarray, rank_min: int = 5, rank_max: int = 50) -> float:
    """Slope of log-eigvals vs log-rank in [rank_min, rank_max]."""
    n = np.arange(1, len(eigvals) + 1)
    mask = (n >= rank_min) & (n <= min(rank_max, len(eigvals)))
    if mask.sum() < 5:
        return float("nan")
    log_n = np.log(n[mask])
    log_lam = np.log(np.clip(eigvals[mask], 1e-12, None))
    coef, *_ = np.linalg.lstsq(np.vstack([np.ones_like(log_n), log_n]).T, log_lam, rcond=None)
    return float(-coef[1])


def cumulative_var_at_K(eigvals: np.ndarray, K: int = 10) -> float:
    return float(eigvals[:K].sum() / max(eigvals.sum(), 1e-12))


def compute_eigenmetrics_per_t(C: np.ndarray, K: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-time-bin (D_eff, alpha, cumvar_K) from covariance series.

    Parameters
    ----------
    C : ndarray (n_bin, N, N)
    K : int

    Returns
    -------
    (D_eff, alpha, cumvar_K) — each shape (n_bin,)
    """
    n_bin = C.shape[0]
    D_eff = np.zeros(n_bin)
    alpha = np.zeros(n_bin)
    cv = np.zeros(n_bin)
    for t in range(n_bin):
        evals = np.linalg.eigvalsh(0.5 * (C[t] + C[t].T))
        evals = np.clip(np.sort(evals)[::-1], 0, None)
        D_eff[t] = participation_ratio(evals)
        alpha[t] = power_law_alpha(evals)
        cv[t] = cumulative_var_at_K(evals, K=K)
    return D_eff, alpha, cv


# ---------------------------------------------------------------------------
# RDM + cross-area RSA (B5)
# ---------------------------------------------------------------------------


def compute_rdm_per_t_triu(psth: np.ndarray) -> np.ndarray:
    """Per-bin upper-triangle 1-Pearson RDM in image-pair space.

    Parameters
    ----------
    psth : ndarray (n_unit, n_image, n_bin)

    Returns
    -------
    ndarray (n_bin, n_pair) where ``n_pair = n_image * (n_image-1) / 2``.
    """
    n_unit, n_image, n_bin = psth.shape
    n_pair = n_image * (n_image - 1) // 2
    triu_i, triu_j = np.triu_indices(n_image, k=1)
    out = np.zeros((n_bin, n_pair), dtype=np.float32)
    for t in range(n_bin):
        x = psth[:, :, t].T  # (n_image, n_unit)
        x_centered = x - x.mean(axis=1, keepdims=True)
        x_norm = np.linalg.norm(x_centered, axis=1, keepdims=True)
        x_norm[x_norm == 0] = 1.0
        x_z = x_centered / x_norm
        sim = x_z @ x_z.T  # Pearson r between image pairs
        rdm_full = 1.0 - sim
        out[t] = rdm_full[triu_i, triu_j].astype(np.float32)
    return out


def cross_area_rsa_matrix(rdm_v4: np.ndarray, rdm_msb: np.ndarray) -> np.ndarray:
    """Spearman ρ(RDM_V4(t1), RDM_MSB(t2)) — full (n_bin, n_bin) matrix."""
    n_bin = rdm_v4.shape[0]
    rank_v4 = np.zeros_like(rdm_v4, dtype=np.float64)
    rank_msb = np.zeros_like(rdm_msb, dtype=np.float64)
    for t in range(n_bin):
        rank_v4[t] = rankdata(rdm_v4[t])
        rank_msb[t] = rankdata(rdm_msb[t])
    rank_v4 -= rank_v4.mean(axis=1, keepdims=True)
    rank_msb -= rank_msb.mean(axis=1, keepdims=True)
    n_v4 = np.linalg.norm(rank_v4, axis=1, keepdims=True)
    n_msb = np.linalg.norm(rank_msb, axis=1, keepdims=True)
    n_v4[n_v4 == 0] = 1.0
    n_msb[n_msb == 0] = 1.0
    return ((rank_v4 / n_v4) @ (rank_msb / n_msb).T).astype(np.float32)


def asymmetry_index(
    M: np.ndarray,
    bin_centers_ms: np.ndarray,
    eval_window_ms: tuple[float, float],
    threshold_ms: float = 10.0,
) -> tuple[float, float, float]:
    """AI = (mean upper - mean lower) / (mean upper + mean lower); positive = V4 leads MSB."""
    mask = time_window_mask(bin_centers_ms, eval_window_ms)
    idx = np.where(mask)[0]
    bc_eval = bin_centers_ms[mask]
    Msub = M[np.ix_(idx, idx)]
    n = len(bc_eval)
    Tv4 = bc_eval[:, None].repeat(n, axis=1)
    Tmsb = bc_eval[None, :].repeat(n, axis=0)
    upper = (Tmsb - Tv4) > threshold_ms
    lower = (Tv4 - Tmsb) > threshold_ms
    mu = float(Msub[upper].mean()) if upper.any() else 0.0
    ml = float(Msub[lower].mean()) if lower.any() else 0.0
    denom = abs(mu) + abs(ml)
    ai = (mu - ml) / max(denom, 1e-12)
    return float(ai), mu, ml


def ridge_sharpness(
    M: np.ndarray,
    bin_centers_ms: np.ndarray,
    eval_window_ms: tuple[float, float],
    max_d_ms: float = 60.0,
) -> tuple[float, float, float]:
    """Returns (on_diag_mean, forward_ridge_strength, forward_ridge_d_ms)."""
    mask = time_window_mask(bin_centers_ms, eval_window_ms)
    idx = np.where(mask)[0]
    bc_eval = bin_centers_ms[mask]
    Msub = M[np.ix_(idx, idx)]
    n = len(bc_eval)
    bin_step = float(bin_centers_ms[1] - bin_centers_ms[0])
    on_diag = float(np.mean([Msub[i, i] for i in range(n)]))
    best_strength = -np.inf
    best_d = 0.0
    for d_bin in range(1, min(int(max_d_ms / bin_step) + 1, n)):
        diag_vals = np.array([Msub[i, i + d_bin] for i in range(n - d_bin)])
        if diag_vals.size == 0:
            continue
        s = float(diag_vals.mean())
        if s > best_strength:
            best_strength = s
            best_d = float(d_bin * bin_step)
    return on_diag, float(best_strength), best_d


def leading_time_index(
    M: np.ndarray,
    bin_centers_ms: np.ndarray,
    eval_window_ms: tuple[float, float],
    lag_range_ms: tuple[float, float] = (-80.0, 80.0),
) -> tuple[float, np.ndarray, np.ndarray]:
    """d* = argmax_d ⟨M[t, t+d]⟩ over eval window."""
    mask = time_window_mask(bin_centers_ms, eval_window_ms)
    idx = np.where(mask)[0]
    bc_eval = bin_centers_ms[mask]
    Msub = M[np.ix_(idx, idx)]
    n_eval = len(bc_eval)
    bin_step = float(bin_centers_ms[1] - bin_centers_ms[0])
    lo_bin = int(np.floor(lag_range_ms[0] / bin_step))
    hi_bin = int(np.ceil(lag_range_ms[1] / bin_step))
    lag_bins = np.arange(lo_bin, hi_bin + 1)
    lag_curve = np.zeros(len(lag_bins), dtype=np.float64)
    for k, d in enumerate(lag_bins):
        diag = []
        for i in range(n_eval):
            j = i + int(d)
            if 0 <= j < n_eval:
                diag.append(Msub[i, j])
        if diag:
            lag_curve[k] = float(np.clip(np.array(diag), 0, None).mean())
    d_star_ms = float(lag_bins[np.argmax(lag_curve)] * bin_step)
    return d_star_ms, lag_curve, lag_bins.astype(float) * bin_step


# ---------------------------------------------------------------------------
# Within-area population covariance (B7)
# ---------------------------------------------------------------------------


def population_covariance_per_t(psth: np.ndarray) -> np.ndarray:
    """Same as covariance_per_t_zscore but kept distinct for B7 narrative."""
    return covariance_per_t_zscore(psth)


def rv_coefficient(C1: np.ndarray, C2: np.ndarray) -> float:
    """RV(C1, C2) = trace(C1·C2) / sqrt(trace(C1²)·trace(C2²))."""
    num = float(np.trace(C1 @ C2))
    den = float(np.sqrt(np.trace(C1 @ C1) * np.trace(C2 @ C2)))
    return num / max(den, 1e-12)


def topk_subspace_alignment(C1: np.ndarray, C2: np.ndarray, k: int = 10) -> float:
    """Grassmann similarity between top-k eigenvectors of two PSD matrices."""
    _, V1 = np.linalg.eigh(0.5 * (C1 + C1.T))
    _, V2 = np.linalg.eigh(0.5 * (C2 + C2.T))
    V1k = V1[:, -k:]
    V2k = V2[:, -k:]
    return float(np.linalg.norm(V1k.T @ V2k, "fro") ** 2 / k)


# ---------------------------------------------------------------------------
# Phase reordering (B2)
# ---------------------------------------------------------------------------


def jaccard_top_k(rate_a: np.ndarray, rate_b: np.ndarray, top_k: int = 50) -> np.ndarray:
    """Per-unit Jaccard distance between top-K image sets of two rate arrays.

    Parameters
    ----------
    rate_a, rate_b : ndarray (n_unit, n_image)

    Returns
    -------
    ndarray (n_unit,)
    """
    n_unit = rate_a.shape[0]
    out = np.zeros(n_unit, dtype=np.float32)
    n_image = rate_a.shape[1]
    k = min(top_k, n_image)
    for u in range(n_unit):
        ta = np.argpartition(rate_a[u], -k)[-k:]
        tb = np.argpartition(rate_b[u], -k)[-k:]
        intersect = np.intersect1d(ta, tb).size
        union = np.union1d(ta, tb).size
        out[u] = 1.0 - intersect / max(union, 1)
    return out


def selectivity_drift_observed(
    psth: np.ndarray,
    bin_centers_ms: np.ndarray,
    early_window_ms: tuple[float, float],
    late_window_ms: tuple[float, float],
    top_k: int = 50,
) -> np.ndarray:
    """Per-unit Jaccard distance between early-mean and late-mean top-K image sets.

    Parameters
    ----------
    psth : ndarray (n_unit, n_image, n_bin)
    """
    early = time_window_mask(bin_centers_ms, early_window_ms)
    late = time_window_mask(bin_centers_ms, late_window_ms)
    early_mean = psth[:, :, early].mean(axis=2)
    late_mean = psth[:, :, late].mean(axis=2)
    return jaccard_top_k(early_mean, late_mean, top_k=top_k)


def normalize_drift_clipped(d_obs: np.ndarray, d_floor: np.ndarray) -> np.ndarray:
    return np.clip((d_obs - d_floor) / np.maximum(1.0 - d_floor, 1e-6), 0.0, 1.0)


def normalize_drift_unclipped(d_obs: np.ndarray, d_floor: np.ndarray) -> np.ndarray:
    return (d_obs - d_floor) / np.maximum(1.0 - d_floor, 1e-6)


# ---------------------------------------------------------------------------
# Schema enforcement helper
# ---------------------------------------------------------------------------


def assert_no_nan_inf(arr: np.ndarray, name: str) -> None:
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"{name} contains {n_bad} NaN/Inf values; halt to escalate.")


# ---------------------------------------------------------------------------
# DataArray helpers
# ---------------------------------------------------------------------------


def psth_to_uic(psth: xr.DataArray) -> np.ndarray:
    """Convert PSTH DataArray to ndarray (n_unit, n_image, n_bin)."""
    if psth.dims == ("unit", "image", "time_bin"):
        return np.asarray(psth.values, dtype=np.float32)
    return np.asarray(psth.transpose("unit", "image", "time_bin").values, dtype=np.float32)


def predictions_to_iub_y_yp(predictions: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (y_test, yp_test, bin_centers_ms) from a load_model_predictions dict.

    Returns y_test, yp_test as (n_image, n_bin, n_unit) — the on-disk layout.
    """
    y = predictions["y_test"]
    yp = predictions["yp_test"]
    if isinstance(y, xr.DataArray):
        y_arr = np.asarray(y.transpose("image", "time_bin", "unit").values, dtype=np.float32)
        yp_arr = np.asarray(yp.transpose("image", "time_bin", "unit").values, dtype=np.float32)
        bc = np.asarray(y["time_bin"].values, dtype=np.float64)
    else:
        y_arr = np.asarray(y, dtype=np.float32)
        yp_arr = np.asarray(yp, dtype=np.float32)
        bc = np.asarray(predictions["bin_centers_ms"], dtype=np.float64)
    return y_arr, yp_arr, bc


def predictions_to_uib(predictions: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same as predictions_to_iub_y_yp but transposed to (n_unit, n_image, n_bin)."""
    y_iub, yp_iub, bc = predictions_to_iub_y_yp(predictions)
    return (
        np.transpose(y_iub, (2, 0, 1)),
        np.transpose(yp_iub, (2, 0, 1)),
        bc,
    )
