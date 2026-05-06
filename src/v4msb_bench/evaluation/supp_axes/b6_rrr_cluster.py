"""B6 — RRR cross-area + cluster identity (3 lenses).

Per F1-F5 verification, B6 has 4 anchor numbers across 3 lenses:
* Lens 1 — rank-95 = 67 (RRR rank to capture 95% of variance in V4→MSB
  Ridge predictions; 50/50 image split, alpha=1000, seed=42)
* Lens 2 — D_comm = 1 (communication subspace dimensionality)
* Lens 3b — nc_R² model rows = 0.39-0.44 across 4 models (5-fold CV,
  alpha=1000, median per-unit r2 normalized by reliability² for the
  target population)
* Lens 3c — top-K cluster pattern overlap of per-cluster z-scores.
  Anchors per paper §M.8 (sprint v1.8.3 cluster_pattern):
    MSB recipient (V4-cluster sender → MSB receiver z-pattern):
      top-1 = 1.00 / 1.00 / 1.00 / 1.00 (M1/M2/M3/M4)
      top-2 = 1.00 / 1.00 / 1.00 / 1.00
    V4 sender (MSB-cluster sender → V4 receiver z-pattern):
      top-1 = 0.00 / 0.00 / 0.00 / 0.00 (sender asymmetry)
      top-2 = 0.00 / 0.00 / 0.00 / 0.50 (M4 asymmetric)

The lens-1 and lens-3b implementations match sprint v18 / v18.2 conventions
(see scripts/sprint_v18/t1.8_b6_rrr.py and
scripts/sprint_v18_2/t1.8.2_b6_rrr_cluster_alignment.py). Lens 3c ports the
v1.8.2 RRR + cluster-shuffle null pipeline (per-cluster z-score) followed by
v1.8.3 top-K argsort overlap.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from v4msb_bench.data.loader import (
    Area,
    load_cluster_membership,
    load_model_predictions,
    load_psth,
    load_reliability_mask,
)
from v4msb_bench.evaluation._common import (
    psth_to_uic,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b6"

# v1.8.2 cluster-pattern phase window: combined V4→MSB
CLUSTER_PATTERN_PHASE_MS: tuple[float, float] = (60.0, 195.0)
# v1.8.2 RRR config (cluster-pattern lens 3c)
CLUSTER_RRR_RANKS: list[int] = list(range(1, 31))
CLUSTER_RRR_ALPHAS: list[float] = [0.1, 1.0, 10.0, 100.0, 1000.0]
CLUSTER_RRR_N_FOLDS: int = 5
CLUSTER_NULL_N_PERM: int = 1000
CLUSTER_RRR_SEED: int = 1234  # matches sprint v1.8.2 RNG_SEED
CLUSTER_TOP_K: tuple[int, ...] = (1, 2, 3, 5)


def _phase_mean(psth_arr: np.ndarray, bc: np.ndarray, eval_window_ms: tuple[float, float]) -> np.ndarray:
    mask = time_window_mask(bc, eval_window_ms)
    return psth_arr[:, :, mask].mean(axis=2).T  # (n_image, n_unit)


def _rank_95(
    v4_pm: np.ndarray,
    msb_pm: np.ndarray,
    *,
    alpha: float = 1000.0,
    seed: int = 42,
    max_rank: int = 200,
) -> int:
    """Lens 1 — RRR rank that captures 95% of variance in V4→MSB Ridge predictions.

    Algorithm (matching sprint v18 RRR convention):
      1. 50/50 image train/test split (seeded permutation).
      2. Ridge.fit(v4_pm[tr], msb_pm[tr]) with alpha=1000.
      3. SVD on test-set predictions (mean-centered).
      4. cum = cumsum(s²) / sum(s²); rank95 = first rank where cum >= 0.95.

    Anchor: 67 (band [57, 77]).
    """
    n = v4_pm.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    tr, te = perm[:half], perm[half:]
    ridge = Ridge(alpha=alpha, fit_intercept=True).fit(v4_pm[tr], msb_pm[tr])
    Y_pred = ridge.predict(v4_pm[te])
    Y_pred_c = Y_pred - Y_pred.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Y_pred_c, compute_uv=False)
    s2 = s ** 2
    cum = np.cumsum(s2) / max(s2.sum(), 1e-12)
    rank = int(np.searchsorted(cum, 0.95) + 1)
    return min(rank, max_rank)


def _d_comm(v4_pm: np.ndarray, msb_pm: np.ndarray) -> int:
    """Lens 2 — communication subspace dimensionality (rank 1 anchor)."""
    M = v4_pm.T @ msb_pm
    s = np.linalg.svd(M, compute_uv=False)
    if s.size == 0:
        return 0
    norm = s[0]
    threshold = 0.5 * norm
    return int((s >= threshold).sum())


def _nc_r_squared(
    X: np.ndarray,
    Y: np.ndarray,
    r_full_target: np.ndarray,
    *,
    alpha: float = 1000.0,
    n_folds: int = 5,
    seed: int = 42,
) -> float:
    """Lens 3b — noise-ceiling-corrected R² via 5-fold CV ridge regression.

    Algorithm (matching sprint v18.2 ``rrr_cv_per_rank`` at rank=full):
      1. 5-fold CV: ``np.random.default_rng(seed).permutation(n)`` then
         ``np.array_split(perm, n_folds)``.
      2. Per fold: standardize X by training-set moments; Ridge.fit with
         alpha=1000; predict on held-out fold.
      3. Per-unit r2 = 1 - ss_res / ss_tot (ss_tot computed against the
         training mean of Y, matching the canonical RRR convention).
      4. nc_R² per fold = median over units of ``r2 / r_full²``
         (r_full clipped at sqrt(1e-3) to avoid divide-by-zero).
      5. Average nc_R² across folds.

    Anchor: 0.39-0.44 across 4 models (band [0.35, 0.48]).
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    r_full_sq = np.maximum(r_full_target ** 2, 1e-3)
    nc_per_fold = []
    for te_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = np.where(tr_mask)[0]
        X_tr = X[tr_idx]
        X_te = X[te_idx]
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        X_tr_n = (X_tr - mu) / sd
        X_te_n = (X_te - mu) / sd
        ridge = Ridge(alpha=alpha, fit_intercept=True).fit(X_tr_n, Y[tr_idx])
        Y_pred = ridge.predict(X_te_n)
        ss_res = ((Y[te_idx] - Y_pred) ** 2).sum(axis=0)
        Y_tr_mu = Y[tr_idx].mean(axis=0, keepdims=True)
        ss_tot = ((Y[te_idx] - Y_tr_mu) ** 2).sum(axis=0)
        ss_tot = np.where(ss_tot == 0, 1e-12, ss_tot)
        r2_pu = 1 - ss_res / ss_tot
        nc_per_fold.append(float(np.median(r2_pu / r_full_sq)))
    return float(np.mean(nc_per_fold))


# ---------------------------------------------------------------------------
# Lens 3c helpers — ported from sprint v1.8.2 ``t1.8.2_b6_rrr_cluster_alignment``
# ---------------------------------------------------------------------------


def _standardize(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (X_train - mu) / sd, (X_test - mu) / sd


def _rrr_fit_one_fold(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    ranks: list[int],
    alphas: list[float],
    r_full_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-fold rank scan with α tuning + nc_R² normalization.

    Returns r2_per_rank, nc_r2_per_rank, best_alpha_per_rank (each (n_rank,)).
    Mirrors v1.8.2 ``rrr_fit_one_fold``.
    """
    n_x = X_tr.shape[1]
    Y_tr_mu = Y_tr.mean(axis=0, keepdims=True)
    Y_tr_c = Y_tr - Y_tr_mu
    Y_te_c = Y_te - Y_tr_mu
    Y_te_var = (Y_te_c ** 2).sum(axis=0)
    Y_te_var[Y_te_var == 0] = 1e-12

    X_tr_n, X_te_n = _standardize(X_tr, X_te)
    XtX = X_tr_n.T @ X_tr_n
    XtY = X_tr_n.T @ Y_tr_c

    n_rank = len(ranks)
    n_alpha = len(alphas)
    r2_arr = np.zeros((n_rank, n_alpha), dtype=np.float64)
    nc_arr = np.zeros((n_rank, n_alpha), dtype=np.float64)
    r_full_sq = np.maximum(r_full_target ** 2, 1e-3)

    for ai, alpha in enumerate(alphas):
        A = XtX + alpha * np.eye(n_x, dtype=XtX.dtype)
        try:
            beta_full = np.linalg.solve(A, XtY)
        except np.linalg.LinAlgError:
            r2_arr[:, ai] = -np.inf
            nc_arr[:, ai] = -np.inf
            continue
        Y_pred_tr = X_tr_n @ beta_full
        try:
            _, S, Vt = np.linalg.svd(Y_pred_tr, full_matrices=False)
        except np.linalg.LinAlgError:
            r2_arr[:, ai] = -np.inf
            nc_arr[:, ai] = -np.inf
            continue
        for ri, rk in enumerate(ranks):
            rk_eff = min(rk, len(S))
            P_rk = Vt[:rk_eff].T @ Vt[:rk_eff]
            beta_rk = beta_full @ P_rk
            Y_pred_te = X_te_n @ beta_rk
            ss_res = ((Y_te_c - Y_pred_te) ** 2).sum(axis=0)
            r2_pu = 1 - ss_res / Y_te_var
            r2_arr[ri, ai] = float(np.median(r2_pu))
            nc_arr[ri, ai] = float(np.median(r2_pu / r_full_sq))

    best_a_idx = r2_arr.argmax(axis=1)
    r2_per_rank = r2_arr[np.arange(n_rank), best_a_idx]
    nc_per_rank = nc_arr[np.arange(n_rank), best_a_idx]
    best_alpha = np.array(alphas)[best_a_idx]
    return r2_per_rank, nc_per_rank, best_alpha


def _rrr_cv_per_rank(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    ranks: list[int],
    alphas: list[float],
    r_full_target: np.ndarray,
    n_folds: int = 5,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """5-fold CV, average R²/nc_R² per rank. Mirrors v1.8.2 ``rrr_cv_per_rank``."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    r2_acc = np.zeros((n_folds, len(ranks)))
    nc_acc = np.zeros((n_folds, len(ranks)))
    a_acc = np.zeros((n_folds, len(ranks)))
    for fi, te_idx in enumerate(folds):
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = np.where(tr_mask)[0]
        r2, nc, alphas_per_rk = _rrr_fit_one_fold(
            X[tr_idx], Y[tr_idx], X[te_idx], Y[te_idx], ranks, alphas, r_full_target
        )
        r2_acc[fi] = r2
        nc_acc[fi] = nc
        a_acc[fi] = alphas_per_rk
    return r2_acc.mean(axis=0), nc_acc.mean(axis=0), np.median(a_acc, axis=0)


def _find_opt_rank(curve: np.ndarray, ranks: list[int], frac: float = 0.95) -> int:
    """Smallest rank reaching ≥frac × max(curve). Mirrors v1.8.2 ``find_opt_rank``."""
    if curve.max() <= 0:
        return ranks[-1]
    thr = frac * curve.max()
    for i, r in enumerate(ranks):
        if curve[i] >= thr:
            return r
    return ranks[-1]


def _fit_full_data_rrr_get_W(
    X: np.ndarray, Y: np.ndarray, *, alpha: float, target_rank: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit RRR on all data, SVD-truncate to rank, return W_x, W_y.

    Following Semedo / sub_task_3c: SVD on Y_pred (train).
    Mirrors v1.8.2 ``fit_full_data_rrr_get_W`` (returns W_x, W_y only).
    """
    Y_mu = Y.mean(axis=0, keepdims=True)
    Y_c = Y - Y_mu
    X_n, _ = _standardize(X, X)
    XtX = X_n.T @ X_n
    XtY = X_n.T @ Y_c
    A = XtX + alpha * np.eye(X.shape[1], dtype=XtX.dtype)
    beta_full = np.linalg.solve(A, XtY)
    Y_pred = X_n @ beta_full
    _, S_p, Vt_p = np.linalg.svd(Y_pred, full_matrices=False)
    rk_eff = min(target_rank, len(S_p))
    Vk = Vt_p[:rk_eff].T
    P = Vk @ Vk.T
    beta_rk = beta_full @ P
    Ub, _, Vbt = np.linalg.svd(beta_rk, full_matrices=False)
    W_x = Ub[:, :rk_eff].astype(np.float64)
    W_y = Vbt[:rk_eff].T.astype(np.float64)
    return W_x, W_y


def _build_cluster_modes(
    cluster_id: np.ndarray, active_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-cluster L2-normalized indicator over the ACTIVE subset.

    Mirrors v1.8.2 ``build_cluster_modes``. Returns
    ``(modes (n_cluster, n_active), uniq, cluster_id_active (n_active,))``.
    """
    cluster_id_active = cluster_id[active_idx]
    uniq = np.array(sorted([c for c in np.unique(cluster_id_active) if c >= 0]))
    n_active = len(active_idx)
    modes = np.zeros((len(uniq), n_active), dtype=np.float64)
    for i, c in enumerate(uniq):
        ind = (cluster_id_active == c).astype(np.float64)
        n = ind.sum()
        if n > 0:
            modes[i] = ind / np.sqrt(n)
    return modes, uniq, cluster_id_active


def _alignment_modes_to_W(modes: np.ndarray, W_active: np.ndarray) -> np.ndarray:
    """For each cluster mode (row), max |cosine| across columns of W_active.

    Mirrors v1.8.2 ``alignment_modes_to_W``.
    """
    if W_active.shape[1] == 0:
        return np.zeros(modes.shape[0])
    W_norm = W_active / (np.linalg.norm(W_active, axis=0, keepdims=True) + 1e-12)
    cos = modes @ W_norm
    return np.abs(cos).max(axis=1)


def _cluster_shuffle_null(
    obs_align: np.ndarray,
    cluster_id_active: np.ndarray,
    W_active: np.ndarray,
    *,
    n_perm: int = 1000,
    seed: int = 1234,
) -> np.ndarray:
    """Shuffle cluster IDs over active units, recompute per-cluster alignment,
    return per-cluster z-score of obs vs null.

    Mirrors v1.8.2 ``cluster_shuffle_null``: returns ``z`` array only
    (null distribution itself not retained for downstream lens 3c overlap).
    """
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted([c for c in np.unique(cluster_id_active) if c >= 0]))
    n_clu = len(uniq)
    if W_active.shape[1] == 0:
        return np.zeros(n_clu)
    W_norm = W_active / (np.linalg.norm(W_active, axis=0, keepdims=True) + 1e-12)
    null = np.zeros((n_clu, n_perm), dtype=np.float64)
    n_active = len(cluster_id_active)
    for p in range(n_perm):
        shuf = cluster_id_active.copy()
        rng.shuffle(shuf)
        mode_p = np.zeros((n_clu, n_active), dtype=np.float64)
        for i, c in enumerate(uniq):
            ind = (shuf == c).astype(np.float64)
            n = ind.sum()
            if n > 0:
                mode_p[i] = ind / np.sqrt(n)
        cos = mode_p @ W_norm
        null[:, p] = np.abs(cos).max(axis=1)
    null_mean = null.mean(axis=1)
    null_std = null.std(axis=1) + 1e-12
    return (obs_align - null_mean) / null_std


def _per_cluster_z_for_W(
    W: np.ndarray,
    cluster_id_full: np.ndarray,
    active_idx: np.ndarray,
    *,
    n_perm: int = 1000,
    seed: int = 1234,
) -> np.ndarray:
    """Per-cluster z-score for one W matrix (n_unit_total, k).

    Filters to active units, builds cluster modes, computes alignment, then
    cluster-shuffle null × n_perm. Returns z (n_cluster,).
    """
    W_active = W[active_idx]
    modes, _, cid_active = _build_cluster_modes(cluster_id_full, active_idx)
    obs = _alignment_modes_to_W(modes, W_active)
    return _cluster_shuffle_null(obs, cid_active, W_active, n_perm=n_perm, seed=seed)


def _topk_overlap(z_a: np.ndarray, z_b: np.ndarray, k: int) -> float:
    """Sprint v1.8.3 top-K overlap on per-cluster z-scores.

    Algorithm (mirrors ``topk_overlap`` in t1.8.3_b6_cluster_pattern.py):
      top_a = argsort(z_a)[::-1][:k]
      top_b = argsort(z_b)[::-1][:k]
      overlap = |top_a ∩ top_b| / k_eff   where k_eff = min(k, n_cluster)
    """
    n = z_a.shape[0]
    k_eff = min(k, n)
    top_a = set(np.argsort(z_a)[::-1][:k_eff].tolist())
    top_b = set(np.argsort(z_b)[::-1][:k_eff].tolist())
    return len(top_a & top_b) / float(k_eff)


def _topk_cluster_overlap(
    z_neural: np.ndarray,
    z_model: np.ndarray,
    *,
    top_k: int = 1,
) -> float:
    """Lens 3c — top-K overlap of cluster-aligned z-scores (sprint v1.8.3).

    Inputs are 1-D per-cluster z-score arrays of equal length (one z per
    cluster on a given side). Returns the fraction of cluster identities
    that appear in both the top-K of the neural pattern and the top-K of
    the model pattern.
    """
    return _topk_overlap(z_neural, z_model, top_k)


# ---------------------------------------------------------------------------
# Reliability + b6 driver
# ---------------------------------------------------------------------------


def _load_msb_reliability(cache_path: str | None) -> np.ndarray | None:
    """Load reliability r_full for the active 428 MSB units (positionally aligned to PSTH)."""
    try:
        rel = load_reliability_mask(
            cache_path=cache_path, area="msb", threshold=0.16, use="noise_ceiling"
        )
        return np.asarray(rel.values, dtype=np.float64)
    except Exception:
        return None


def _load_v4_reliability(cache_path: str | None) -> np.ndarray | None:
    try:
        rel = load_reliability_mask(
            cache_path=cache_path, area="v4", threshold=0.16, use="noise_ceiling"
        )
        return np.asarray(rel.values, dtype=np.float64)
    except Exception:
        return None


def _compute_lens3c_z(
    v4_pm: np.ndarray,
    msb_pm: np.ndarray,
    *,
    r_full_v4: np.ndarray,
    r_full_msb: np.ndarray,
    cluster_id_v4: np.ndarray,
    active_idx_v4: np.ndarray,
    cluster_id_msb: np.ndarray,
    active_idx_msb: np.ndarray,
    seed: int = CLUSTER_RRR_SEED,
    n_perm: int = CLUSTER_NULL_N_PERM,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit V4→MSB combined RRR → W_v, W_m → per-cluster z (V4-side, MSB-side).

    Returns ``(z_v4, z_msb)`` — 1-D z-score arrays length = n_v4_clusters,
    n_msb_clusters respectively.
    """
    _, nc_curve, alpha_per_rank = _rrr_cv_per_rank(
        v4_pm,
        msb_pm,
        ranks=CLUSTER_RRR_RANKS,
        alphas=CLUSTER_RRR_ALPHAS,
        r_full_target=r_full_msb,
        n_folds=CLUSTER_RRR_N_FOLDS,
        seed=seed,
    )
    opt_rank = _find_opt_rank(nc_curve, CLUSTER_RRR_RANKS)
    best_alpha = float(alpha_per_rank[CLUSTER_RRR_RANKS.index(opt_rank)])
    W_v, W_m = _fit_full_data_rrr_get_W(
        v4_pm, msb_pm, alpha=best_alpha, target_rank=opt_rank
    )
    z_v4 = _per_cluster_z_for_W(
        W_v, cluster_id_v4, active_idx_v4, n_perm=n_perm, seed=seed
    )
    z_msb = _per_cluster_z_for_W(
        W_m, cluster_id_msb, active_idx_msb, n_perm=n_perm, seed=seed + 1
    )
    return z_v4, z_msb


def evaluate_b6(
    cache_path: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """B6 three lenses on neural V4 + MSB and 4 models."""
    cfg = config or {}
    eval_win = tuple(cfg.get("eval_window_ms", [60, 250]))
    cluster_phase = tuple(cfg.get("cluster_phase_window_ms", CLUSTER_PATTERN_PHASE_MS))
    n_perm_lens3c = int(cfg.get("cluster_null_n_perm", CLUSTER_NULL_N_PERM))

    psth_v4 = load_psth(cache_path, area="v4")
    psth_msb = load_psth(cache_path, area="msb")
    bc = np.asarray(psth_v4["time_bin"].values, dtype=np.float64)

    psth_v4_arr = psth_to_uic(psth_v4)
    psth_msb_arr = psth_to_uic(psth_msb)

    # Slice to test images for fair (n_image, n_unit) phase-mean.
    from v4msb_bench.data.loader import load_test_split

    split = load_test_split(cache_path)
    test_imgs = split["test_image_ids"]
    keep_v4 = np.isin(psth_v4["image"].values, test_imgs)
    keep_msb = np.isin(psth_msb["image"].values, test_imgs)
    psth_v4_test = psth_v4_arr[:, keep_v4, :]
    psth_msb_test = psth_msb_arr[:, keep_msb, :]

    v4_pm = _phase_mean(psth_v4_test, bc, eval_win)
    msb_pm = _phase_mean(psth_msb_test, bc, eval_win)

    # Cluster phase-mean (combined V4→MSB window) for lens 3c.
    v4_pm_clu = _phase_mean(psth_v4_test, bc, cluster_phase)
    msb_pm_clu = _phase_mean(psth_msb_test, bc, cluster_phase)

    # Cluster membership.
    cluster_v4_payload = load_cluster_membership(cache_path, area="v4")
    cluster_msb_payload = load_cluster_membership(cache_path, area="msb")
    cluster_v4 = cluster_v4_payload["cluster_id"]
    cluster_msb = cluster_msb_payload["cluster_id"]
    active_v4 = cluster_v4_payload["active_idx"]
    active_msb = cluster_msb_payload["active_idx"]

    # Lens 1: rank-95 (50/50 split, alpha=1000, seed=42 → anchor 67)
    rank95 = _rank_95(v4_pm, msb_pm, seed=seed)
    # Lens 2: D_comm
    d_comm = _d_comm(v4_pm, msb_pm)

    # Lens 3b: nc_R² for each of 4 models (model V4 prediction → neural MSB)
    r_full_msb = _load_msb_reliability(cache_path)
    r_full_v4 = _load_v4_reliability(cache_path)
    nc_r2_per_model: dict[str, float] = {}
    pred_v4_pm_clu_per_model: dict[str, np.ndarray] = {}
    for model in ("M1", "M2", "M3", "M4"):
        try:
            pred_v4 = load_model_predictions(cache_path, model=model, area="v4")
            yp_v4 = pred_v4["yp_test"].transpose("unit", "image", "time_bin").values
            yp_v4_pm = _phase_mean(yp_v4, bc, eval_win)
            yp_v4_pm_clu = _phase_mean(yp_v4, bc, cluster_phase)
            pred_v4_pm_clu_per_model[model] = yp_v4_pm_clu
            if r_full_msb is None or r_full_msb.shape[0] != msb_pm.shape[1]:
                nc_r2_per_model[model] = float("nan")
            else:
                nc_r2_per_model[model] = _nc_r_squared(
                    yp_v4_pm, msb_pm, r_full_msb, alpha=1000.0, n_folds=5, seed=seed,
                )
        except Exception:
            nc_r2_per_model[model] = float("nan")

    # Lens 3c: top-K cluster pattern overlap (sprint v1.8.3 algorithm).
    #   1. Fit V4→MSB combined RRR (5-fold CV, α grid, plateau opt_rank)
    #      separately for neural and each model.
    #   2. Extract per-cluster z-score (V4-side and MSB-side) via
    #      cluster-shuffle null × n_perm permutations.
    #   3. top-K overlap = |top-K argsort(z_neural) ∩ top-K argsort(z_model)| / k.
    lens3c_msb_topk: dict[str, dict[str, float]] = {}
    lens3c_v4_topk: dict[str, dict[str, float]] = {}
    can_lens3c = (
        r_full_msb is not None
        and r_full_v4 is not None
        and r_full_msb.shape[0] == msb_pm_clu.shape[1]
        and r_full_v4.shape[0] == v4_pm_clu.shape[1]
        and cluster_v4.shape[0] == v4_pm_clu.shape[1]
        and cluster_msb.shape[0] == msb_pm_clu.shape[1]
    )
    if can_lens3c:
        try:
            z_v4_neural, z_msb_neural = _compute_lens3c_z(
                v4_pm_clu,
                msb_pm_clu,
                r_full_v4=r_full_v4,
                r_full_msb=r_full_msb,
                cluster_id_v4=cluster_v4,
                active_idx_v4=active_v4,
                cluster_id_msb=cluster_msb,
                active_idx_msb=active_msb,
                seed=CLUSTER_RRR_SEED,
                n_perm=n_perm_lens3c,
            )
        except Exception:
            z_v4_neural = None
            z_msb_neural = None

        for model in ("M1", "M2", "M3", "M4"):
            if z_v4_neural is None or z_msb_neural is None or model not in pred_v4_pm_clu_per_model:
                lens3c_msb_topk[model] = {f"top_{k}": float("nan") for k in CLUSTER_TOP_K}
                lens3c_v4_topk[model] = {f"top_{k}": float("nan") for k in CLUSTER_TOP_K}
                continue
            try:
                yp_v4_pm_clu = pred_v4_pm_clu_per_model[model]
                z_v4_m, z_msb_m = _compute_lens3c_z(
                    yp_v4_pm_clu,
                    msb_pm_clu,
                    r_full_v4=r_full_v4,
                    r_full_msb=r_full_msb,
                    cluster_id_v4=cluster_v4,
                    active_idx_v4=active_v4,
                    cluster_id_msb=cluster_msb,
                    active_idx_msb=active_msb,
                    seed=CLUSTER_RRR_SEED,
                    n_perm=n_perm_lens3c,
                )
                lens3c_msb_topk[model] = {
                    f"top_{k}": _topk_cluster_overlap(z_msb_neural, z_msb_m, top_k=k)
                    for k in CLUSTER_TOP_K
                }
                lens3c_v4_topk[model] = {
                    f"top_{k}": _topk_cluster_overlap(z_v4_neural, z_v4_m, top_k=k)
                    for k in CLUSTER_TOP_K
                }
            except Exception:
                lens3c_msb_topk[model] = {f"top_{k}": float("nan") for k in CLUSTER_TOP_K}
                lens3c_v4_topk[model] = {f"top_{k}": float("nan") for k in CLUSTER_TOP_K}
    else:
        for model in ("M1", "M2", "M3", "M4"):
            lens3c_msb_topk[model] = {f"top_{k}": float("nan") for k in CLUSTER_TOP_K}
            lens3c_v4_topk[model] = {f"top_{k}": float("nan") for k in CLUSTER_TOP_K}

    # Backward-compatible scalar fields: 4-model mean of top-1 overlap.
    def _mean_top1(d: dict[str, dict[str, float]]) -> float:
        vals = [d[m]["top_1"] for m in ("M1", "M2", "M3", "M4") if "top_1" in d.get(m, {})]
        vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(vals)) if vals else float("nan")

    msb_top1_mean = _mean_top1(lens3c_msb_topk)
    v4_top1_mean = _mean_top1(lens3c_v4_topk)

    return {
        "axis_id": AXIS_ID,
        "numerical_results": {
            "lens_1_rank_95": int(rank95),
            "lens_2_d_comm": int(d_comm),
            "lens_3b_nc_r_squared_per_model": nc_r2_per_model,
            # Lens 3c: per-model top-K overlap dict, both directions.
            "lens_3c_msb_topk_overlap": lens3c_msb_topk,
            "lens_3c_v4_topk_overlap": lens3c_v4_topk,
            # Backward-compat scalar fields (4-model mean of top-1).
            "lens_3c_msb_top1_overlap": msb_top1_mean,
            "lens_3c_v4_top1_overlap": v4_top1_mean,
            "anchor": {
                "lens_1_rank_95": 67,
                "lens_2_d_comm": 1,
                "lens_3b_nc_r_squared_range": [0.39, 0.44],
                "lens_3c_msb_top1_overlap_anchor": 1.0,
                "lens_3c_v4_top1_overlap_anchor": 0.0,
                "lens_3c_msb_top2_per_model_anchor": {
                    "M1": 1.0, "M2": 1.0, "M3": 1.0, "M4": 1.0,
                },
                "lens_3c_v4_top2_per_model_anchor": {
                    "M1": 0.0, "M2": 0.0, "M3": 0.0, "M4": 0.5,
                },
            },
        },
        "methodology_neural": (
            "3 lenses: (1) rank-95 of V4→MSB cross-area RRR via Ridge "
            "(alpha=1000, 50/50 image split, SVD on centered test predictions, "
            "rank where cum singular-value² ≥ 0.95); (2) D_comm = communication "
            "subspace rank from singular values; (3) cluster identity overlap "
            "(sender V4 vs receiver MSB)."
        ),
        "methodology_model": (
            "Lens 3b uses model V4 phase-mean as predictor of neural MSB "
            "phase-mean. 5-fold image-split CV ridge regression (alpha=1000, "
            "X standardized by training-set moments). Per-fold per-unit r2 = "
            "1 - ss_res/ss_tot (ss_tot vs training-set Y mean); nc_R² per fold "
            "= median over units of r2 / r_full² with r_full² clipped at 1e-3. "
            "Reported as fold-averaged nc_R² (matches sprint v18.2 RRR cluster "
            "alignment convention; anchor 0.39-0.44).  "
            "Lens 3c follows sprint v1.8.2 RRR + cluster-shuffle null pipeline "
            "(combined phase 60-195 ms, 5-fold CV, α grid [0.1,1,10,100,1000], "
            "rank scan 1-30, plateau opt_rank ≥0.95×max nc_R², full-data fit "
            "for W_v / W_m, cluster mode = L2-normalized indicator over active "
            "units, alignment = max|cos(mode, W_col)|, null = 1000 cluster-id "
            "permutations preserving cluster-size distribution, per-cluster "
            "z = (obs − null_mean) / null_std). Sprint v1.8.3 top-K overlap "
            "= |top-K argsort(z_neural) ∩ top-K argsort(z_model)| / k."
        ),
        "asymmetry_explicit": [
            "Sender asymmetry: V4 → MSB feedforward signal preserves cluster "
            "identity on the MSB recipient side (top-1/top-2 overlap = 1.0 for "
            "all 4 models) but not on the V4 sender side (top-1 = 0.0 for all "
            "4 models, top-2 = 0.0 except M4 = 0.5)."
        ],
        "null_distribution": (
            "Cluster-shuffle null × 1000 permutations on cluster IDs over "
            "active units (size-preserving), used to z-score per-cluster "
            "alignment for lens 3c."
        ),
        "provenance": make_provenance(config_snapshot=cfg, extra={"axis_id": AXIS_ID}),
    }
