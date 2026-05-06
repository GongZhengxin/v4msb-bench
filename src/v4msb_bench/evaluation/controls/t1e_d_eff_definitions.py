"""T1-E — D_eff cross-validation across 4 definitions (1.47× spread anchor)."""

from __future__ import annotations

from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_psth, load_test_split
from v4msb_bench.evaluation._common import (
    cumulative_var_at_K,
    participation_ratio,
    power_law_alpha,
    psth_to_uic,
    time_window_mask,
)
from v4msb_bench.evaluation.controls.t1b_rcvpca import evaluate_t1b
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t1e"


def _default_config() -> dict[str, Any]:
    return {
        "definitions": ["pr_raw", "pr_zscored", "rcvpca", "K10_cumvar_inv"],
        "eval_window_ms": [60, 200],
        "area": "v4",
    }


def _d_eff_pr(C: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(0.5 * (C + C.T))
    evals = np.clip(np.sort(evals)[::-1], 0, None)
    return participation_ratio(evals)


def evaluate_t1e(
    cache_path: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    cfg = {**_default_config(), **(config or {})}
    eval_win = tuple(cfg["eval_window_ms"])
    area: Area = cfg["area"]

    psth = load_psth(cache_path, area=area)
    psth_arr = psth_to_uic(psth)
    bc = np.asarray(psth["time_bin"].values, dtype=np.float64)
    eval_mask = time_window_mask(bc, eval_win)

    split = load_test_split(cache_path)
    test_imgs = split["test_image_ids"]
    psth_imgs = np.asarray(psth["image"].values, dtype=np.int64)
    psth_arr = psth_arr[:, np.isin(psth_imgs, test_imgs), :]

    n_unit, n_image, n_bin = psth_arr.shape
    pr_raw = np.zeros(n_bin)
    pr_z = np.zeros(n_bin)
    cumvar_inv = np.zeros(n_bin)
    for t in range(n_bin):
        x = psth_arr[:, :, t]
        # raw covariance (no z-score)
        c_raw = np.cov(x)
        pr_raw[t] = _d_eff_pr(c_raw)
        # z-scored covariance (matches B3 default)
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        sd = np.where(sd == 0, 1.0, sd)
        xz = (x - mu) / sd
        c_z = xz @ xz.T / max(n_image - 1, 1)
        pr_z[t] = _d_eff_pr(0.5 * (c_z + c_z.T))
        # K=10 cumulative variance "inverse" definition: 10 / cumvar_K10
        evals = np.linalg.eigvalsh(0.5 * (c_z + c_z.T))
        evals = np.clip(np.sort(evals)[::-1], 0, None)
        cv10 = cumulative_var_at_K(evals, K=10)
        cumvar_inv[t] = 10.0 / max(cv10, 1e-6)

    pr_raw_med = float(np.median(pr_raw[eval_mask]))
    pr_z_med = float(np.median(pr_z[eval_mask]))
    cumvar_inv_med = float(np.median(cumvar_inv[eval_mask]))

    # rcvPCA definition reuses T1-B (cheap on dev cache because 50 splits done).
    # For Stage 3 v0.1 we use the cached T1-B output if available; here we
    # fall back to nan when raster missing.
    try:
        t1b_out = evaluate_t1b(cache_path, config={**cfg, "rng_seed": 2026, "n_split": 50})
        rcvpca_med = float(t1b_out["numerical_results"]["d_eff_nc"])
    except (FileNotFoundError, KeyError, ValueError):
        rcvpca_med = float("nan")

    rows = {
        "pr_raw": pr_raw_med,
        "pr_zscored": pr_z_med,
        "rcvpca": rcvpca_med,
        "K10_cumvar_inv": cumvar_inv_med,
    }
    valid = [v for v in rows.values() if np.isfinite(v) and v > 0]
    fold_spread = max(valid) / max(min(valid), 1e-12) if len(valid) >= 2 else float("nan")

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "d_eff_per_definition": rows,
            "fold_spread": fold_spread,
            "definitions": list(cfg["definitions"]),
            "eval_window_ms": list(eval_win),
            "anchor": {"sprint_v16_fold_spread": 1.4744},
        },
        "methodology_neural": (
            "4 D_eff definitions: (1) pr_raw on raw covariance; (2) pr_zscored "
            "on z-scored cov (B3 default); (3) rcvpca = T1-B cross-validated; "
            "(4) K10_cumvar_inv = 10 / cumvar_at_K=10. fold_spread = max / min "
            "across 4 definitions, median over eval window."
        ),
        "methodology_model": "Not applicable.",
        "asymmetry_explicit": ["Cross-validation that D_eff anchor 166 is not a "
                                "definition-specific artifact."],
        "null_distribution": None,
        "provenance": make_provenance(config_snapshot=cfg, extra={"axis_id": AXIS_ID}),
    }
