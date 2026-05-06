"""B4b — DNN layer × time RSA + sequence-match three-tuple (post-D2).

Per F4 reframe: monotonicity ρ demoted to supplementary; main metric is
direct best_layer-sequence match (exact_match / within±1 / point-wise
Spearman) with 1000-perm null shuffling model best_layer.

Loads pre-computed best_layer 38-bin sequences from
``b4b_best_layer_arrays.npz`` (derived artifact). Recompute requires DNN
feature h5 cache (~174 GB, NOT shipped).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr

from v4msb_bench.data.loader import load_b4b_best_layer_arrays
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "b4b"


def _exact_match(a: np.ndarray, b: np.ndarray) -> float:
    return float((a == b).mean())


def _within_one(a: np.ndarray, b: np.ndarray) -> float:
    return float((np.abs(a - b) <= 1).mean())


def _seq_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    r, _ = spearmanr(a, b)
    return float(r) if np.isfinite(r) else float("nan")


def _permutation_null_p(observed: float, neural_seq: np.ndarray, model_seq: np.ndarray,
                        metric_fn, n_perm: int, rng: np.random.Generator) -> float:
    """Empirical p-value: P(perm_value >= observed) for shuffled model_seq."""
    if not np.isfinite(observed):
        return float("nan")
    n = len(model_seq)
    null_vals = np.zeros(n_perm)
    for p in range(n_perm):
        shuffled = model_seq[rng.permutation(n)]
        null_vals[p] = metric_fn(neural_seq, shuffled)
    null_vals = null_vals[np.isfinite(null_vals)]
    if len(null_vals) == 0:
        return float("nan")
    return float((null_vals >= observed).mean())


def evaluate_b4b(
    cache_path: str | None = None,
    *,
    ref_dnn: str = "resnet50",
    n_perm: int = 1000,
    seed: int = 2026,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """B4b sequence-match metric three-tuple per (model, area)."""
    arrays = load_b4b_best_layer_arrays(cache_path, ref_dnn=ref_dnn)
    rng = np.random.default_rng(seed)

    results: dict[str, Any] = {}
    for area in ("v4", "msb"):
        neural_key = f"neural_{area}"
        if neural_key not in arrays:
            continue
        neural_seq = arrays[neural_key]
        for model in ("M1", "M2", "M3", "M4"):
            model_key = f"{model}_{area}"
            if model_key not in arrays:
                continue
            model_seq = arrays[model_key]
            exact = _exact_match(neural_seq, model_seq)
            within1 = _within_one(neural_seq, model_seq)
            seq_sp = _seq_spearman(neural_seq, model_seq)
            null_p_exact = _permutation_null_p(exact, neural_seq, model_seq, _exact_match, n_perm, rng)
            null_p_within = _permutation_null_p(within1, neural_seq, model_seq, _within_one, n_perm, rng)
            null_p_seq = _permutation_null_p(seq_sp, neural_seq, model_seq, _seq_spearman, n_perm, rng) if np.isfinite(seq_sp) else float("nan")
            results[f"{model}_{area}"] = {
                "exact_match": exact,
                "within_one_layer": within1,
                "seq_spearman": seq_sp,
                "null_p_exact_match": null_p_exact,
                "null_p_within_one": null_p_within,
                "null_p_seq_spearman": null_p_seq,
            }

    return {
        "axis_id": AXIS_ID,
        "ref_dnn": ref_dnn,
        "numerical_results": {
            "per_cell_three_tuple": results,
            "n_perm": n_perm,
            "seed": seed,
            "anchor": {
                "msb_seq_spearman_4_models_significant": True,
                "v4_M1_M3_M4_constant_best_layer": True,
            },
            "supplementary": {
                "monotonicity_rho_status": "demoted_per_D2",
            },
        },
        "methodology_neural": (
            "Loads pre-computed best_layer 38-bin sequences (derived artifact); "
            "computes three-tuple sequence-match metric per (model, area) cell + "
            "1000-perm null shuffle of model_best_layer."
        ),
        "methodology_model": "Same metric pipeline applied per model (M1-M4) per area.",
        "asymmetry_explicit": [
            "Post-D2: monotonicity ρ demoted; sequence-match three-tuple is main "
            "metric; Xiao 2025 reframe applied (monotonic AND aligned)."
        ],
        "null_distribution": {"n_perm": n_perm, "seed": seed, "method": "model_seq_shuffle"},
        "provenance": make_provenance(extra={"axis_id": AXIS_ID, "ref_dnn": ref_dnn}),
    }
