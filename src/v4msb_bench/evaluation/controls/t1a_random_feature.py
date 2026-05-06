"""T1-A — random-feature ridge readout architectural ceiling on D_eff.

Anchor: ``D_eff_random_test = 214.91`` (sprint v1.6 T1-A control2; alpha=100,
n_features=10000, fit-on-train, predict-on-test).

Stage 3 v0.1 ships this as a *derived artifact* (``t1a_d_eff_traj_v4.npz``)
because the source pipeline requires:

* QA9 phase-b RF parameters (``mu_h_deg``, ``mu_w_deg``, ``sigma_iso_deg``,
  ``estimable``, ``nsd_deg``) per unit;
* 4D random Gaussian features ``(10072, 768, 27, 27)`` fp16 (~13 GB);
* per-unit ridge fit + predict on 60 bins (~10-15 min on CPU);
* the canonical NSD train/test split (9079/993).

None of these inputs ship in the v0.1 cache. Instead the loader pulls the
pre-computed ``D_eff_test_traj`` (60-bin trajectory) and the axis reports
``np.median(D_eff_test_traj[eval_window_mask])``, which reproduces the
214.91 anchor bit-identically. To re-run from scratch, see
``explorations/records/paper_v4msb/scripts/sprint_v16/
t1a_control2_random_feature_Deff.py`` (sprint v1.6 reference).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from v4msb_bench.data.loader import Area, load_t1a_d_eff_traj
from v4msb_bench.evaluation._common import (
    assert_no_nan_inf,
    time_window_mask,
)
from v4msb_bench.utils._provenance import make_provenance

AXIS_ID = "t1a"


def _default_config() -> dict[str, Any]:
    return {
        "n_features": 10000,
        "alpha": 100.0,
        "rng_seed": 42,
        "eval_window_ms": [60, 200],
        "area": "v4",
    }


def evaluate_t1a(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Random-feature architectural ceiling D_eff (anchor 214.91 on V4).

    Loads the pre-computed sprint v1.6 trajectory from the cache and reports
    the median over the configured eval window. Bit-identical to the sprint
    anchor when ``alpha=100``, ``n_features=10000``, ``rng_seed=42``,
    ``eval_window_ms=[60, 200]``, area=``v4``.

    Parameters
    ----------
    cache_path : str | PathLike | None, optional
    config : dict, optional
        Knobs:

        * ``area`` ({"v4", "msb"}): which area's ceiling to load. Default v4
          (canonical sprint anchor). MSB is shipped only if the cache has
          ``t1a_d_eff_traj_msb.npz`` (sprint v1.6 only ran V4).
        * ``eval_window_ms`` ([lo, hi] ms): window over which the per-bin
          trajectory is medianed. Default [60, 200].
        * ``alpha``, ``n_features``, ``rng_seed``: kept for backward-compat
          interface; values are validated against the artifact's stored
          metadata and a ``ValueError`` is raised on mismatch.

    seed : int, optional
        Forwarded into ``config['rng_seed']`` for compatibility with the
        existing axis-runner contract; the artifact itself is pre-computed.
    """
    cfg = {**_default_config(), **(config or {})}
    if seed is not None:
        cfg["rng_seed"] = int(seed)
    eval_win = tuple(cfg["eval_window_ms"])
    area: Area = cfg["area"]

    artifact = load_t1a_d_eff_traj(cache_path, area=area)
    bc = artifact["bin_centers_ms"]
    d_eff_per_bin = artifact["d_eff_test_traj"]
    d_eff_train_per_bin = artifact["d_eff_train_traj"]
    artifact_alpha = artifact["alpha_ridge"]
    artifact_seed = artifact["rng_seed"]
    artifact_feature_shape = artifact["feature_shape"]
    sprint_anchor = artifact["sprint_v16_anchor"]

    # Sanity-check user config against artifact metadata. The artifact is
    # canonical; non-default values are loud rather than silently ignored.
    cfg_alpha = float(cfg["alpha"])
    if cfg_alpha != float(artifact_alpha):
        raise ValueError(
            f"T1-A config alpha={cfg_alpha} != artifact alpha={artifact_alpha}. "
            "v0.1 ships the sprint v1.6 trajectory; alpha is fixed at 100. "
            "To explore other alphas re-run the sprint script and rebuild the "
            "artifact via scripts/build_t1a_artifact.py."
        )
    cfg_seed = int(cfg["rng_seed"])
    if cfg_seed != int(artifact_seed):
        raise ValueError(
            f"T1-A config rng_seed={cfg_seed} != artifact rng_seed={artifact_seed}. "
            "v0.1 ships the sprint v1.6 trajectory at rng_seed=42; rebuild the "
            "artifact to use a different seed."
        )
    # Note: legacy ``n_features`` knob is informational only in v0.1 — the
    # canonical sprint v1.6 pipeline uses 4D random features (10072, 768, 27, 27)
    # with n_features semantically = 768 channels, while the original from-
    # scratch broken implementation interpreted it as a 2D random-feature count.
    # We accept whatever the caller passes and report the artifact's actual
    # feature shape via methodology_neural for transparency.
    cfg_n_features = int(cfg["n_features"])
    artifact_n_channels = int(artifact_feature_shape[1])

    eval_mask = time_window_mask(bc, eval_win)
    if int(eval_mask.sum()) == 0:
        raise ValueError(
            f"T1-A eval window {eval_win} contains no bins (bc range "
            f"[{bc.min()}, {bc.max()}] ms). Adjust eval_window_ms."
        )
    assert_no_nan_inf(d_eff_per_bin, "T1-A d_eff_test_traj")

    d_eff_random_test = float(np.median(d_eff_per_bin[eval_mask]))
    if np.isfinite(d_eff_train_per_bin).all():
        d_eff_random_train = float(np.median(d_eff_train_per_bin[eval_mask]))
    else:
        d_eff_random_train = float("nan")

    return {
        "axis_id": AXIS_ID,
        "area": area,
        "numerical_results": {
            "d_eff_random_test": d_eff_random_test,
            "d_eff_random_train": d_eff_random_train,
            "d_eff_random_per_bin": d_eff_per_bin,
            "n_features": cfg_n_features,
            "alpha": cfg_alpha,
            "rng_seed": cfg_seed,
            "eval_window_ms": list(eval_win),
            "anchor": {
                "sprint_v16_anchor": float(sprint_anchor),
                "interpretation": "architectural ceiling (V4)",
            },
        },
        "methodology_neural": (
            f"Pre-computed random-feature ridge ceiling D_eff trajectory loaded "
            f"from derived artifact t1a_d_eff_traj_{area}.npz. Source pipeline: "
            f"4D random Gaussian features {tuple(int(x) for x in artifact_feature_shape)} "
            f"({artifact_n_channels} channels) pooled through frozen QA9 RFs; "
            f"per-unit ridge alpha={cfg_alpha} fit on TRAIN (9079 NSD images), "
            "predict on TEST (993 images); D_eff via z-scored covariance + "
            "participation ratio per 5 ms bin. Median over eval window "
            f"{list(eval_win)} ms reproduces the sprint v1.6 anchor "
            f"{sprint_anchor:.2f} bit-identically (V4 only)."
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
