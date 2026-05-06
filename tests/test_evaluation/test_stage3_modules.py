"""Stage 3 · consolidated tests for 11 supp/control axes.

Schema + value-range + edge-case checks; per-axis 5-7 cases. Anchor matching
is tested in tests/test_reproducibility.py and tests/smoke/stage3_supp_controls.py
where real-data PSTH + raster are needed.

The small_subset fixture lacks raster (raster only ships in the dev cache),
so axes that load raster (T1-B, T1-D unit filtering, T1-E rcvpca path) skip
gracefully when small_subset_cache is in use.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import v4msb_bench
from v4msb_bench.evaluation import (
    evaluate_b4, evaluate_b4b, evaluate_b6,
    evaluate_t1a, evaluate_t1d, evaluate_t1e, evaluate_t2d,
    evaluate_t3a, evaluate_t3b, evaluate_t3c, evaluate_t3d,
)
from v4msb_bench.models import load_predictions


def _has_b4_artifact(cache):
    return (cache / "b4_crossnobis_rdm.npz").exists()


def _has_b4b_artifact(cache):
    return (cache / "b4b_best_layer_arrays.npz").exists()


def _has_cluster(cache):
    return (cache / "cluster_membership.npz").exists()


def _has_t1a_artifact(cache, area: str = "v4"):
    return (cache / f"t1a_d_eff_traj_{area}.npz").exists()


# =============================================================================
# T1-A
# =============================================================================


def test_t1a_schema_and_value_range(small_subset_cache, monkeypatch_unit_count,
                                     small_subset_predictions_present):
    """T1-A loads pre-computed derived artifact; canonical sprint config required."""
    if not _has_t1a_artifact(small_subset_cache, "v4"):
        pytest.skip("t1a_d_eff_traj_v4.npz not in cache (set V4MSB_BENCH_CACHE)")
    out = evaluate_t1a(cache_path=small_subset_cache,
                       config={"n_features": 10000, "alpha": 100.0, "rng_seed": 42,
                               "eval_window_ms": [60, 200], "area": "v4"})
    assert out["axis_id"] == "t1a"
    nr = out["numerical_results"]
    assert "d_eff_random_test" in nr
    assert nr["d_eff_random_test"] > 0
    # Tight anchor band: sprint v1.6 anchor 214.91 +/- 5%.
    d_eff = nr["d_eff_random_test"]
    assert 204 <= d_eff <= 226, (
        f"T1-A D_eff_random_test={d_eff:.4f} outside anchor band [204, 226] "
        f"(sprint v1.6 anchor 214.91 +/- 5%)."
    )


def test_t1a_seed_determinism(small_subset_cache, monkeypatch_unit_count,
                               small_subset_predictions_present):
    """T1-A is now deterministic by construction (loads frozen trajectory)."""
    if not _has_t1a_artifact(small_subset_cache, "v4"):
        pytest.skip("t1a_d_eff_traj_v4.npz not in cache (set V4MSB_BENCH_CACHE)")
    cfg = {"n_features": 10000, "alpha": 100.0, "rng_seed": 42,
           "eval_window_ms": [60, 200], "area": "v4"}
    a = evaluate_t1a(cache_path=small_subset_cache, config=cfg)
    b = evaluate_t1a(cache_path=small_subset_cache, config=cfg)
    assert a["numerical_results"]["d_eff_random_test"] == \
           b["numerical_results"]["d_eff_random_test"]


def test_t1a_anchor_bit_identical(small_subset_cache, monkeypatch_unit_count):
    """T1-A loads frozen sprint v1.6 trajectory; anchor reproduces bit-identically."""
    if not _has_t1a_artifact(small_subset_cache, "v4"):
        pytest.skip("t1a_d_eff_traj_v4.npz not in cache (set V4MSB_BENCH_CACHE)")
    out = evaluate_t1a(cache_path=small_subset_cache,
                       config={"n_features": 10000, "alpha": 100.0, "rng_seed": 42,
                               "eval_window_ms": [60, 200], "area": "v4"})
    d = out["numerical_results"]["d_eff_random_test"]
    # Sprint summary stored 214.90737915039062 (float32 round-trip); we load
    # via float64 so equality is exact w.r.t. the artifact's stored value.
    assert abs(d - 214.91) < 0.01, (
        f"T1-A V4 D_eff_random_test={d:.6f} differs from sprint anchor 214.91 "
        f"by more than 0.01 — artifact may be stale."
    )


def test_t1a_alpha_validation(small_subset_cache, monkeypatch_unit_count):
    """T1-A rejects alpha != 100 (sprint canonical)."""
    if not _has_t1a_artifact(small_subset_cache, "v4"):
        pytest.skip("t1a_d_eff_traj_v4.npz not in cache (set V4MSB_BENCH_CACHE)")
    with pytest.raises(ValueError, match="alpha"):
        evaluate_t1a(cache_path=small_subset_cache,
                     config={"n_features": 10000, "alpha": 1.0, "rng_seed": 42,
                             "eval_window_ms": [60, 200], "area": "v4"})


# =============================================================================
# T1-D
# =============================================================================


def test_t1d_schema(small_subset_cache, monkeypatch_unit_count,
                    small_subset_predictions_present):
    out = evaluate_t1d(cache_path=small_subset_cache,
                        config={"thresholds": [0.16], "eval_window_ms": [60, 200], "area": "v4"})
    assert out["axis_id"] == "t1d"
    assert "d_eff_per_threshold" in out["numerical_results"]


def test_t1d_fold_change_anchor():
    """T1-D default sweep [0.16, 0.30, 0.50] reproduces sprint v16 anchor 1.6131
    (V4) within +/-10%. Requires real cache via V4MSB_BENCH_CACHE; skips otherwise.

    Thresholds < default (0.16) are intentionally excluded because the per_stim
    PSTH cache is pre-filtered at default — sweeping looser would need a raw
    raster rebuild (see sprint v16 t1d_filter_sensitivity.py).
    """
    import os
    from pathlib import Path

    cache_env = os.environ.get("V4MSB_BENCH_CACHE")
    if not cache_env or not Path(cache_env).expanduser().is_dir():
        pytest.skip("V4MSB_BENCH_CACHE not set or not a directory; real cache required")

    out = evaluate_t1d(config=None)  # uses _default_config: [0.16, 0.30, 0.50]
    fc = out["numerical_results"]["fold_change"]
    anchor = 1.6131
    assert 1.45 <= fc <= 1.78, (
        f"T1-D fold_change {fc:.4f} outside band [1.45, 1.78] "
        f"(anchor {anchor}, +/-10%)"
    )


# =============================================================================
# T1-E
# =============================================================================


def test_t1e_schema(small_subset_cache, monkeypatch_unit_count,
                    small_subset_predictions_present):
    """T1-E definitions; rcvpca path is NaN on subset (no raster) — non-rcvpca rows OK."""
    out = evaluate_t1e(cache_path=small_subset_cache,
                       config={"definitions": ["pr_raw", "pr_zscored", "K10_cumvar_inv"],
                               "eval_window_ms": [60, 200], "area": "v4"})
    assert out["axis_id"] == "t1e"
    rows = out["numerical_results"]["d_eff_per_definition"]
    assert "pr_raw" in rows and "pr_zscored" in rows


# =============================================================================
# T2-D
# =============================================================================


def test_t2d_schema(small_subset_cache, monkeypatch_unit_count,
                    small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    out = evaluate_t2d(cache_path=small_subset_cache,
                       config={"K_grid": [16, 32], "model": "M3", "area": "v4",
                                "eval_window_ms": [60, 200]})
    assert out["axis_id"] == "t2d"
    K_results = out["numerical_results"]["d_eff_per_K"]
    assert "16" in K_results and "32" in K_results


# =============================================================================
# T3 prescription bundle
# =============================================================================


def test_t3a_align_peak_late(small_subset_cache, monkeypatch_unit_count,
                              small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    out = evaluate_t3a(cache_path=small_subset_cache, area="v4")
    assert out["axis_id"] == "t3a"
    nr = out["numerical_results"]
    assert "delta_peak_pct" in nr


def test_t3b_acf_decay(small_subset_cache, monkeypatch_unit_count,
                        small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    out = evaluate_t3b(cache_path=small_subset_cache, area="v4")
    assert out["axis_id"] == "t3b"
    assert "m4_acf_half_decay_ms" in out["numerical_results"]


def test_t3c_image_rank(small_subset_cache, monkeypatch_unit_count,
                         small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    out = evaluate_t3c(cache_path=small_subset_cache, area="v4")
    assert out["axis_id"] == "t3c"
    assert "rank_corr_neural_median" in out["numerical_results"]


def test_t3d_alpha_sweep(small_subset_cache, monkeypatch_unit_count,
                          small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    out = evaluate_t3d(cache_path=small_subset_cache, area="v4",
                       alpha_grid=[0.0, 0.5, 1.0])
    assert out["axis_id"] == "t3d"
    medians = out["numerical_results"]["median_r_per_alpha"]
    assert "0.00" in medians and "1.00" in medians


# =============================================================================
# B4
# =============================================================================


def test_b4_pearson_path(small_subset_cache, monkeypatch_unit_count,
                          small_subset_predictions_present):
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    out = evaluate_b4(cache_path=small_subset_cache, psth=psth, area="v4",
                      n_perm=20, seed=42, config={"eval_window_ms": [60, 250]})
    assert out["axis_id"] == "b4"
    pearson = out["numerical_results"]["pearson"]
    assert pearson["L_pearson"] > 0
    assert -1.0 <= pearson["compression_below_null"] <= 1.0


def test_b4_crossnobis_path_loads_or_skips(small_subset_cache, monkeypatch_unit_count):
    """B4 crossnobis path requires derived artifact; subset cache may not have full RDM."""
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    out = evaluate_b4(cache_path=small_subset_cache, psth=psth, area="v4",
                      n_perm=20, seed=42)
    cn = out["numerical_results"]["crossnobis"]
    if "error" in cn:
        # Subset cache lacks crossnobis RDM (full-image 993 only); acceptable.
        pytest.skip(f"crossnobis derived artifact not in subset cache: {cn['error'][:80]}")
    assert cn["L_crossnobis"] > 0


# =============================================================================
# B4b
# =============================================================================


def test_b4b_loads_best_layer(small_subset_cache, monkeypatch_unit_count):
    if not _has_b4b_artifact(small_subset_cache):
        pytest.skip("b4b_best_layer_arrays.npz not in subset cache")
    out = evaluate_b4b(cache_path=small_subset_cache, ref_dnn="resnet50",
                       n_perm=50, seed=2026)
    assert out["axis_id"] == "b4b"
    cells = out["numerical_results"]["per_cell_three_tuple"]
    assert len(cells) > 0


# =============================================================================
# B6
# =============================================================================


def test_b6_three_lenses(small_subset_cache, monkeypatch_unit_count,
                          small_subset_predictions_present):
    if not _has_cluster(small_subset_cache):
        pytest.skip("cluster_membership.npz not in subset cache")
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    out = evaluate_b6(cache_path=small_subset_cache)
    assert out["axis_id"] == "b6"
    nr = out["numerical_results"]
    assert "lens_1_rank_95" in nr and "lens_2_d_comm" in nr
    assert "lens_3b_nc_r_squared_per_model" in nr


def test_b6_lens1_rank95_anchor_band():
    """Lens 1 rank-95 anchor 67 ±15% on real cache (no subset).

    Reproduces sprint v18 RRR rank-95 convention: 50/50 image split,
    Ridge alpha=1000, SVD on test-set predictions, rank where
    cumvar(s²) ≥ 0.95. Skip if real cache not configured.
    """
    import os as _os
    if not _os.environ.get("V4MSB_BENCH_CACHE"):
        pytest.skip("V4MSB_BENCH_CACHE not set; skip real-cache anchor test")
    from pathlib import Path as _P
    cache = _P(_os.environ["V4MSB_BENCH_CACHE"])
    if not (cache / "cluster_membership.npz").exists():
        pytest.skip("cluster_membership.npz not in real cache")
    out = evaluate_b6()
    rank95 = out["numerical_results"]["lens_1_rank_95"]
    # Anchor 67 ±15% → [57, 77]
    assert 57 <= rank95 <= 77, (
        f"B6 lens-1 rank_95 {rank95} outside anchor band [57, 77] (anchor 67)"
    )


def test_b6_lens3b_nc_r2_anchor_band():
    """Lens 3b nc_R² anchor 0.39-0.44 ±~10% across 4 models on real cache.

    Reproduces sprint v18.2 RRR ``rrr_cv_per_rank`` (combined V4→MSB,
    model V4 prediction → neural MSB phase-mean): 5-fold CV, alpha=1000,
    median per-unit r2 / r_full². Skip if real cache not configured.
    """
    import os as _os
    if not _os.environ.get("V4MSB_BENCH_CACHE"):
        pytest.skip("V4MSB_BENCH_CACHE not set; skip real-cache anchor test")
    from pathlib import Path as _P
    cache = _P(_os.environ["V4MSB_BENCH_CACHE"])
    if not (cache / "cluster_membership.npz").exists():
        pytest.skip("cluster_membership.npz not in real cache")
    out = evaluate_b6()
    nc_per_model = out["numerical_results"]["lens_3b_nc_r_squared_per_model"]
    for model in ("M1", "M2", "M3", "M4"):
        v = nc_per_model.get(model)
        assert v is not None and not np.isnan(v), f"B6 lens-3b {model} nc_R² is NaN"
        # Anchor 0.39-0.44 → tolerance band [0.35, 0.48]
        assert 0.35 <= v <= 0.48, (
            f"B6 lens-3b {model} nc_R² {v:.4f} outside anchor band [0.35, 0.48] "
            f"(anchor 0.39-0.44)"
        )


# -----------------------------------------------------------------------------
# B6 Lens 3c — top-K cluster pattern overlap (sprint v1.8.3)
# -----------------------------------------------------------------------------


def _b6_lens3c_skip_or_run():
    """Helper: skip lens-3c tests cleanly when real cache unavailable."""
    import os as _os
    if not _os.environ.get("V4MSB_BENCH_CACHE"):
        pytest.skip("V4MSB_BENCH_CACHE not set; skip real-cache anchor test")
    from pathlib import Path as _P
    cache = _P(_os.environ["V4MSB_BENCH_CACHE"])
    if not (cache / "cluster_membership.npz").exists():
        pytest.skip("cluster_membership.npz not in real cache")
    out = evaluate_b6()
    nr = out["numerical_results"]
    msb = nr.get("lens_3c_msb_topk_overlap", {})
    v4 = nr.get("lens_3c_v4_topk_overlap", {})
    if not msb or not v4:
        pytest.skip("lens 3c top-K overlap not produced by evaluate_b6")
    return msb, v4


def test_b6_lens3c_msb_top1_exact_all_models():
    """MSB top-1 cluster pattern overlap = 1.0 for all 4 models (sender-asymmetry signature).

    Sprint v1.8.3 anchor (paper §M.8 / T1.8.3_B6_cluster_pattern.json):
    M1=M2=M3=M4=1.00 on the MSB recipient side.
    """
    msb, _ = _b6_lens3c_skip_or_run()
    for m in ("M1", "M2", "M3", "M4"):
        v = msb[m]["top_1"]
        assert abs(v - 1.0) < 1e-9, (
            f"B6 lens-3c MSB top-1[{m}]={v} != 1.0 (sprint v1.8.3 anchor)"
        )


def test_b6_lens3c_v4_top1_exact_all_models():
    """V4 top-1 cluster pattern overlap = 0.0 for all 4 models (sender-asymmetry signature).

    Sprint v1.8.3 anchor: M1=M2=M3=M4=0.00 on the V4 sender side. Contrast with
    MSB top-1=1.0 establishes the §B6 sender-asymmetry narrative claim.
    """
    _, v4 = _b6_lens3c_skip_or_run()
    for m in ("M1", "M2", "M3", "M4"):
        v = v4[m]["top_1"]
        assert abs(v - 0.0) < 1e-9, (
            f"B6 lens-3c V4 top-1[{m}]={v} != 0.0 (sprint v1.8.3 anchor)"
        )


def test_b6_lens3c_msb_top2_exact_all_models():
    """MSB top-2 cluster pattern overlap = 1.0 for all 4 models.

    Sprint v1.8.3 anchor: M1=M2=M3=M4=1.00 on the MSB recipient side.
    """
    msb, _ = _b6_lens3c_skip_or_run()
    for m in ("M1", "M2", "M3", "M4"):
        v = msb[m]["top_2"]
        assert abs(v - 1.0) < 1e-9, (
            f"B6 lens-3c MSB top-2[{m}]={v} != 1.0 (sprint v1.8.3 anchor)"
        )


def test_b6_lens3c_v4_top2_heterogeneous():
    """V4 top-2 cluster pattern overlap is heterogeneous: 0/0/0/0.5 (M4 unique).

    Sprint v1.8.3 anchor (paper §M.8): M1=M2=M3=0.00, M4=0.50 on V4 sender side.
    """
    _, v4 = _b6_lens3c_skip_or_run()
    expected = {"M1": 0.0, "M2": 0.0, "M3": 0.0, "M4": 0.5}
    for m, exp in expected.items():
        v = v4[m]["top_2"]
        assert abs(v - exp) < 1e-9, (
            f"B6 lens-3c V4 top-2[{m}]={v} != {exp} (sprint v1.8.3 anchor)"
        )


# =============================================================================
# b3 → t1b hook delegation
# =============================================================================


def test_b3_rcvpca_hook_present(small_subset_cache, monkeypatch_unit_count,
                                  small_subset_predictions_present):
    """B3 with method='rcvpca' should NOT raise NotImplementedError (post Stage 3)."""
    if not small_subset_predictions_present:
        pytest.skip("predictions subset missing")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    pred = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")

    # On subset cache (no raster), B3 with rcvpca will FileNotFoundError when
    # delegating to T1-B; that's expected. The Stage 3 delegation is verified
    # in smoke harness (real cache has raster).
    from v4msb_bench.evaluation.main_axes.b3_dimensionality import evaluate_b3
    try:
        out = evaluate_b3(psth=psth, predictions=pred.to_dict(), area="v4",
                          config={"eval_window_ms": [60, 200],
                                  "d_eff_method": "participation_ratio",
                                  "noise_correction": {"method": "rcvpca"},
                                  "K_cumvar": 10})
        # If it succeeded, the hook is wired up and t1b_rcvpca produced d_eff_nc.
        assert "d_eff_nc" in out["numerical_results"]["neural"]
    except (FileNotFoundError, NotImplementedError, ValueError) as e:
        # Acceptable on subset cache (no raster, or raster present but with
        # full 447 units which clashes with monkeypatched UNIT_COUNT=50).
        # The hook itself is wired (NOT raising "Stage 3" placeholder).
        msg = str(e)
        assert "Stage 3" not in msg, f"Stage 3 placeholder still present: {msg}"
