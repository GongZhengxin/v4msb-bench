"""LEGACY: paper Stage 1 sprint history. Source for derived artifact
b4_crossnobis_rdm.npz.

Renamed from sprint internal name
`scripts/sprint_v18_2/recompute_neural_rdm_5ms_38bin.py` for release readability.

Algorithm: per-image-pair crossnobis-Mahalanobis distances on the 5ms x
38-bin neural PSTH grid, with LedoitWolf-shrunk noise covariance Sigma_hat
estimated per bin. Produces the (n_image, n_image, n_bin) RDM that B4
crossnobis loads via load_b4_crossnobis_rdm.

Library: scikit-learn LedoitWolf + numpy einsum. Deterministic on full
data; per-pair sub-sampling uses RNG_SEED=2026.

Contains lab-internal path conventions. Not actively maintained.
See data/b4_crossnobis_rdm.npz `_source_pipeline` metadata for provenance.
"""

"""Sprint v1.8.2 · Stage 1 of B4b · Recompute neural RDM(t) at paper_v4msb grid.

Path (b) of escalate B4b_bin_grid_mismatch.md (user authorized 2026-05-05):
build neural RDM(t) at 5 ms / 38 bin / 60-250 ms grid using paper_v4msb
reliability mask (V4 447 / MSB 428) and 993 NSD test stim, matching qa10
crossnobis-Mahalanobis method exactly.

Method (matches `qa10_dynamic_flow/scripts/rdm_and_rsa.py`):
  1. Load 1 ms raster per area, take post-onset window [0, 300) ms.
  2. Filter trials: fix_success & is_test & stim ∈ NSD 993 test set.
  3. Per-stim 2-fold split (floor(n/2) per fold, drop n_per_fold < 2).
  4. Re-bin 1 ms → 5 ms by mean (matching diag_c_drift_floor convention,
     factor 1000 → Hz).
  5. Slice eval window 60-250 ms → bin centers 62.5, ..., 247.5 (38 bins).
  6. Per-image fold means m1, m2 (n_image, n_unit, 38).
  7. Trial residuals (trial − fold mean) concat across (trial, time bin) →
     LedoitWolf shrinkage Σ̂ per area (B2 time-pooled).
  8. Per-bin Mahalanobis crossnobis:
        d²(i,j;t) = (m1ⁱ − m1ʲ)ᵀ Σ̂⁻¹ (m2ⁱ − m2ʲ) / n_unit
     fp16 triu vector per bin.
  9. Save with per-area Σ̂, shrinkage, rep_per_fold.

Output:
  explorations/records/paper_v4msb/data/rdm_t_5ms_38bin_447v4_428msb.npz

Wall-time est: 5-10 min CPU.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.covariance import LedoitWolf

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src"))

from analysis_codes.io import load_raster_h5_fast
from modern_neuro_encoder.utils.paper_v4msb_config import load_config
from modern_neuro_encoder.utils.schema_adapter import (
    load_nsd_image_split,
    load_reliability_mask,
    load_trial_record,
)

OUT_DIR = REPO_ROOT / "explorations/records/paper_v4msb/data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 2027
EVAL_WIN = (60, 250)            # ms post-onset, inclusive on both ends


def per_image_fold_mean_fast(trv, trial_idx, image_of_trial, n_image):
    """Vectorized per-image fold mean. trv (n_unit, n_trial, T_bin)."""
    n_unit, _, T_bin = trv.shape
    sub_trv = trv[:, trial_idx, :].transpose(1, 0, 2)   # (n_f, n_unit, T)
    out = np.zeros((n_image, n_unit, T_bin), dtype=np.float32)
    counts = np.zeros(n_image, dtype=np.int32)
    np.add.at(out, image_of_trial, sub_trv)
    np.add.at(counts, image_of_trial, 1)
    out /= np.maximum(counts[:, None, None], 1).astype(np.float32)
    return out, counts


def collect_residuals_and_lw(trv, fold1_idx, fold2_idx, image_of_trial_f1,
                             image_of_trial_f2, fold_means_f1, fold_means_f2):
    """LW shrinkage Σ̂ from residuals concat over (trial, time)."""
    n_unit, _, T_bin = trv.shape
    sub_f1 = trv[:, fold1_idx, :].transpose(1, 0, 2)
    sub_f2 = trv[:, fold2_idx, :].transpose(1, 0, 2)
    res_f1 = sub_f1 - fold_means_f1[image_of_trial_f1]
    res_f2 = sub_f2 - fold_means_f2[image_of_trial_f2]
    res_f1_flat = res_f1.transpose(0, 2, 1).reshape(-1, n_unit)
    res_f2_flat = res_f2.transpose(0, 2, 1).reshape(-1, n_unit)
    res_all = np.concatenate([res_f1_flat, res_f2_flat], axis=0)
    print(f"    LW input shape={res_all.shape}", flush=True)
    lw = LedoitWolf().fit(res_all.astype(np.float64))
    Sigma_hat = lw.covariance_
    shrinkage = float(lw.shrinkage_)
    print(f"    LW shrinkage = {shrinkage:.4f}", flush=True)
    Sigma_inv = solve(Sigma_hat, np.eye(n_unit), assume_a="pos")
    return Sigma_hat, Sigma_inv, shrinkage


def rdm_per_t_mahalanobis(m1, m2, Sigma_inv, n_unit):
    """Crossnobis-Mahalanobis RDM at one time bin → fp16 triu vector."""
    V = m2 @ Sigma_inv
    A = m1 @ V.T
    diag = np.diag(A)
    D = diag[:, None] + diag[None, :] - A - A.T
    D /= n_unit
    iu = np.triu_indices_from(D, k=1)
    return D[iu].astype(np.float16)


def bin_1ms_to_5ms_per_trial(raster_300):
    """raster_300: (n_unit, n_trial, 300) 1 ms → (n_unit, n_trial, 60) 5 ms in Hz.
    Matches `diag_c_drift_floor.bin_5ms` convention: mean over 5 ms × 1000."""
    nu, nt, T = raster_300.shape
    assert T == 300, f"expected 300 ms post-onset window, got {T}"
    return (raster_300.reshape(nu, nt, 60, 5).mean(axis=-1) * 1000.0).astype(np.float32)


def build_rdm_for_area(area_label: str, eval_bin_idx: np.ndarray, rng_seed: int):
    """End-to-end RDM build for one area.

    Returns dict with keys:
      rdm_triu (38, n_pair) fp16, sigma_hat (n_unit, n_unit) fp32,
      shrinkage float, n_unit int, image_stim_index, rep_per_fold (n_image,)
    """
    cfg = load_config()
    pre_onset = int(cfg.analysis.time.pre_onset_ms)
    rel = load_reliability_mask(area_label)
    pass_mask = rel["pass_mask"]
    n_unit_pre = pass_mask.sum()
    print(f"\n=== {area_label.upper()} ===", flush=True)
    print(f"  reliability pass_mask: {n_unit_pre} / {len(pass_mask)}", flush=True)

    # ---- load raster ----
    print("  Loading 1 ms raster...", flush=True)
    t0 = time.time()
    raster_full = load_raster_h5_fast(str(cfg.session.raster_h5(area_label.upper())))
    raster = raster_full[pass_mask][:, :, pre_onset:pre_onset + 300]
    n_unit = raster.shape[0]
    print(f"    raster: {raster.shape} ({raster.nbytes/1e9:.2f} GB), "
          f"{time.time()-t0:.1f}s", flush=True)
    assert n_unit == n_unit_pre

    # ---- trial filter to NSD 993 test set ----
    df = load_trial_record()
    fix = df["fix_success"].to_numpy()
    is_test = df["is_test"].to_numpy()
    stim_per_trial = df["stim_index"].to_numpy()

    split = load_nsd_image_split()
    nsd_test_stim = np.array(split["test_stim_index"])
    trial_mask = fix & is_test & np.isin(stim_per_trial, nsd_test_stim)
    test_trials = np.where(trial_mask)[0]
    test_stim_per_trial = stim_per_trial[test_trials]
    print(f"  test trials: {len(test_trials)}", flush=True)

    # ---- per-stim 2-fold split ----
    rng = np.random.default_rng(rng_seed)
    unique_stim = np.unique(test_stim_per_trial)
    unique_stim.sort()
    keep_stims = []
    fold1_global = []                                    # global trial indices
    fold2_global = []
    rep_per_fold_dict = {}
    for s in unique_stim:
        loc = np.where(test_stim_per_trial == s)[0]      # local idx in test_trials
        rng.shuffle(loc)
        cut = len(loc) // 2
        if cut < 2:
            continue
        fold1_global.extend(test_trials[loc[:cut]].tolist())
        fold2_global.extend(test_trials[loc[cut:2 * cut]].tolist())
        keep_stims.append(int(s))
        rep_per_fold_dict[int(s)] = cut
    keep_stims = np.array(sorted(keep_stims))
    fold1_idx = np.array(fold1_global)
    fold2_idx = np.array(fold2_global)
    n_image = len(keep_stims)
    print(f"  keep_stims = {n_image}, fold1 trials = {len(fold1_idx)}, "
          f"fold2 trials = {len(fold2_idx)}", flush=True)
    rep_dist = pd.Series(list(rep_per_fold_dict.values())).value_counts().sort_index()
    print(f"  rep_per_fold distribution: {dict(rep_dist)}", flush=True)
    rep_vec = np.array([rep_per_fold_dict[int(s)] for s in keep_stims], dtype=np.int32)

    # Map global trial idx → image index 0..n_image-1
    stim_to_image = {int(s): i for i, s in enumerate(keep_stims)}
    image_of_trial_f1 = np.array(
        [stim_to_image[int(stim_per_trial[ti])] for ti in fold1_idx], dtype=np.int64)
    image_of_trial_f2 = np.array(
        [stim_to_image[int(stim_per_trial[ti])] for ti in fold2_idx], dtype=np.int64)

    # ---- 1 ms → 5 ms binning per-trial ----
    print("  Binning 1 ms → 5 ms (Hz)...", flush=True)
    t0 = time.time()
    trv_5ms = bin_1ms_to_5ms_per_trial(raster)            # (n_unit, n_trial, 60)
    print(f"    trv_5ms: {trv_5ms.shape} ({trv_5ms.nbytes/1e9:.2f} GB), "
          f"{time.time()-t0:.1f}s", flush=True)
    del raster, raster_full
    import gc
    gc.collect()

    # Slice eval window 60-250 ms (38 bins) BEFORE fold-mean to save mem
    trv_eval = trv_5ms[:, :, eval_bin_idx]                # (n_unit, n_trial, 38)
    del trv_5ms
    gc.collect()
    print(f"    trv_eval (60-250ms): {trv_eval.shape}", flush=True)

    # ---- per-image fold means ----
    print("  Per-image fold mean × 2 folds...", flush=True)
    t0 = time.time()
    m1, c1 = per_image_fold_mean_fast(trv_eval, fold1_idx, image_of_trial_f1, n_image)
    m2, c2 = per_image_fold_mean_fast(trv_eval, fold2_idx, image_of_trial_f2, n_image)
    print(f"    m1 {m1.shape}, m2 {m2.shape} in {time.time()-t0:.1f}s", flush=True)
    assert (c1 >= 2).all() and (c2 >= 2).all(), "Some image has <2 reps in a fold"

    # ---- LW Σ̂ from residuals concat over (trial, eval bin) ----
    print("  Ledoit-Wolf Σ̂ on residuals (eval-window pooled)...", flush=True)
    t0 = time.time()
    Sigma_hat, Sigma_inv, shrinkage = collect_residuals_and_lw(
        trv_eval, fold1_idx, fold2_idx,
        image_of_trial_f1, image_of_trial_f2, m1, m2)
    print(f"    LW done in {time.time()-t0:.1f}s", flush=True)

    del trv_eval
    gc.collect()

    # ---- per-bin Mahalanobis RDM ----
    n_pair = n_image * (n_image - 1) // 2
    n_bin = m1.shape[2]
    print(f"  RDM(t) Mahalanobis × {n_bin} bins, n_pair={n_pair:,}", flush=True)
    t0 = time.time()
    rdm_triu = np.zeros((n_bin, n_pair), dtype=np.float16)
    for tb in range(n_bin):
        rdm_triu[tb] = rdm_per_t_mahalanobis(
            m1[:, :, tb].astype(np.float64),
            m2[:, :, tb].astype(np.float64),
            Sigma_inv, n_unit)
        if (tb + 1) % 10 == 0:
            print(f"    bin {tb+1}/{n_bin}", flush=True)
    print(f"  RDM(t) done in {time.time()-t0:.1f}s", flush=True)

    # diagnostics
    mean_per_t = rdm_triu.astype(np.float32).mean(axis=1)
    print(f"  mean off-diag d²(t): min={mean_per_t.min():.4f}, "
          f"max={mean_per_t.max():.4f}", flush=True)
    if not np.isfinite(rdm_triu.astype(np.float32)).all():
        raise RuntimeError(f"{area_label} RDM has non-finite values")

    return {
        "rdm_triu": rdm_triu,
        "sigma_hat": Sigma_hat.astype(np.float32),
        "shrinkage": shrinkage,
        "n_unit": int(n_unit),
        "image_stim_index": keep_stims,
        "rep_per_fold": rep_vec,
    }


def main():
    print("=" * 72)
    print("Sprint v1.8.2 B4b Stage 1 · Recompute neural RDM(t) at 5 ms / 38 bin")
    print("=" * 72)
    t_total = time.time()

    # bin centers for 5 ms grid: 2.5, 7.5, ..., 297.5 (60 bins for 0-300 ms)
    bin_centers_full = np.arange(2.5, 300.0, 5.0, dtype=np.float32)
    eval_mask = (bin_centers_full >= EVAL_WIN[0]) & (bin_centers_full <= EVAL_WIN[1])
    eval_bin_idx = np.where(eval_mask)[0]
    bin_centers_eval = bin_centers_full[eval_bin_idx]
    assert len(bin_centers_eval) == 38, (
        f"expected 38 bins for 60-250ms eval, got {len(bin_centers_eval)}: "
        f"{bin_centers_eval}")
    print(f"\n5 ms eval bin centers (n=38): {bin_centers_eval[0]} ... "
          f"{bin_centers_eval[-1]} ms", flush=True)
    print(f"eval_bin_idx in 60-bin frame: {eval_bin_idx[0]}..{eval_bin_idx[-1]}",
          flush=True)

    # Build per-area
    res_v4 = build_rdm_for_area("v4", eval_bin_idx, RNG_SEED)
    res_msb = build_rdm_for_area("msb", eval_bin_idx, RNG_SEED)

    # Sanity: same image set
    assert np.array_equal(res_v4["image_stim_index"], res_msb["image_stim_index"]), (
        "V4 and MSB have different keep_stim sets")
    image_stim_index = res_v4["image_stim_index"]
    n_image = len(image_stim_index)
    n_pair_expected = n_image * (n_image - 1) // 2
    print(f"\nUnified image set: n_image={n_image}, n_pair={n_pair_expected:,}",
          flush=True)
    assert res_v4["rdm_triu"].shape == (38, n_pair_expected)
    assert res_msb["rdm_triu"].shape == (38, n_pair_expected)
    if n_image != 993:
        print(f"  WARN: n_image={n_image} != 993 (some test stim dropped)",
              flush=True)

    # Save
    out_path = OUT_DIR / "rdm_t_5ms_38bin_447v4_428msb.npz"
    print(f"\nSaving {out_path}", flush=True)
    np.savez_compressed(
        out_path,
        rdm_v4_triu=res_v4["rdm_triu"],
        rdm_msb_triu=res_msb["rdm_triu"],
        bin_centers_ms=bin_centers_eval.astype(np.float32),
        image_stim_index=image_stim_index.astype(np.int32),
        rep_per_fold=res_v4["rep_per_fold"].astype(np.int32),
        sigma_hat_v4=res_v4["sigma_hat"],
        sigma_hat_msb=res_msb["sigma_hat"],
        shrinkage_v4=np.float64(res_v4["shrinkage"]),
        shrinkage_msb=np.float64(res_msb["shrinkage"]),
        n_v4_unit=int(res_v4["n_unit"]),
        n_msb_unit=int(res_msb["n_unit"]),
        rng_seed=RNG_SEED,
        eval_window_ms=np.array(EVAL_WIN, dtype=np.int32),
    )
    sz_mb = out_path.stat().st_size / 1e6
    print(f"  saved {out_path.name} ({sz_mb:.1f} MB)", flush=True)

    # final sanity
    assert 0.0 <= res_v4["shrinkage"] <= 0.5, (
        f"V4 shrinkage out of plausible range: {res_v4['shrinkage']}")
    assert 0.0 <= res_msb["shrinkage"] <= 0.5, (
        f"MSB shrinkage out of plausible range: {res_msb['shrinkage']}")

    print(f"\nTotal: {(time.time() - t_total)/60:.2f} min", flush=True)
    print("\n[summary]")
    print(f"  V4: n_unit={res_v4['n_unit']}, shrinkage={res_v4['shrinkage']:.4f}")
    print(f"  MSB: n_unit={res_msb['n_unit']}, shrinkage={res_msb['shrinkage']:.4f}")
    print(f"  rdm shape per area: (38, {n_pair_expected})")


if __name__ == "__main__":
    main()
