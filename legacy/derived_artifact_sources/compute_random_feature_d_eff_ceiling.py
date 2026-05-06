"""LEGACY: paper Stage 1 sprint history. Source for derived artifact
t1a_d_eff_traj_v4.npz.

Renamed from sprint internal name
`scripts/sprint_v16/t1a_control2_random_feature_Deff.py` for release readability.

Algorithm: per-unit ridge (alpha=100) on RF-pool random Gaussian features
(seed=42), train/test split. Outputs the per-bin D_eff trajectory of test
predictions; the median over the eval window is the architectural ceiling
(D_eff_random_test ~= 215, the v4msb T1-A control-2 anchor).

Library: sklearn Ridge. Deterministic.

Contains lab-internal path conventions. Not actively maintained.
See data/t1a_d_eff_traj_v4.npz `_source_pipeline` metadata for provenance.
"""

"""T1-A control-2: random-feature D_eff architectural ceiling.

Same readout pipeline as T1-A control-1 (V4, frozen QA9 RF, per-unit ridge
alpha=100, 60-bin multi-output) but features replaced with:
  rng = numpy default_rng(seed=42); X = rng.standard_normal((10000, 768, 27, 27))
to match DINOv3 b07 spatial size.

Same train/test split as M3 K=32.

Compute:
  D_eff_random_train, D_eff_random_test
  r_random_test_med (sanity — should be ≈ 0)

Output: results/T1A_control2_random_feature_Deff.{json,npz}
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src"))

from modern_neuro_encoder.utils.schema_adapter import (
    load_nsd_image_split, load_per_stim_psth_5ms, load_rf_params,
)

OUT_DIR = REPO_ROOT / "explorations/records/paper_v4msb/results"
VERDICTS_DIR = REPO_ROOT / "docs/thinking/sprint_v16/verdicts"

EVAL_WIN = (60, 200)
ALPHA = 100.0
RNG_SEED = 42
H_SPATIAL = 27
W_SPATIAL = 27
N_CH = 768


def make_gaussian_rf_pool(rf_params, H=27, W=27):
    mu_h_deg = rf_params["mu_h_deg"]
    mu_w_deg = rf_params["mu_w_deg"]
    sigma_iso = rf_params["sigma_iso_deg"]
    nsd_deg_raw = rf_params.get("nsd_deg", 8.4)
    if hasattr(nsd_deg_raw, "ndim"):
        fov = float(np.atleast_1d(nsd_deg_raw).flatten()[0])
    else:
        fov = float(nsd_deg_raw)
    estimable = rf_params["estimable"]
    mu_h = (mu_h_deg + fov / 2) / fov
    mu_w = (mu_w_deg + fov / 2) / fov
    sigma = sigma_iso / fov
    if (~estimable).any():
        mu_h[~estimable] = mu_h[estimable].mean()
        mu_w[~estimable] = mu_w[estimable].mean()
        sigma[~estimable] = np.median(sigma[estimable])
    mu_h = np.clip(mu_h, 0.05, 0.95); mu_w = np.clip(mu_w, 0.05, 0.95)
    sigma = np.clip(sigma, 0.03, 0.5)
    n_unit = len(mu_h)
    h_grid = (np.arange(H) + 0.5) / H; w_grid = (np.arange(W) + 0.5) / W
    Hg, Wg = np.meshgrid(h_grid, w_grid, indexing="ij")
    masks = np.zeros((n_unit, H, W), dtype=np.float32)
    for n in range(n_unit):
        d2 = ((Hg - mu_h[n]) ** 2 + (Wg - mu_w[n]) ** 2) / max(sigma[n] ** 2, 1e-6)
        m = np.exp(-0.5 * d2); s = m.sum()
        if s > 0:
            m = m / s
        masks[n] = m.astype(np.float32)
    return masks


def D_eff_from_predictions(pred):
    n_unit, n_image, n_bin = pred.shape
    out = np.zeros(n_bin)
    for t in range(n_bin):
        x = pred[:, :, t]
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True); sd[sd == 0] = 1
        x_z = (x - mu) / sd
        C = x_z @ x_z.T / max(n_image - 1, 1)
        evals = np.linalg.eigvalsh(0.5 * (C + C.T))
        evals = np.clip(np.sort(evals)[::-1], 0, None)
        s1 = evals.sum(); s2 = (evals ** 2).sum()
        out[t] = (s1 * s1) / max(s2, 1e-12)
    return out


def per_unit_per_bin_r(y_true, y_pred):
    n_unit, n_image, n_bin = y_true.shape
    out = np.zeros((n_unit, n_bin))
    for u in range(n_unit):
        for t in range(n_bin):
            a = y_true[u, :, t]; b = y_pred[u, :, t]
            am = a - a.mean(); bm = b - b.mean()
            denom = np.sqrt((am ** 2).sum() * (bm ** 2).sum())
            out[u, t] = (am * bm).sum() / max(denom, 1e-12)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VERDICTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading neural V4 PSTH for split alignment...")
    psth_full, unique_stim, bc, _ = load_per_stim_psth_5ms(common_stim_only_test=False)
    bc = np.asarray(bc, dtype=np.float32)
    v4_full = psth_full["v4"]
    n_unit = v4_full.shape[0]; n_bin = v4_full.shape[2]

    nsd_split = load_nsd_image_split()
    train_stim = np.array(nsd_split["train_stim_index"])
    test_stim = np.array(nsd_split["test_stim_index"])
    common_train = np.intersect1d(unique_stim, train_stim)
    common_test = np.intersect1d(unique_stim, test_stim)
    stim_to_idx = {int(s): i for i, s in enumerate(unique_stim)}
    train_axis = np.array([stim_to_idx[int(s)] for s in common_train])
    test_axis = np.array([stim_to_idx[int(s)] for s in common_test])
    Y_train = v4_full[:, train_axis, :]
    Y_test = v4_full[:, test_axis, :]
    n_train_img = Y_train.shape[1]; n_test_img = Y_test.shape[1]
    n_total_img = n_train_img + n_test_img
    print(f"  n_train={n_train_img}, n_test={n_test_img}, total={n_total_img}")

    rf = load_rf_params("v4")
    masks = make_gaussian_rf_pool(rf, H=H_SPATIAL, W=W_SPATIAL)

    print(f"Generating random features (seed={RNG_SEED}, shape "
          f"({n_total_img}, {N_CH}, {H_SPATIAL}, {W_SPATIAL}), fp16)...")
    rng = np.random.default_rng(RNG_SEED)
    t0 = time.time()
    # generate per-image-batch to avoid 21 GB peak (10500 GB if fp32)
    feat = np.zeros((n_total_img, N_CH, H_SPATIAL, W_SPATIAL), dtype=np.float16)
    BATCH_GEN = 500
    for s in range(0, n_total_img, BATCH_GEN):
        e = min(s + BATCH_GEN, n_total_img)
        feat[s:e] = rng.standard_normal((e - s, N_CH, H_SPATIAL, W_SPATIAL)).astype(np.float16)
    print(f"  random feat {feat.shape} {feat.dtype}  ({time.time()-t0:.1f}s, {feat.nbytes/1e9:.2f}GB)")

    # Split into train + test using same axis ordering as control-1
    feat_train = feat[:n_train_img]
    feat_test = feat[n_train_img:n_train_img + n_test_img]
    del feat

    print("Streaming RF-pool random features...")
    t0 = time.time()
    IMG_BATCH = 256
    X_train = np.zeros((n_train_img, n_unit, N_CH), dtype=np.float16)
    X_test = np.zeros((n_test_img, n_unit, N_CH), dtype=np.float16)
    for b_start in range(0, n_train_img, IMG_BATCH):
        b_end = min(b_start + IMG_BATCH, n_train_img)
        chunk = feat_train[b_start:b_end].astype(np.float32)
        X_train[b_start:b_end] = np.einsum("bchw,nhw->bnc", chunk, masks).astype(np.float16)
    for b_start in range(0, n_test_img, IMG_BATCH):
        b_end = min(b_start + IMG_BATCH, n_test_img)
        chunk = feat_test[b_start:b_end].astype(np.float32)
        X_test[b_start:b_end] = np.einsum("bchw,nhw->bnc", chunk, masks).astype(np.float16)
    del feat_train, feat_test
    print(f"  pooled X_train {X_train.shape}, X_test {X_test.shape} ({time.time()-t0:.1f}s)")

    print(f"Per-unit ridge (alpha={ALPHA}) — predict on train + test...")
    pred_train = np.zeros((n_unit, n_train_img, n_bin), dtype=np.float32)
    pred_test = np.zeros((n_unit, n_test_img, n_bin), dtype=np.float32)
    t0 = time.time()
    for u in range(n_unit):
        X_tr_u = X_train[:, u, :].astype(np.float32)
        X_te_u = X_test[:, u, :].astype(np.float32)
        Y_tr_u = Y_train[u, :, :]
        ridge = Ridge(alpha=ALPHA, fit_intercept=True)
        ridge.fit(X_tr_u, Y_tr_u)
        pred_train[u] = ridge.predict(X_tr_u).astype(np.float32)
        pred_test[u] = ridge.predict(X_te_u).astype(np.float32)
        if (u + 1) % 100 == 0 or u + 1 == n_unit:
            print(f"  unit {u+1}/{n_unit} ({time.time()-t0:.1f}s)")
    del X_train, X_test

    print("Computing per-(unit, bin) r and D_eff ...")
    r_test = per_unit_per_bin_r(Y_test, pred_test)
    eval_mask = (bc >= EVAL_WIN[0]) & (bc <= EVAL_WIN[1])
    r_test_med_raw = float(np.nanmedian(r_test[:, eval_mask]))

    D_eff_train_traj = D_eff_from_predictions(pred_train)
    D_eff_test_traj = D_eff_from_predictions(pred_test)
    D_eff_train_med = float(np.median(D_eff_train_traj[eval_mask]))
    D_eff_test_med = float(np.median(D_eff_test_traj[eval_mask]))

    summary = {
        "alpha_ridge": ALPHA,
        "rng_seed": RNG_SEED,
        "feature_shape": [n_total_img, N_CH, H_SPATIAL, W_SPATIAL],
        "eval_window_ms": list(EVAL_WIN),
        "r_random_test_med": r_test_med_raw,
        "D_eff_random_train": D_eff_train_med,
        "D_eff_random_test": D_eff_test_med,
        "interpretation": ("D_eff_random_test is the architectural ceiling: how high D_eff can climb "
                           "from the readout pipeline alone (frozen RF + ridge alpha=100) when given "
                           "no real signal. Compare to T1-A unconstrained ridge D_eff = 64.68 to judge "
                           "whether DINOv3 ridge result is real signal vs architectural artifact."),
    }
    np.savez_compressed(
        OUT_DIR / "T1A_control2_random_feature_Deff.npz",
        bc=bc, r_test=r_test,
        D_eff_train_traj=D_eff_train_traj, D_eff_test_traj=D_eff_test_traj,
    )
    (OUT_DIR / "T1A_control2_random_feature_Deff.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(f"\n=== T1-A control-2 results ===")
    print(f"  r_random_test_med    : {r_test_med_raw:.4f} (should be ≈ 0)")
    print(f"  D_eff_random_train   : {D_eff_train_med:.2f}")
    print(f"  D_eff_random_test    : {D_eff_test_med:.2f}")

    verdict = {
        "task_id": "T1-A-control-2",
        "status": "pass",
        "key_numbers": summary,
        "abstract_impact": "feeds_decision_matrix",
        "escalate": False,
    }
    (VERDICTS_DIR / "T1-A-control-2.json").write_text(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
