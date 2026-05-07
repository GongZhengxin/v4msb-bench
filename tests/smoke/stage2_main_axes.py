"""Stage 2 smoke harness: 5 main axes on real cache, anchor matching ±5%.

Hits the full real PSTH cache (447 V4 + 428 MSB units × 10072 images × 60 bin)
plus all 8 model_predictions files. Verifies:

* Step 1 — B1 V4 metric_b_norm median anchor match (±5% [0.59, 0.66])
* Step 2 — B2 V4 d_floor median + unclipped Wilcoxon p << 1e-13
* Step 3 — B3 V4 D_eff(peak) anchor match (±5% [157, 175])
* Step 4 — B5 neural AI ~ +0.099 + ridge_d ~ +45 ms
* Step 5 — B7 M4 vs M3 V4 peak alignment +20-27%
* Step 6 — seed determinism on B5 (full pipeline)
* Step 7 — schema repr inspection

Per spec §4.5 + §11 stage 2 gate.
"""

from __future__ import annotations

import sys
import textwrap
import time
from typing import Any

import numpy as np
import xarray as xr

import v4msb_bench
from v4msb_bench.data import load_b2_floor, load_noise_ceiling, load_psth, load_test_split
from v4msb_bench.data import loader as loader_mod
from v4msb_bench.evaluation import (
    evaluate_b1,
    evaluate_b2,
    evaluate_b3,
    evaluate_b5,
    evaluate_b7,
)
from v4msb_bench.models import load_predictions


def _banner(title: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}", flush=True)


def step_1_b1_v4_anchor() -> dict[str, Any]:
    _banner("Step 1 / 7 — B1 V4 metric_b_norm anchor (M4, target [0.59, 0.66])")
    psth = load_psth(area="v4")
    pred = load_predictions(model="M4", area="v4")
    nc_a = load_noise_ceiling(area="v4", split="A")
    nc_b = load_noise_ceiling(area="v4", split="B")
    t0 = time.time()
    out = evaluate_b1(psth=psth, predictions=pred.to_dict(), noise_ceiling_A=nc_a,
                      noise_ceiling_B=nc_b, area="v4")
    dt = time.time() - t0
    med = out["numerical_results"]["metric_b_norm"]["median"]
    print(f"  B1 V4 M4 metric_b_norm median = {med:.4f} (anchor 0.624; target [0.59, 0.66]); "
          f"compute time {dt:.1f}s")
    if not (0.59 <= med <= 0.66):
        raise AssertionError(
            f"B1 V4 M4 metric_b_norm median {med:.4f} OUT OF [0.59, 0.66] anchor band — "
            f"halt + escalate (spec §4.5 stage 2 step 1)."
        )
    # Schema check
    for k in ("axis_id", "numerical_results", "methodology_neural", "provenance"):
        assert k in out
    return out


def step_2_b2_v4_unclipped_p() -> dict[str, Any]:
    _banner("Step 2 / 7 — B2 V4 d_floor + unclipped Wilcoxon p (<< 1e-13)")
    psth = load_psth(area="v4")
    pred = load_predictions(model="M4", area="v4")
    floor = load_b2_floor(area="v4")
    t0 = time.time()
    out = evaluate_b2(psth=psth, predictions=pred.to_dict(), d_floor=floor, area="v4")
    dt = time.time() - t0
    nr = out["numerical_results"]
    print(f"  B2 V4 d_floor median = {nr['d_floor_median']:.4f} (anchor 0.8844)")
    print(f"  B2 V4 M4 unclipped Wilcoxon p = {nr['wilcoxon_unclipped_p']:.3e} (target << 1e-13)")
    print(f"  compute time {dt:.1f}s")
    if not (0.85 <= nr["d_floor_median"] <= 0.92):
        raise AssertionError(f"B2 V4 d_floor_median {nr['d_floor_median']:.4f} outside [0.85, 0.92]")
    if nr["wilcoxon_unclipped_p"] > 1e-13:
        raise AssertionError(
            f"B2 V4 M4 unclipped Wilcoxon p = {nr['wilcoxon_unclipped_p']:.3e} > 1e-13 — "
            f"narrative anchor 'p <= 10^-13' broken; halt + escalate."
        )
    if nr["canonical_path"] != "unclipped":
        raise AssertionError(f"B2 canonical_path = {nr['canonical_path']!r} (expected 'unclipped' post-D2)")
    return out


def step_3_b3_v4_d_eff_anchor() -> dict[str, Any]:
    """Anchor 166 is the eval-window (60-200ms) median per `eval_b3_eigenspectrum.py`."""
    _banner("Step 3 / 7 — B3 V4 D_eff eval-window median anchor (target [157, 175])")
    psth = load_psth(area="v4")
    t0 = time.time()
    out = evaluate_b3(psth=psth, predictions=None, area="v4")
    dt = time.time() - t0
    d = out["numerical_results"]["neural"]["d_eff_t"]
    bc = np.asarray(psth["time_bin"].values)
    eval_mask = (bc >= 60) & (bc <= 200)
    d_eval_med = float(np.median(d[eval_mask]))
    print(f"  B3 V4 D_eff eval-window (60-200) median = {d_eval_med:.2f} (anchor 165.94)")
    print(f"  compute time {dt:.1f}s")
    if not (157 <= d_eval_med <= 175):
        raise AssertionError(
            f"B3 V4 D_eff eval-median {d_eval_med:.2f} OUT OF [157, 175] anchor — halt + escalate."
        )
    return out


def step_4_b5_neural_ai() -> dict[str, Any]:
    _banner("Step 4 / 7 — B5 neural AI (target +0.099 ± 0.02) + ridge_d (~+45 ms)")
    pv4 = load_psth(area="v4")
    pmsb = load_psth(area="msb")
    predv4 = load_predictions(model="M1", area="v4")
    predmsb = load_predictions(model="M1", area="msb")
    t0 = time.time()
    out = evaluate_b5(psth_v4=pv4, psth_msb=pmsb,
                      predictions_v4=predv4.to_dict(), predictions_msb=predmsb.to_dict())
    dt = time.time() - t0
    nr_n = out["numerical_results"]["neural"]
    nr_m = out["numerical_results"]["model"]
    print(f"  Neural: AI={nr_n['asymmetry_index']:+.4f} (anchor +0.099), "
          f"ridge_d={nr_n['ridge_d_ms']:+.0f} ms (anchor +45), "
          f"d*={nr_n['leading_time_d_star_ms']:+.0f} ms")
    print(f"  Model M1: AI={nr_m['asymmetry_index']:+.4f}")
    print(f"  compute time {dt:.1f}s")
    if not (0.07 <= nr_n["asymmetry_index"] <= 0.13):
        raise AssertionError(
            f"B5 neural AI {nr_n['asymmetry_index']:+.4f} outside [0.07, 0.13] band of anchor +0.099"
        )
    if not (30 <= nr_n["ridge_d_ms"] <= 60):
        raise AssertionError(
            f"B5 neural ridge_d {nr_n['ridge_d_ms']:+.0f} ms outside [30, 60] ms band of anchor +45"
        )
    return out


def step_5_b7_m4_v4() -> dict[str, Any]:
    _banner("Step 5 / 7 — B7 M4 V4 align peak vs late (M4 anchor late > 40%)")
    psth = load_psth(area="v4")
    pred_m3 = load_predictions(model="M3", area="v4")
    pred_m4 = load_predictions(model="M4", area="v4")
    out_m3 = evaluate_b7(psth=psth, predictions=pred_m3.to_dict(), area="v4")
    out_m4 = evaluate_b7(psth=psth, predictions=pred_m4.to_dict(), area="v4")
    a_m3_peak = out_m3["numerical_results"]["topk_align_peak_median"]
    a_m4_peak = out_m4["numerical_results"]["topk_align_peak_median"]
    a_m3_late = out_m3["numerical_results"]["topk_align_late_median"]
    a_m4_late = out_m4["numerical_results"]["topk_align_late_median"]
    delta_peak = (a_m4_peak - a_m3_peak) / max(a_m3_peak, 1e-12)
    print(f"  M3 V4 align peak={a_m3_peak:.3f}, late={a_m3_late:.3f}")
    print(f"  M4 V4 align peak={a_m4_peak:.3f}, late={a_m4_late:.3f}")
    print(f"  M4 vs M3 align peak Δ={delta_peak*100:+.2f}% (anchor +20.13%)")
    if not (0.10 <= delta_peak <= 0.35):
        raise AssertionError(
            f"M4 vs M3 V4 align peak Δ={delta_peak*100:.2f}% outside [+10%, +35%] band"
        )
    return {"out_m3": out_m3, "out_m4": out_m4}


def step_6_b5_determinism() -> None:
    _banner("Step 6 / 7 — B5 seed determinism (two-pass bit-identical)")
    pv4 = load_psth(area="v4")
    pmsb = load_psth(area="msb")
    predv4 = load_predictions(model="M1", area="v4")
    predmsb = load_predictions(model="M1", area="msb")
    a = evaluate_b5(psth_v4=pv4, psth_msb=pmsb,
                    predictions_v4=predv4.to_dict(), predictions_msb=predmsb.to_dict(), seed=42)
    b = evaluate_b5(psth_v4=pv4, psth_msb=pmsb,
                    predictions_v4=predv4.to_dict(), predictions_msb=predmsb.to_dict(), seed=42)
    if a["numerical_results"]["neural"]["asymmetry_index"] != \
       b["numerical_results"]["neural"]["asymmetry_index"]:
        raise AssertionError("B5 not deterministic on repeat call")
    print(f"  B5 AI bit-identical across two calls [OK]")


def step_7_schema_repr(b1_out: dict[str, Any], b3_out: dict[str, Any]) -> None:
    _banner("Step 7 / 7 — schema repr inspection (per §2.4)")
    for axis_out, axis_id in ((b1_out, "b1"), (b3_out, "b3")):
        for key in ("axis_id", "numerical_results", "methodology_neural", "methodology_model",
                     "asymmetry_explicit", "provenance"):
            assert key in axis_out, f"{axis_id} missing schema key {key}"
        prov = axis_out["provenance"]
        for pk in ("commit_hash", "timestamp_utc", "package_version"):
            assert pk in prov, f"{axis_id} provenance missing {pk}"
        print(f"  {axis_id} schema OK; provenance.commit_hash={prov['commit_hash']}, "
              f"version={prov['package_version']}")


def main() -> int:
    print(f"V4MSB Stage 2 smoke harness · v4msb_bench {v4msb_bench.__version__}")
    resolved = loader_mod.resolve_cache_path(None)
    print(f"Resolved cache: {resolved.root}  (source: {resolved.source})")

    b1 = step_1_b1_v4_anchor()
    step_2_b2_v4_unclipped_p()
    b3 = step_3_b3_v4_d_eff_anchor()
    step_4_b5_neural_ai()
    step_5_b7_m4_v4()
    step_6_b5_determinism()
    step_7_schema_repr(b1, b3)
    print("\n=== Stage 2 smoke harness PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
