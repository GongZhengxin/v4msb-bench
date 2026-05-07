"""``v4msb-bench-quick`` — reviewer cold-start verification (<300 s wall clock).

The goal is to give a reviewer a 5-minute confidence pass that the cache is
intact and the four most diagnostic numbers reproduce within tolerance of the
paper anchors. We skip T1-B (raster path, ~305 s on its own) per design — that
slot is covered by ``v4msb-bench-reproduce-supp``.

Steps (all timed):
    1. ``load_psth(area="v4")``                        — 5 s smoke
    2. ``evaluate_b1`` (V4, M4) metric_b_norm median   — anchor 0.624
    3. ``evaluate_b5`` neural asymmetry index          — anchor +0.0989
    4. ``evaluate_b7`` (V4, M4) topk_align_peak median — anchor 0.461
    5. ``evaluate_b6`` lens-3c MSB top-1 (sender asymm) — anchor [1, 1, 1, 1]

Exit codes:
    0 — all 4 axis checks PASS
    1 — at least one axis check FAIL
    2 — cache could not be resolved (FileNotFoundError before any axis runs)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from typing import Any

# We deliberately keep imports near the top for clean "couldn't find module"
# errors during install validation. Heavy numerical imports happen inside
# ``main`` once the cache has been resolved.


def _banner(title: str) -> None:
    bar = "=" * 64
    print(f"\n{bar}\n{title}\n{bar}", flush=True)


def _format_table(rows: list[dict[str, str]]) -> str:
    """ASCII monospace summary table — colorless, clipboard-friendly."""
    cols = ["step", "metric", "observed", "anchor", "band", "verdict", "dt_s"]
    widths = {c: max(len(c), max(len(r[c]) for r in rows)) for c in cols}
    line = "+".join("-" * (widths[c] + 2) for c in cols)
    line = f"+{line}+"
    header = "|".join(f" {c.upper():<{widths[c]}} " for c in cols)
    header = f"|{header}|"
    out = [line, header, line]
    for r in rows:
        body = "|".join(f" {r[c]:<{widths[c]}} " for c in cols)
        out.append(f"|{body}|")
    out.append(line)
    return "\n".join(out)


def _band_str(lo: float, hi: float) -> str:
    return f"[{lo:.4f}, {hi:.4f}]"


def main(argv: list[str] | None = None) -> int:  # noqa: C901 (linear flow)
    parser = argparse.ArgumentParser(
        prog="v4msb-bench-quick",
        description=(
            "Reviewer cold-start: 5-minute, 4-axis sanity check on the V4+MSB "
            "benchmark cache. Exits 0 on PASS."
        ),
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help=(
            "Cache root override. Defaults to V4MSB_BENCH_CACHE env var, then "
            "~/.v4msb_bench/cache/ (see loader.resolve_cache_path)."
        ),
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help=(
            "Disable color in output. Currently a no-op (output is colorless "
            "by default); kept for forward-compat with terminal-aware mode."
        ),
    )
    args = parser.parse_args(argv)

    t_total_start = time.time()

    # ---- Step 0: resolve cache up front so we fail fast with the canonical
    # multi-tier help message before importing any heavy numerical modules.
    try:
        from v4msb_bench.data.loader import resolve_cache_path

        resolved = resolve_cache_path(args.cache)
    except FileNotFoundError as exc:
        print("ERROR — cache not resolved.", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2

    print(f"v4msb-bench-quick · cache = {resolved.root}  (source: {resolved.source})")

    # Heavy imports deferred until cache is OK.
    import numpy as np  # noqa: F401  (used downstream in caller code via xarray)

    from v4msb_bench.data import load_noise_ceiling, load_psth
    from v4msb_bench.evaluation import evaluate_b1, evaluate_b5, evaluate_b6, evaluate_b7
    from v4msb_bench.models import load_predictions

    rows: list[dict[str, str]] = []
    failures: list[str] = []

    cache_kw = {"cache_path": str(resolved.root)}
    # Cache the V4-M4 predictions across steps 2 and 4 to avoid duplicate IO.
    pred_v4_m4: Any = None

    # ---- Step 1: load_psth V4 smoke -------------------------------------------------
    _banner("Step 1 / 5  load_psth(area='v4')")
    t0 = time.time()
    try:
        psth_v4 = load_psth(**cache_kw, area="v4")
        psth_msb = load_psth(**cache_kw, area="msb")
        n_unit_v4 = int(psth_v4.shape[0])
        dt = time.time() - t0
        print(f"  V4 PSTH shape = {tuple(psth_v4.shape)} (n_unit_v4={n_unit_v4})")
        print(f"  MSB PSTH shape = {tuple(psth_msb.shape)}; loaded in {dt:.1f} s")
        rows.append({
            "step": "1",
            "metric": "load_psth(v4) shape",
            "observed": f"{tuple(psth_v4.shape)}",
            "anchor": "(447, 10072, 60)",
            "band": "==",
            "verdict": "PASS" if tuple(psth_v4.shape) == (447, 10072, 60) else "FAIL",
            "dt_s": f"{dt:.1f}",
        })
        if rows[-1]["verdict"] == "FAIL":
            failures.append("step 1 (load_psth) — V4 shape mismatch, cache stale?")
    except Exception as exc:
        dt = time.time() - t0
        print(f"  ERROR in load_psth: {exc}", file=sys.stderr)
        traceback.print_exc()
        rows.append({
            "step": "1", "metric": "load_psth(v4)", "observed": "EXC",
            "anchor": "(447, 10072, 60)", "band": "==", "verdict": "FAIL",
            "dt_s": f"{dt:.1f}",
        })
        failures.append(f"step 1 (load_psth) — exception: {type(exc).__name__}")
        # Subsequent steps cannot proceed without psth.
        return _final_report(rows, failures, t_total_start)

    # ---- Pre-flight: verify all 3 needed prediction files present.
    # Lite tarball ships M1+M4 only; missing M2/M3/etc. is OK here. But if any
    # of M1_v4, M1_msb, M4_v4 is missing, surface the v4msb-bench-download hint
    # cleanly with exit code 2 rather than letting each step crash with a wall
    # of traceback.
    # quick_verify minimum prediction set (audit trail kept in sync with
    # src/v4msb_bench/cli/prepare_snapshot.py::HYBRID_PREDICTION_FILES).
    from pathlib import Path as _Path
    _needed = [("M1", "v4"), ("M1", "msb"), ("M4", "v4")]
    _missing = [
        f"{m.lower()}_{a}.npz" for m, a in _needed
        if not (_Path(resolved.root) / "model_predictions" / f"{m.lower()}_{a}.npz").exists()
    ]
    if _missing:
        print("", file=sys.stderr)
        print(f"ERROR -- {len(_missing)} prediction file(s) missing from cache:", file=sys.stderr)
        for fname in _missing:
            print(f"    {fname}", file=sys.stderr)
        print("", file=sys.stderr)
        print("These are NOT shipped in the lite release tarball (~250 MB).", file=sys.stderr)
        print("To download from HuggingFace before running quick_verify:", file=sys.stderr)
        print("    v4msb-bench-download --target ./data/dev_cache/", file=sys.stderr)
        print("    export V4MSB_BENCH_CACHE=./data/dev_cache/", file=sys.stderr)
        print("    v4msb-bench-quick", file=sys.stderr)
        print("", file=sys.stderr)
        print("See README.md 'Reviewer Setup' for the 2-step lite + download flow.",
              file=sys.stderr)
        return 2

    # ---- Step 2: B1 V4 M4 metric_b_norm median ------------------------------------
    _banner("Step 2 / 5  evaluate_b1(V4, M4) metric_b_norm.median")
    t0 = time.time()
    try:
        pred_v4_m4 = load_predictions(**cache_kw, model="M4", area="v4")
        nc_a_v4 = load_noise_ceiling(**cache_kw, area="v4", split="A")
        nc_b_v4 = load_noise_ceiling(**cache_kw, area="v4", split="B")
        out_b1 = evaluate_b1(
            psth=psth_v4,
            predictions=pred_v4_m4.to_dict(),
            noise_ceiling_A=nc_a_v4,
            noise_ceiling_B=nc_b_v4,
            area="v4",
        )
        b1_med = float(out_b1["numerical_results"]["metric_b_norm"]["median"])
        dt = time.time() - t0
        lo, hi = 0.50, 0.75
        verdict = "PASS" if lo <= b1_med <= hi else "FAIL"
        print(
            f"  B1 V4 M4 metric_b_norm median = {b1_med:.4f} "
            f"(anchor 0.624; band [{lo}, {hi}]); compute {dt:.1f} s"
        )
        rows.append({
            "step": "2",
            "metric": "B1 V4 M4 metric_b_norm median",
            "observed": f"{b1_med:.4f}",
            "anchor": "0.6240",
            "band": _band_str(lo, hi),
            "verdict": verdict,
            "dt_s": f"{dt:.1f}",
        })
        if verdict == "FAIL":
            failures.append(
                f"step 2 (B1 V4 M4 metric_b_norm) — observed={b1_med:.4f} "
                f"outside [{lo}, {hi}] (paper anchor 0.624). Investigate "
                f"model_predictions/m4_v4.npz or psth_5ms.npz integrity."
            )
    except Exception as exc:
        dt = time.time() - t0
        print(f"  ERROR in evaluate_b1: {exc}", file=sys.stderr)
        traceback.print_exc()
        rows.append({
            "step": "2", "metric": "B1 V4 M4 metric_b_norm median", "observed": "EXC",
            "anchor": "0.6240", "band": _band_str(0.50, 0.75), "verdict": "FAIL",
            "dt_s": f"{dt:.1f}",
        })
        failures.append(f"step 2 (evaluate_b1) — exception: {type(exc).__name__}: {exc}")

    # ---- Step 3: B5 neural AI ------------------------------------------------------
    # Pass M1 predictions in for both areas because (a) B5 internally restricts
    # to the common (V4 ∩ MSB ∩ test_imgs) set when predictions are supplied,
    # which keeps the RDM at 993×993 instead of blowing up to 10072² (~22 GB),
    # and (b) the smoke harness uses the same convention. Neural AI is what we
    # gate on; the model AI is informational.
    _banner("Step 3 / 5  evaluate_b5 neural asymmetry_index")
    t0 = time.time()
    try:
        pred_v4_m1 = load_predictions(**cache_kw, model="M1", area="v4")
        pred_msb_m1 = load_predictions(**cache_kw, model="M1", area="msb")
        out_b5 = evaluate_b5(
            psth_v4=psth_v4,
            psth_msb=psth_msb,
            predictions_v4=pred_v4_m1.to_dict(),
            predictions_msb=pred_msb_m1.to_dict(),
        )
        ai = float(out_b5["numerical_results"]["neural"]["asymmetry_index"])
        dt = time.time() - t0
        lo, hi = -0.05, 0.25
        verdict = "PASS" if lo <= ai <= hi else "FAIL"
        print(
            f"  B5 neural AI = {ai:+.4f} (anchor +0.0989; band [{lo}, {hi}]); "
            f"compute {dt:.1f} s"
        )
        rows.append({
            "step": "3",
            "metric": "B5 neural asymmetry_index",
            "observed": f"{ai:+.4f}",
            "anchor": "+0.0989",
            "band": _band_str(lo, hi),
            "verdict": verdict,
            "dt_s": f"{dt:.1f}",
        })
        if verdict == "FAIL":
            failures.append(
                f"step 3 (B5 neural AI) — observed={ai:+.4f} outside "
                f"[{lo}, {hi}] (paper anchor +0.0989). Investigate "
                f"psth_5ms.npz V4/MSB image alignment."
            )
    except Exception as exc:
        dt = time.time() - t0
        print(f"  ERROR in evaluate_b5: {exc}", file=sys.stderr)
        traceback.print_exc()
        rows.append({
            "step": "3", "metric": "B5 neural asymmetry_index", "observed": "EXC",
            "anchor": "+0.0989", "band": _band_str(-0.05, 0.25), "verdict": "FAIL",
            "dt_s": f"{dt:.1f}",
        })
        failures.append(f"step 3 (evaluate_b5) — exception: {type(exc).__name__}: {exc}")

    # ---- Step 4: B7 V4 M4 topk_align_peak median -----------------------------------
    _banner("Step 4 / 5  evaluate_b7(V4, M4) topk_align_peak_median")
    t0 = time.time()
    try:
        # Reuse the V4-M4 predictions loaded in step 2 if available.
        if pred_v4_m4 is None:
            pred_v4_m4 = load_predictions(**cache_kw, model="M4", area="v4")
        out_b7 = evaluate_b7(
            psth=psth_v4,
            predictions=pred_v4_m4.to_dict(),
            area="v4",
        )
        align_peak = float(out_b7["numerical_results"]["topk_align_peak_median"])
        dt = time.time() - t0
        lo, hi = 0.30, 0.65
        verdict = "PASS" if lo <= align_peak <= hi else "FAIL"
        print(
            f"  B7 V4 M4 topk_align_peak_median = {align_peak:.4f} "
            f"(anchor 0.461; band [{lo}, {hi}]); compute {dt:.1f} s"
        )
        rows.append({
            "step": "4",
            "metric": "B7 V4 M4 topk_align_peak_median",
            "observed": f"{align_peak:.4f}",
            "anchor": "0.4610",
            "band": _band_str(lo, hi),
            "verdict": verdict,
            "dt_s": f"{dt:.1f}",
        })
        if verdict == "FAIL":
            failures.append(
                f"step 4 (B7 V4 M4 topk_align_peak) — observed={align_peak:.4f} "
                f"outside [{lo}, {hi}] (paper anchor 0.461). Investigate "
                f"model_predictions/m4_v4.npz."
            )
    except Exception as exc:
        dt = time.time() - t0
        print(f"  ERROR in evaluate_b7: {exc}", file=sys.stderr)
        traceback.print_exc()
        rows.append({
            "step": "4", "metric": "B7 V4 M4 topk_align_peak_median", "observed": "EXC",
            "anchor": "0.4610", "band": _band_str(0.30, 0.65), "verdict": "FAIL",
            "dt_s": f"{dt:.1f}",
        })
        failures.append(f"step 4 (evaluate_b7) — exception: {type(exc).__name__}: {exc}")

    # ---- Step 5: B6 lens-3c MSB top-1 EXACT [M1=1.0, M4=1.0] (lite tarball scope) ---
    # The lite tarball ships M1+M4 predictions only; M2/M3 sender-asymmetry
    # require v4msb-bench-download. quick_verify gates on the M1+M4 pair which
    # carries the paper sender-asymmetry signature; M2/M3 NaN is expected on
    # lite, EXACT==1.0 is required when present.
    _banner("Step 5 / 5  evaluate_b6 lens-3c MSB top-1 (M1+M4 lite scope; M2/M3 deferred)")
    t0 = time.time()
    try:
        out_b6 = evaluate_b6(cache_path=str(resolved.root))
        msb = out_b6["numerical_results"]["lens_3c_msb_topk_overlap"]
        models = ("M1", "M2", "M3", "M4")
        msb_top1 = [float(msb[m]["top_1"]) for m in models]
        # In lite-tarball mode, M1+M4 must be EXACT 1.0; M2/M3 may be NaN
        # (predictions not shipped). In full mode, all four must be 1.0.
        m1_m4_pass = (msb_top1[0] == 1.0 and msb_top1[3] == 1.0)
        m2_m3_present = (
            not (msb_top1[1] != msb_top1[1])  # not nan
            and not (msb_top1[2] != msb_top1[2])
        )
        if m2_m3_present:
            verdict = "PASS" if msb_top1 == [1.0, 1.0, 1.0, 1.0] else "FAIL"
            anchor_label = "[1.0, 1.0, 1.0, 1.0]"
        else:
            verdict = "PASS" if m1_m4_pass else "FAIL"
            anchor_label = "[1.0, NaN, NaN, 1.0] lite (M1+M4 only)"
        dt = time.time() - t0
        print(
            f"  B6 lens-3c MSB top-1 (M1..M4) = {msb_top1} "
            f"(anchor {anchor_label}); compute {dt:.1f} s"
        )
        rows.append({
            "step": "5",
            "metric": "B6 lens-3c MSB top-1 (M1..M4)",
            "observed": f"{msb_top1}",
            "anchor": anchor_label,
            "band": "EXACT (M1+M4 in lite; all 4 in full)",
            "verdict": verdict,
            "dt_s": f"{dt:.1f}",
        })
        if verdict == "FAIL":
            failures.append(
                f"step 5 (B6 lens-3c MSB top-1) — observed={msb_top1}; "
                f"M1+M4 must be EXACT 1.0 (sender-asymmetry signature). "
                f"Investigate cluster_membership.npz or B6 lens-3c path."
            )
    except Exception as exc:
        dt = time.time() - t0
        print(f"  ERROR in evaluate_b6: {exc}", file=sys.stderr)
        traceback.print_exc()
        rows.append({
            "step": "5", "metric": "B6 lens-3c MSB top-1 (M1..M4)", "observed": "EXC",
            "anchor": "[1.0, 1.0, 1.0, 1.0]", "band": "EXACT", "verdict": "FAIL",
            "dt_s": f"{dt:.1f}",
        })
        failures.append(f"step 5 (evaluate_b6) — exception: {type(exc).__name__}: {exc}")

    return _final_report(rows, failures, t_total_start)


def _final_report(
    rows: list[dict[str, str]],
    failures: list[str],
    t_total_start: float,
) -> int:
    """Print the summary ASCII table + final banner. Return process exit code."""
    dt_total = time.time() - t_total_start

    print("\n" + _format_table(rows))

    if failures:
        print("\nFAIL details:")
        for f in failures:
            print(f"  - {f}")
        print(f"\n=== quick_verify FAIL in {dt_total:.1f}s ===")
        return 1

    print(f"\n=== quick_verify PASS in {dt_total:.1f}s ===")
    print(
        "Next steps: for the full main-axis matrix run\n"
        "  uv run v4msb-bench-reproduce-main --area both\n"
        "and for supplementary axes + controls (incl. T1-B 305 s critical path)\n"
        "  uv run v4msb-bench-reproduce-supp --area both\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
