"""``v4msb-bench-reproduce-supp`` — supp axes (B4, B4b, B6) + 9 controls.

The T1-B raster path is the wall-clock heavyweight (~305 s) so we wrap that
single call with a tqdm progress bar. ``--no-progress`` falls back to plain
prints. Output mirrors :mod:`v4msb_bench.cli.reproduce_main`: per-axis JSON
+ a flat ``summary_table.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SUPP_AXES = ("b4", "b4b", "b6")
CONTROLS = ("t1a", "t1b", "t1d", "t1e", "t2d", "t3a", "t3b", "t3c", "t3d")


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


@contextmanager
def _progress_bar(desc: str, *, disable: bool) -> Iterator[Any]:
    """Yield either a tqdm-like context or a no-op printer.

    We import tqdm lazily so a bare install (``pip install -e .``) without the
    dev/notebooks extras does not error before the user opts into the supp
    pipeline.
    """
    if disable:
        print(f"[{desc}] running ...", flush=True)
        yield None
        return
    try:
        from tqdm.auto import tqdm
    except ImportError:
        print(
            f"[{desc}] tqdm not installed — falling back to plain output. "
            "Install via `uv run python -m pip install -e .[dev]` or pass "
            "--no-progress to silence this notice.",
            flush=True,
        )
        yield None
        return
    bar = tqdm(total=1, desc=desc, leave=True)
    try:
        yield bar
    finally:
        bar.update(1)
        bar.close()


def _persist_payload(out_dir: Path, axis: str, area: str, payload: dict[str, Any]) -> None:
    fname = f"{axis}_{area}.json"
    path = out_dir / fname
    safe = _to_jsonable(payload)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(safe, fh, indent=2, sort_keys=True)


def _summary_row(axis: str, area: str, payload: dict[str, Any]) -> dict[str, Any]:
    nr = payload.get("numerical_results", {}) or {}
    row: dict[str, Any] = {"axis": axis, "area": area}
    if axis == "b4":
        pe = nr.get("pearson", {}) or {}
        cn = nr.get("crossnobis", {}) or {}
        row["L_pearson"] = pe.get("L_pearson")
        row["compression_below_null"] = pe.get("compression_below_null")
        row["L_crossnobis"] = cn.get("L_crossnobis")
    elif axis == "b4b":
        cells = nr.get("per_cell_three_tuple", {}) or {}
        row["n_cells"] = len(cells)
    elif axis == "b6":
        row["lens_1_rank_95"] = nr.get("lens_1_rank_95")
        row["lens_2_d_comm"] = nr.get("lens_2_d_comm")
        nc = nr.get("lens_3b_nc_r_squared_per_model", {}) or {}
        for m in ("M1", "M2", "M3", "M4"):
            row[f"lens_3b_nc_r2_{m}"] = nc.get(m)
        msb = nr.get("lens_3c_msb_topk_overlap", {}) or {}
        for m in ("M1", "M2", "M3", "M4"):
            cell = msb.get(m, {}) if isinstance(msb.get(m), dict) else {}
            row[f"lens_3c_msb_top1_{m}"] = cell.get("top_1")
    elif axis == "t1a":
        row["d_eff_random_test"] = nr.get("d_eff_random_test")
    elif axis == "t1b":
        row["d_eff_nc"] = nr.get("d_eff_nc")
    elif axis == "t1d":
        row["fold_change"] = nr.get("fold_change")
    elif axis == "t1e":
        row["d_eff_per_definition"] = json.dumps(nr.get("d_eff_per_definition") or {})
    elif axis == "t2d":
        row["d_eff_per_K"] = json.dumps(nr.get("d_eff_per_K") or {})
    elif axis == "t3a":
        row["delta_peak_pct"] = nr.get("delta_peak_pct")
    elif axis == "t3b":
        row["m3_acf_half_decay_ms"] = nr.get("m3_acf_half_decay_ms")
        row["m4_acf_half_decay_ms"] = nr.get("m4_acf_half_decay_ms")
    elif axis == "t3c":
        row["rank_corr_neural_median"] = nr.get("rank_corr_neural_median")
        row["rank_corr_m4_median"] = nr.get("rank_corr_m4_median")
    elif axis == "t3d":
        row["median_r_per_alpha"] = json.dumps(nr.get("median_r_per_alpha") or {})
    return row


def main(argv: list[str] | None = None) -> int:  # noqa: C901 (linear flow)
    parser = argparse.ArgumentParser(
        prog="v4msb-bench-reproduce-supp",
        description=(
            "Supplementary axes (B4, B4b, B6) + Stage 3 controls "
            "(T1-A/B/D/E, T2-D, T3-A/B/C/D) reproduction sweep."
        ),
    )
    parser.add_argument(
        "--area",
        choices=("v4", "msb", "both"),
        default="both",
        help="Cortical area filter for area-bound axes/controls. B6 is always "
             "cross-area. Default: both.",
    )
    parser.add_argument(
        "--axes",
        type=str,
        default=",".join(SUPP_AXES),
        help="Comma-separated subset of {b4,b4b,b6}. Default: all 3.",
    )
    parser.add_argument(
        "--controls",
        type=str,
        default=",".join(CONTROLS),
        help="Comma-separated subset of "
             "{t1a,t1b,t1d,t1e,t2d,t3a,t3b,t3c,t3d}. Default: all 9.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/supp",
        help="Output directory. Default: results/supp/.",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help="Cache root override; falls back to V4MSB_BENCH_CACHE env var.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress bar wrapping the T1-B raster compute.",
    )
    args = parser.parse_args(argv)

    axes = tuple(a.strip().lower() for a in args.axes.split(",") if a.strip())
    bad_axes = [a for a in axes if a not in SUPP_AXES]
    if bad_axes:
        print(f"ERROR: unknown axes {bad_axes}; valid: {SUPP_AXES}", file=sys.stderr)
        return 2
    controls = tuple(c.strip().lower() for c in args.controls.split(",") if c.strip())
    bad_ctl = [c for c in controls if c not in CONTROLS]
    if bad_ctl:
        print(f"ERROR: unknown controls {bad_ctl}; valid: {CONTROLS}", file=sys.stderr)
        return 2
    if args.area == "both":
        areas: tuple[str, ...] = ("v4", "msb")
    else:
        areas = (args.area,)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from v4msb_bench.data.loader import resolve_cache_path

        resolved = resolve_cache_path(args.cache)
    except FileNotFoundError as exc:
        print(f"ERROR — cache not resolved.\n{exc}", file=sys.stderr)
        return 2
    cache_str = str(resolved.root)
    print(f"v4msb-bench-reproduce-supp · cache = {cache_str}  (source: {resolved.source})")
    print(f"  axes={axes}  controls={controls}  areas={areas}  out={out_dir}")

    summary_rows: list[dict[str, Any]] = []
    t_total = time.time()

    # ---- B4 (per area; needs psth) ------------------------------------------------
    if "b4" in axes:
        from v4msb_bench.data import load_psth
        from v4msb_bench.evaluation import evaluate_b4

        for area in areas:
            tag = f"b4_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                psth = load_psth(cache_str, area=area)
                payload = evaluate_b4(cache_path=cache_str, psth=psth, area=area)
                _persist_payload(out_dir, "b4", area, payload)
                summary_rows.append(_summary_row("b4", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    # ---- B4b (cross-area; runs once) ----------------------------------------------
    if "b4b" in axes:
        from v4msb_bench.evaluation import evaluate_b4b

        tag = "b4b_v4-msb"
        t0 = time.time()
        print(f"\n[{tag}] running...", flush=True)
        try:
            payload = evaluate_b4b(cache_path=cache_str)
            _persist_payload(out_dir, "b4b", "v4-msb", payload)
            summary_rows.append(_summary_row("b4b", "v4-msb", payload))
            print(f"[{tag}] OK in {time.time()-t0:.1f}s")
        except Exception as exc:
            traceback.print_exc()
            print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    # ---- B6 (cross-area; runs once) -----------------------------------------------
    if "b6" in axes:
        from v4msb_bench.evaluation import evaluate_b6

        tag = "b6_v4-msb"
        t0 = time.time()
        print(f"\n[{tag}] running...", flush=True)
        try:
            payload = evaluate_b6(cache_path=cache_str)
            _persist_payload(out_dir, "b6", "v4-msb", payload)
            summary_rows.append(_summary_row("b6", "v4-msb", payload))
            print(f"[{tag}] OK in {time.time()-t0:.1f}s")
        except Exception as exc:
            traceback.print_exc()
            print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    # ---- Controls -----------------------------------------------------------------
    # Per-area controls: t1a, t1b, t1d, t1e, t2d, t3a, t3b, t3c, t3d. Of these,
    # T1-B is V4-only (raster artifact ships V4 only) and is the heavyweight.
    if "t1a" in controls:
        from v4msb_bench.evaluation import evaluate_t1a

        for area in areas:
            tag = f"t1a_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t1a(
                    cache_path=cache_str,
                    config={
                        "n_features": 10000, "alpha": 100.0, "rng_seed": 42,
                        "eval_window_ms": [60, 200], "area": area,
                    },
                )
                _persist_payload(out_dir, "t1a", area, payload)
                summary_rows.append(_summary_row("t1a", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    if "t1b" in controls:
        from v4msb_bench.evaluation import evaluate_t1b

        # T1-B is V4-only in the shipped cache.
        tag = "t1b_v4 (raster D_eff_nc, ~305 s)"
        t0 = time.time()
        with _progress_bar(tag, disable=args.no_progress):
            try:
                payload = evaluate_t1b(cache_path=cache_str)
                _persist_payload(out_dir, "t1b", "v4", payload)
                summary_rows.append(_summary_row("t1b", "v4", payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    if "t1d" in controls:
        from v4msb_bench.evaluation import evaluate_t1d

        for area in areas:
            tag = f"t1d_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t1d(
                    cache_path=cache_str,
                    config={
                        "thresholds": [0.16, 0.30, 0.50],
                        "eval_window_ms": [60, 200], "area": area,
                    },
                )
                _persist_payload(out_dir, "t1d", area, payload)
                summary_rows.append(_summary_row("t1d", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    if "t1e" in controls:
        from v4msb_bench.evaluation import evaluate_t1e

        for area in areas:
            tag = f"t1e_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t1e(
                    cache_path=cache_str,
                    config={
                        "definitions": ["pr_raw", "pr_zscored", "K10_cumvar_inv"],
                        "eval_window_ms": [60, 200], "area": area,
                    },
                )
                _persist_payload(out_dir, "t1e", area, payload)
                summary_rows.append(_summary_row("t1e", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    if "t2d" in controls:
        from v4msb_bench.evaluation import evaluate_t2d

        for area in areas:
            tag = f"t2d_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t2d(
                    cache_path=cache_str,
                    config={
                        "K_grid": [16, 32, 64, 128, 256], "model": "M3",
                        "area": area, "eval_window_ms": [60, 200],
                    },
                )
                _persist_payload(out_dir, "t2d", area, payload)
                summary_rows.append(_summary_row("t2d", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    # T3-A/B/C/D — area-bound (V4 default; we run for each requested area).
    if "t3a" in controls:
        from v4msb_bench.evaluation import evaluate_t3a

        for area in areas:
            tag = f"t3a_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t3a(cache_path=cache_str, area=area)
                _persist_payload(out_dir, "t3a", area, payload)
                summary_rows.append(_summary_row("t3a", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    if "t3b" in controls:
        from v4msb_bench.evaluation import evaluate_t3b

        for area in areas:
            tag = f"t3b_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t3b(cache_path=cache_str, area=area)
                _persist_payload(out_dir, "t3b", area, payload)
                summary_rows.append(_summary_row("t3b", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    if "t3c" in controls:
        from v4msb_bench.evaluation import evaluate_t3c

        for area in areas:
            tag = f"t3c_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t3c(cache_path=cache_str, area=area)
                _persist_payload(out_dir, "t3c", area, payload)
                summary_rows.append(_summary_row("t3c", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    if "t3d" in controls:
        from v4msb_bench.evaluation import evaluate_t3d

        for area in areas:
            tag = f"t3d_{area}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = evaluate_t3d(cache_path=cache_str, area=area, alpha_grid=[0.0, 0.5, 1.0])
                _persist_payload(out_dir, "t3d", area, payload)
                summary_rows.append(_summary_row("t3d", area, payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    # ---- summary_table.csv -------------------------------------------------------
    csv_path = out_dir / "summary_table.csv"
    if summary_rows:
        all_keys: list[str] = []
        for r in summary_rows:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=all_keys)
            w.writeheader()
            for r in summary_rows:
                w.writerow({k: r.get(k, "") for k in all_keys})
        print(f"\nWrote {csv_path} ({len(summary_rows)} rows)")
    else:
        print("\nNo successful runs — summary_table.csv not written.")

    print(f"\n=== reproduce_supp done in {time.time()-t_total:.1f}s ===")
    return 0 if summary_rows else 1


if __name__ == "__main__":
    sys.exit(main())
