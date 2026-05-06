"""``v4msb-bench-reproduce-main`` — full main-axis (B1, B2, B3, B5, B7) sweep.

For each requested ``(axis, area, model)`` combination we run the
corresponding ``evaluate_*`` and persist a JSON file matching the §2.4 result
schema. We additionally emit a flat ``summary_table.csv`` for quick eyeballing.

Wall-clock budget: ~5-10 min on the full real cache for all 5 axes × 2 areas
× 4 models. B5 is cross-area, so it runs once per (model) — not per area —
and is keyed under area ``"v4-msb"`` in the output filename.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

MAIN_AXES = ("b1", "b2", "b3", "b5", "b7")
MODELS = ("M1", "M2", "M3", "M4")


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy + xarray values into JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        # Persist large arrays as flat lists; downstream JSON consumers want
        # plain lists. Caller may wish to gate on size for very large arrays.
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _summary_fields(axis: str, model: str, area: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Pull a small flat record per (axis, model, area) for summary_table.csv."""
    nr = payload.get("numerical_results", {})
    row: dict[str, Any] = {
        "axis": axis,
        "model": model,
        "area": area,
    }
    if axis == "b1":
        mb = nr.get("metric_b_norm", {}) or {}
        ma = nr.get("metric_a_norm_reliable") or {}
        row["metric_b_norm_median"] = mb.get("median")
        row["metric_b_norm_mean"] = mb.get("mean")
        row["metric_b_norm_frac_gt_0.4"] = mb.get("frac_gt_0.4")
        row["metric_a_norm_reliable_median"] = ma.get("median") if isinstance(ma, dict) else None
    elif axis == "b2":
        row["d_floor_median"] = nr.get("d_floor_median")
        row["wilcoxon_unclipped_p"] = nr.get("wilcoxon_unclipped_p")
        row["canonical_path"] = nr.get("canonical_path")
    elif axis == "b3":
        neural = nr.get("neural", {}) or {}
        d_eff_t = neural.get("d_eff_t")
        if d_eff_t is not None:
            row["d_eff_t_median"] = float(np.median(np.asarray(d_eff_t)))
        else:
            row["d_eff_t_median"] = None
    elif axis == "b5":
        n = nr.get("neural", {}) or {}
        m = nr.get("model", {}) or {}
        row["neural_asymmetry_index"] = n.get("asymmetry_index")
        row["neural_ridge_d_ms"] = n.get("ridge_d_ms")
        row["neural_leading_time_d_star_ms"] = n.get("leading_time_d_star_ms")
        row["model_asymmetry_index"] = m.get("asymmetry_index")
    elif axis == "b7":
        row["rv_peak_median"] = nr.get("rv_peak_median")
        row["rv_late_median"] = nr.get("rv_late_median")
        row["topk_align_peak_median"] = nr.get("topk_align_peak_median")
        row["topk_align_late_median"] = nr.get("topk_align_late_median")
    return row


def _run_b1(
    *,
    cache: str,
    area: str,
    model: str,
    psth: Any,
    nc_a: Any,
    nc_b: Any,
) -> dict[str, Any]:
    from v4msb_bench.evaluation import evaluate_b1
    from v4msb_bench.models import load_predictions

    pred = load_predictions(cache, model=model, area=area)
    return evaluate_b1(
        psth=psth,
        predictions=pred.to_dict(),
        noise_ceiling_A=nc_a,
        noise_ceiling_B=nc_b,
        area=area,
    )


def _run_b2(
    *,
    cache: str,
    area: str,
    model: str,
    psth: Any,
    floor: Any,
) -> dict[str, Any]:
    from v4msb_bench.evaluation import evaluate_b2
    from v4msb_bench.models import load_predictions

    pred = load_predictions(cache, model=model, area=area)
    return evaluate_b2(
        psth=psth,
        predictions=pred.to_dict(),
        d_floor=floor,
        area=area,
    )


def _run_b3(
    *,
    cache: str,
    area: str,
    model: str,
    psth: Any,
) -> dict[str, Any]:
    from v4msb_bench.evaluation import evaluate_b3
    from v4msb_bench.models import load_predictions

    pred = load_predictions(cache, model=model, area=area)
    return evaluate_b3(
        psth=psth,
        predictions=pred.to_dict(),
        area=area,
    )


def _run_b7(
    *,
    cache: str,
    area: str,
    model: str,
    psth: Any,
) -> dict[str, Any]:
    from v4msb_bench.evaluation import evaluate_b7
    from v4msb_bench.models import load_predictions

    pred = load_predictions(cache, model=model, area=area)
    return evaluate_b7(
        psth=psth,
        predictions=pred.to_dict(),
        area=area,
    )


def _run_b5(
    *,
    cache: str,
    model: str,
    psth_v4: Any,
    psth_msb: Any,
) -> dict[str, Any]:
    from v4msb_bench.evaluation import evaluate_b5
    from v4msb_bench.models import load_predictions

    pred_v4 = load_predictions(cache, model=model, area="v4")
    pred_msb = load_predictions(cache, model=model, area="msb")
    return evaluate_b5(
        psth_v4=psth_v4,
        psth_msb=psth_msb,
        predictions_v4=pred_v4.to_dict(),
        predictions_msb=pred_msb.to_dict(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="v4msb-bench-reproduce-main",
        description="Full main-axis (B1/B2/B3/B5/B7) reproduction sweep.",
    )
    parser.add_argument(
        "--area",
        choices=("v4", "msb", "both"),
        default="both",
        help="Cortical area filter. B5 is always cross-area; this flag does "
             "not gate B5. Default: both.",
    )
    parser.add_argument(
        "--axes",
        type=str,
        default=",".join(MAIN_AXES),
        help="Comma-separated subset of {b1,b2,b3,b5,b7}. Default: all 5.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(MODELS),
        help="Comma-separated subset of {M1,M2,M3,M4}. Default: all 4.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/main",
        help="Output directory for per-axis JSON + summary_table.csv. "
             "Default: results/main/.",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help="Cache root override; falls back to V4MSB_BENCH_CACHE env var.",
    )
    args = parser.parse_args(argv)

    axes = tuple(a.strip().lower() for a in args.axes.split(",") if a.strip())
    bad_axes = [a for a in axes if a not in MAIN_AXES]
    if bad_axes:
        print(f"ERROR: unknown axes {bad_axes}; valid: {MAIN_AXES}", file=sys.stderr)
        return 2
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    bad_models = [m for m in models if m not in MODELS]
    if bad_models:
        print(f"ERROR: unknown models {bad_models}; valid: {MODELS}", file=sys.stderr)
        return 2
    if args.area == "both":
        areas: tuple[str, ...] = ("v4", "msb")
    else:
        areas = (args.area,)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve cache once.
    try:
        from v4msb_bench.data.loader import resolve_cache_path

        resolved = resolve_cache_path(args.cache)
    except FileNotFoundError as exc:
        print(f"ERROR — cache not resolved.\n{exc}", file=sys.stderr)
        return 2
    cache_str = str(resolved.root)
    print(f"v4msb-bench-reproduce-main · cache = {cache_str}  (source: {resolved.source})")
    print(f"  axes={axes}  models={models}  areas={areas}  out={out_dir}")

    # Pre-load shared per-area inputs.
    from v4msb_bench.data import (
        load_b2_floor,
        load_noise_ceiling,
        load_psth,
    )

    psth_by_area: dict[str, Any] = {}
    nc_a_by_area: dict[str, Any] = {}
    nc_b_by_area: dict[str, Any] = {}
    floor_by_area: dict[str, Any] = {}
    for a in ("v4", "msb"):
        if a in areas or "b5" in axes:
            psth_by_area[a] = load_psth(cache_str, area=a)
        if a in areas:
            if "b1" in axes:
                nc_a_by_area[a] = load_noise_ceiling(cache_str, area=a, split="A")
                nc_b_by_area[a] = load_noise_ceiling(cache_str, area=a, split="B")
            if "b2" in axes:
                floor_by_area[a] = load_b2_floor(cache_str, area=a)

    summary_rows: list[dict[str, Any]] = []

    t_total = time.time()

    # ---- B5: cross-area, runs once per model -------------------------------------
    if "b5" in axes:
        psth_v4 = psth_by_area["v4"]
        psth_msb = psth_by_area["msb"]
        for model in models:
            tag = f"b5_v4-msb_{model}"
            t0 = time.time()
            print(f"\n[{tag}] running...", flush=True)
            try:
                payload = _run_b5(cache=cache_str, model=model, psth_v4=psth_v4, psth_msb=psth_msb)
                payload["axis_id"] = "b5"
                payload.setdefault("model_id", model)
                _persist_payload(out_dir, "b5", "v4-msb", model, payload)
                summary_rows.append(_summary_fields("b5", model, "v4-msb", payload))
                print(f"[{tag}] OK in {time.time()-t0:.1f}s")
            except Exception as exc:
                traceback.print_exc()
                print(f"[{tag}] FAIL: {exc}", file=sys.stderr)

    # ---- B1, B2, B3, B7: per (area, model) ---------------------------------------
    for axis in axes:
        if axis == "b5":
            continue
        for area in areas:
            psth = psth_by_area[area]
            for model in models:
                tag = f"{axis}_{area}_{model}"
                t0 = time.time()
                print(f"\n[{tag}] running...", flush=True)
                try:
                    if axis == "b1":
                        payload = _run_b1(
                            cache=cache_str, area=area, model=model,
                            psth=psth, nc_a=nc_a_by_area[area], nc_b=nc_b_by_area[area],
                        )
                    elif axis == "b2":
                        payload = _run_b2(
                            cache=cache_str, area=area, model=model,
                            psth=psth, floor=floor_by_area[area],
                        )
                    elif axis == "b3":
                        payload = _run_b3(
                            cache=cache_str, area=area, model=model, psth=psth,
                        )
                    elif axis == "b7":
                        payload = _run_b7(
                            cache=cache_str, area=area, model=model, psth=psth,
                        )
                    else:  # pragma: no cover — guarded above
                        raise ValueError(f"unhandled axis {axis!r}")

                    payload["axis_id"] = axis
                    payload.setdefault("model_id", model)
                    _persist_payload(out_dir, axis, area, model, payload)
                    summary_rows.append(_summary_fields(axis, model, area, payload))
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

    print(f"\n=== reproduce_main done in {time.time()-t_total:.1f}s ===")
    return 0 if summary_rows else 1


def _persist_payload(
    out_dir: Path,
    axis: str,
    area: str,
    model: str,
    payload: dict[str, Any],
) -> None:
    """Write one (axis, area, model) result as JSON.

    File names follow the schema ``<axis>_<area>_<model>.json``; for B5 the
    area is the literal ``v4-msb``. We additionally emit ``<axis>_<area>.json``
    aggregating across models when this is the first time the (axis, area)
    pair has been seen and only one model is requested (legacy single-model
    convenience). The first form is the canonical one referenced in spec §2.4.
    """
    fname = f"{axis}_{area}_{model}.json"
    path = out_dir / fname
    safe = _to_jsonable(payload)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(safe, fh, indent=2, sort_keys=True)
    # Also emit a model-agnostic "<axis>_<area>.json" pointer ONLY if not yet
    # written — keep the latest model's payload in it for back-compat with the
    # spec §2.4 "<axis>_<area>.json" verify recipe.
    legacy = out_dir / f"{axis}_{area}.json"
    if not legacy.exists():
        with legacy.open("w", encoding="utf-8") as fh:
            json.dump(safe, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    sys.exit(main())
