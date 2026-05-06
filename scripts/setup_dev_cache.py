"""Populate a v4msb_bench cache directory from arbitrary developer-supplied source paths.

This script is **only** for developer convenience. End users go through
``data/download.py`` (HuggingFace). This script keeps every project-specific
absolute path off committed source code: the dev passes paths via CLI args
each invocation; nothing leaks into the repo.

Run once per workstation, then ``export V4MSB_BENCH_CACHE=<target>`` for
subsequent runs of this benchmark.

Usage
-----

    python scripts/setup_dev_cache.py \\
        --target  /path/to/v4msb_bench_dev_cache/ \\
        --psth    /path/to/per_stim_psth_5ms.npz \\
        --rel-v4  /path/to/reliability_v4.npz \\
        --rel-msb /path/to/reliability_msb.npz \\
        --noise-ceiling /path/to/noise_ceiling_5ms.npz \\
        --test-split /path/to/nsd_image_split.json \\
        --mode link   # link | copy

The target dir will end up with the canonical filenames:
    psth_5ms.npz  reliability_v4.npz  reliability_msb.npz
    noise_ceiling_5ms.npz  test_split.json
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

CANONICAL_NAMES = {
    "psth": "psth_5ms.npz",
    "rel_v4": "reliability_v4.npz",
    "rel_msb": "reliability_msb.npz",
    "noise_ceiling": "noise_ceiling_5ms.npz",
    "test_split": "test_split.json",
    "b2_floor": "b2_floor.npz",
    "t1a_rf_predictions_v4": "t1a_d_eff_traj_v4.npz",
    "t1a_rf_predictions_msb": "t1a_d_eff_traj_msb.npz",
}

MODEL_PRED_NAMES = {  # CLI key -> canonical filename in cache
    "m1_v4": "model_predictions/m1_v4.npz",
    "m1_msb": "model_predictions/m1_msb.npz",
    "m2_v4": "model_predictions/m2_v4.npz",
    "m2_msb": "model_predictions/m2_msb.npz",
    "m3_v4": "model_predictions/m3_v4.npz",
    "m3_msb": "model_predictions/m3_msb.npz",
    "m4_v4": "model_predictions/m4_v4.npz",
    "m4_msb": "model_predictions/m4_msb.npz",
}


def _link_or_copy(src: Path, dst: Path, mode: str) -> str:
    """Returns the verb actually used."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "link":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            try:
                os.symlink(src, dst)
                return "symlink"
            except OSError:
                shutil.copy2(src, dst)
                return "copy"
    shutil.copy2(src, dst)
    return "copy"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--target", type=Path, required=True, help="Target cache directory (will be created).")
    parser.add_argument("--psth", type=Path, required=True, help="Source path for PSTH .npz (canonical: per_stim_psth_5ms).")
    parser.add_argument("--rel-v4", type=Path, required=True, dest="rel_v4")
    parser.add_argument("--rel-msb", type=Path, required=True, dest="rel_msb")
    parser.add_argument("--noise-ceiling", type=Path, required=True, dest="noise_ceiling")
    parser.add_argument("--test-split", type=Path, required=True, dest="test_split")
    parser.add_argument("--b2-floor", type=Path, required=False, dest="b2_floor",
                        help="Source path for B2 split-half drift floor .npz (Stage 2+).")
    parser.add_argument("--t1a-rf-predictions", type=Path, required=False,
                        dest="t1a_rf_predictions_v4",
                        help="Source path for T1-A V4 derived artifact "
                             "(t1a_d_eff_traj_v4.npz, built by build_t1a_artifact.py).")
    parser.add_argument("--t1a-rf-predictions-msb", type=Path, required=False,
                        dest="t1a_rf_predictions_msb",
                        help="Source path for T1-A MSB derived artifact (optional; "
                             "sprint v1.6 ran V4 only).")
    # Optional model_predictions sources (Stage 2+). Repeated --pred KEY=PATH.
    parser.add_argument("--pred", action="append", default=[], dest="preds",
                        help="Model predictions source (repeatable). Format: KEY=PATH. KEY ∈ "
                             "{m1_v4,m1_msb,m2_v4,m2_msb,m3_v4,m3_msb,m4_v4,m4_msb}.")
    parser.add_argument("--mode", choices=["link", "copy"], default="link", help="link = OS hardlink (or symlink fallback); copy = full file copy.")
    args = parser.parse_args()

    sources: dict[str, Path] = {
        "psth": args.psth,
        "rel_v4": args.rel_v4,
        "rel_msb": args.rel_msb,
        "noise_ceiling": args.noise_ceiling,
        "test_split": args.test_split,
    }
    if args.b2_floor is not None:
        sources["b2_floor"] = args.b2_floor
    if args.t1a_rf_predictions_v4 is not None:
        sources["t1a_rf_predictions_v4"] = args.t1a_rf_predictions_v4
    if args.t1a_rf_predictions_msb is not None:
        sources["t1a_rf_predictions_msb"] = args.t1a_rf_predictions_msb

    pred_sources: dict[str, Path] = {}
    for spec in args.preds:
        if "=" not in spec:
            print(f"ERROR: --pred expects KEY=PATH, got {spec!r}", file=sys.stderr)
            return 2
        k, v = spec.split("=", 1)
        if k not in MODEL_PRED_NAMES:
            print(f"ERROR: unknown --pred key {k!r}; valid: {list(MODEL_PRED_NAMES)}", file=sys.stderr)
            return 2
        pred_sources[k] = Path(v)

    target = args.target.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    print(f"Target cache dir: {target}")

    for key, src in sources.items():
        src = src.expanduser().resolve()
        if not src.exists():
            print(f"ERROR: source for {key} does not exist: {src}", file=sys.stderr)
            return 2
        dst = target / CANONICAL_NAMES[key]
        verb = _link_or_copy(src, dst, args.mode)
        print(f"  {verb:<8s}  {src.name} -> {dst.name}")

    for key, src in pred_sources.items():
        src = src.expanduser().resolve()
        if not src.exists():
            print(f"ERROR: prediction source for {key} does not exist: {src}", file=sys.stderr)
            return 2
        dst = target / MODEL_PRED_NAMES[key]
        verb = _link_or_copy(src, dst, args.mode)
        print(f"  {verb:<8s}  {src.name} -> {MODEL_PRED_NAMES[key]}")

    print(
        "\nDone. Now export the cache root:\n"
        f"    export V4MSB_BENCH_CACHE={target}\n"
        "(Linux/macOS bash; on Windows PowerShell: $env:V4MSB_BENCH_CACHE = '...')\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
