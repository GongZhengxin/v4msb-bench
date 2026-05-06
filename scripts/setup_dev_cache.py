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
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--target", type=Path, required=True, help="Target cache directory (will be created).")
    parser.add_argument("--psth", type=Path, required=True, help="Source path for PSTH .npz (canonical: per_stim_psth_5ms).")
    parser.add_argument("--rel-v4", type=Path, required=True, dest="rel_v4")
    parser.add_argument("--rel-msb", type=Path, required=True, dest="rel_msb")
    parser.add_argument("--noise-ceiling", type=Path, required=True, dest="noise_ceiling")
    parser.add_argument("--test-split", type=Path, required=True, dest="test_split")
    parser.add_argument("--mode", choices=["link", "copy"], default="link", help="link = OS hardlink (or symlink fallback); copy = full file copy.")
    args = parser.parse_args()

    sources = {
        "psth": args.psth,
        "rel_v4": args.rel_v4,
        "rel_msb": args.rel_msb,
        "noise_ceiling": args.noise_ceiling,
        "test_split": args.test_split,
    }

    target = args.target.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    print(f"Target cache dir: {target}")

    for key, src in sources.items():
        src = src.expanduser().resolve()
        if not src.exists():
            print(f"ERROR: source for {key} does not exist: {src}", file=sys.stderr)
            return 2
        dst = target / CANONICAL_NAMES[key]
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if args.mode == "link":
            try:
                os.link(src, dst)
                print(f"  hardlink  {src.name} -> {dst.name}")
            except OSError:
                # Cross-volume hardlink fails; fall back to symlink, then copy.
                try:
                    os.symlink(src, dst)
                    print(f"  symlink   {src.name} -> {dst.name}")
                except OSError:
                    shutil.copy2(src, dst)
                    print(f"  copy      {src.name} -> {dst.name}  (link fallback)")
        else:
            shutil.copy2(src, dst)
            print(f"  copy      {src.name} -> {dst.name}")

    print(
        "\nDone. Now export the cache root:\n"
        f"    export V4MSB_BENCH_CACHE={target}\n"
        "(Linux/macOS bash; on Windows PowerShell: $env:V4MSB_BENCH_CACHE = '...')\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
