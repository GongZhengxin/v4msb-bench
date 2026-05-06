"""``v4msb-bench-prepare-snapshot`` — build the reviewer-ready release tarball.

The output is a single ``.tar.gz`` containing the repo source tree plus
(optionally) the developer cache contents required for ``quick_verify`` /
``reproduce_main`` / ``reproduce_supp`` to run end-to-end.

Critical safety net: every derived artifact in the cache must carry the
``_artifact_kind == "derived"`` metadata block. If any are missing we abort
before the tarball is written so we never ship untagged derived data.
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Iterable

import numpy as np

# Top-level relative paths (under repo root) that we always exclude.
EXCLUDE_DIR_NAMES: frozenset[str] = frozenset({
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".test_install_venv",
    ".test_uv_venv",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".ruff_cache",
})

# Top-level dir excluded by default but selectable via --include-legacy.
# Contains the 4 original Stage 1 sprint scripts that produced the 3 derived
# artifacts (t1a, b4 crossnobis, cluster_membership). Excluded for the lean
# release tarball; included for transparency mode (ICLR/NeurIPS audit submission).
LEGACY_DIR_NAME: str = "legacy"

EXCLUDE_SUFFIXES: tuple[str, ...] = (
    ".egg-info",
)

# Derived artifacts that MUST carry the canonical metadata block. Each entry
# is the cache-relative file name we expect to find inside the tarball when
# --include-cache is on.
DERIVED_ARTIFACTS: tuple[str, ...] = (
    "b4_crossnobis_rdm.npz",
    "b4b_best_layer_arrays.npz",
    "cluster_membership.npz",
    "t1a_d_eff_traj_v4.npz",
)


def _should_exclude(
    path: Path,
    repo_root: Path,
    exclude_dirs: frozenset[str] = EXCLUDE_DIR_NAMES,
) -> bool:
    """Return True if any segment of ``path`` (relative to repo_root) is excluded."""
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return False
    parts = rel.parts
    if any(p in exclude_dirs for p in parts):
        return True
    if any(p.endswith(s) for s in EXCLUDE_SUFFIXES for p in parts):
        return True
    return False


def _walk_repo(
    repo_root: Path,
    exclude_dirs: frozenset[str] = EXCLUDE_DIR_NAMES,
) -> Iterable[Path]:
    """Yield every file under ``repo_root`` honoring the exclusion set."""
    for dirpath, dirnames, filenames in os.walk(repo_root):
        d = Path(dirpath)
        # Prune in-place to skip excluded directories early.
        dirnames[:] = [
            name
            for name in dirnames
            if name not in exclude_dirs
            and not any(name.endswith(s) for s in EXCLUDE_SUFFIXES)
        ]
        for name in filenames:
            p = d / name
            if _should_exclude(p, repo_root, exclude_dirs=exclude_dirs):
                continue
            yield p


def _verify_derived_metadata(cache_root: Path) -> tuple[list[str], list[str]]:
    """Open each shipped derived artifact and validate metadata.

    Returns
    -------
    (verified, missing)
        ``verified`` lists artifact filenames that pass the
        ``_artifact_kind == "derived"`` check; ``missing`` lists those whose
        files are absent or fail the check (the caller may abort on this).
    """
    verified: list[str] = []
    missing: list[str] = []
    for fname in DERIVED_ARTIFACTS:
        p = cache_root / fname
        if not p.exists():
            missing.append(f"{fname} (file not present in cache)")
            continue
        try:
            with np.load(p, allow_pickle=True) as d:
                if "_artifact_kind" not in d.files:
                    missing.append(f"{fname} (no _artifact_kind field)")
                    continue
                kind = str(d["_artifact_kind"])
                if kind != "derived":
                    missing.append(f"{fname} (_artifact_kind={kind!r} != 'derived')")
                    continue
                verified.append(fname)
        except Exception as exc:  # pragma: no cover (defensive — malformed npz)
            missing.append(f"{fname} (load error: {type(exc).__name__}: {exc})")
    return verified, missing


def _human_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    f = float(n)
    for u in units:
        if f < 1024.0 or u == units[-1]:
            return f"{f:.2f} {u}"
        f /= 1024.0
    return f"{n} B"


def _resolve_cache_for_snapshot(explicit: str | None) -> Path | None:
    """Locate the dev cache for `--include-cache`. Returns None if unavailable."""
    try:
        from v4msb_bench.data.loader import resolve_cache_path

        resolved = resolve_cache_path(explicit)
        return resolved.root
    except FileNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="v4msb-bench-prepare-snapshot",
        description="Build the reviewer-ready release tarball.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="v4msb_bench_release_v0.1.tar.gz",
        help="Output tar.gz path. Default: v4msb_bench_release_v0.1.tar.gz",
    )
    cache_grp = parser.add_mutually_exclusive_group()
    cache_grp.add_argument(
        "--include-cache",
        dest="include_cache",
        action="store_true",
        default=True,
        help="Include developer cache contents (default; recommended for "
             "reviewer self-contained reproduction).",
    )
    cache_grp.add_argument(
        "--no-cache",
        dest="include_cache",
        action="store_false",
        help="Build a code-only tarball (Stage 5 'lite' path).",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help="Explicit cache root for --include-cache (defaults to V4MSB_BENCH_CACHE).",
    )
    parser.add_argument(
        "--include-legacy",
        dest="include_legacy",
        action="store_true",
        default=False,
        help=(
            "Include legacy/ (4 original Stage 1 sprint scripts) in the tarball. "
            "Default: excluded (lean release). Use this flag to ship the transparency-"
            "mode tarball intended for ICLR/NeurIPS supplementary or audit submissions."
        ),
    )
    parser.add_argument(
        "--dry",
        action="store_true",
        help="List the file plan + verify derived metadata, but do not write the tarball.",
    )
    args = parser.parse_args(argv)

    # Build the effective exclude set. legacy/ is excluded by default unless
    # --include-legacy is passed.
    if args.include_legacy:
        exclude_dirs = EXCLUDE_DIR_NAMES
    else:
        exclude_dirs = EXCLUDE_DIR_NAMES | {LEGACY_DIR_NAME}

    repo_root = Path(__file__).resolve().parents[3]  # src/v4msb_bench/cli/.. = repo root
    if not (repo_root / "pyproject.toml").exists():
        # Fallback: the editable install puts us under .venv/Lib/.../cli.
        # Trust caller's CWD instead.
        repo_root = Path.cwd()

    print(f"v4msb-bench-prepare-snapshot · repo_root = {repo_root}")
    print(
        f"  output = {args.output}  include_cache={args.include_cache}"
        f"  include_legacy={args.include_legacy}  dry={args.dry}"
    )

    # ---- Walk repo --------------------------------------------------------------
    repo_files = sorted(_walk_repo(repo_root, exclude_dirs=exclude_dirs))
    repo_total_bytes = sum(p.stat().st_size for p in repo_files)
    print(f"  repo files: {len(repo_files)}  ({_human_size(repo_total_bytes)})")
    legacy_root = repo_root / LEGACY_DIR_NAME
    if args.include_legacy:
        if legacy_root.is_dir():
            print(f"  legacy/ - INCLUDED (transparency mode)")
        else:
            print(f"  legacy/ - --include-legacy passed but {legacy_root} not present")
    else:
        print(
            "  legacy/ - 4 sprint scripts excluded "
            "(use --include-legacy for transparency mode)"
        )

    # ---- Cache (optional) -------------------------------------------------------
    cache_files: list[Path] = []
    cache_total_bytes = 0
    cache_root: Path | None = None
    verified: list[str] = []
    missing: list[str] = []
    if args.include_cache:
        cache_root = _resolve_cache_for_snapshot(args.cache)
        if cache_root is None:
            print(
                "WARNING: --include-cache requested but no cache could be "
                "resolved. Continuing without cache; pass --cache PATH or set "
                "V4MSB_BENCH_CACHE to include developer cache contents.",
                file=sys.stderr,
            )
        else:
            print(f"  cache_root = {cache_root}")
            cache_files = sorted(p for p in cache_root.rglob("*") if p.is_file())
            cache_total_bytes = sum(p.stat().st_size for p in cache_files)
            print(f"  cache files: {len(cache_files)}  ({_human_size(cache_total_bytes)})")

            # Verify derived metadata BEFORE writing tarball.
            verified, missing = _verify_derived_metadata(cache_root)
            print(f"  derived artifacts verified: {len(verified)} OK; {len(missing)} missing")
            for fname in verified:
                print(f"    OK     {fname}")
            for entry in missing:
                print(f"    MISSING {entry}")
            if missing:
                print(
                    "\nERROR: derived artifact metadata check FAILED. "
                    "Refusing to write release tar.gz with untagged derived data. "
                    "Re-run scripts/build_derived_artifacts.py to repopulate.",
                    file=sys.stderr,
                )
                return 1

    grand_total_bytes = repo_total_bytes + cache_total_bytes
    grand_total_files = len(repo_files) + len(cache_files)
    print(f"\n  TOTAL: {grand_total_files} files, {_human_size(grand_total_bytes)}")

    if args.dry:
        # Print a small head of the file list for sanity inspection.
        head_n = 20
        print(f"\nFile plan (first {head_n} of {grand_total_files} files):")
        for p in (repo_files + cache_files)[:head_n]:
            try:
                rel = p.relative_to(repo_root) if repo_root in p.parents or repo_root == p.parent else p
            except ValueError:
                rel = p
            print(f"  {rel}")
        print("\nDry run — no tarball written.")
        return 0

    # ---- Stream tarball ---------------------------------------------------------
    out_path = Path(args.output)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    arcname_prefix = "v4msb_bench"
    with tarfile.open(out_path, mode="w:gz") as tar:
        for p in repo_files:
            arcname = f"{arcname_prefix}/{p.relative_to(repo_root).as_posix()}"
            tar.add(p, arcname=arcname, recursive=False)
        if cache_root is not None:
            for p in cache_files:
                arcname = (
                    f"{arcname_prefix}/data/dev_cache/"
                    f"{p.relative_to(cache_root).as_posix()}"
                )
                tar.add(p, arcname=arcname, recursive=False)

    dt = time.time() - t0
    out_size = out_path.stat().st_size
    print(
        f"\nWrote {out_path}  ({_human_size(out_size)}) in {dt:.1f}s"
        f"  · {grand_total_files} files inside"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
