"""Download v4msb_bench cache from HuggingFace.

The cache is hosted as a HuggingFace dataset repo (see ``REPO_ID``). End users
fetch it via :func:`download_cache`, which thinly wraps
``huggingface_hub.snapshot_download`` and then verifies SHA-256 checksums of
every shipped file against ``data/checksums.txt``.

CLI entry point: ``v4msb-bench-download --target <local_dir>``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO_ID = "Xiaohong07/v4msb-neuropixels-benchmark"


def download_cache(
    *,
    target: str | Path,
    revision: str = "main",
    verify_checksums: bool = True,
    quiet: bool = False,
    repo_id: str = REPO_ID,
) -> Path:
    """Download the v4msb_bench cache from HuggingFace into ``target``.

    Parameters
    ----------
    target : str | Path
        Local directory to populate. Will be created if missing. ``~`` is
        expanded.
    revision : str, optional
        Git revision (branch / tag / commit hash) of the HF dataset repo.
        Default ``"main"``.
    verify_checksums : bool, optional
        If True (default), verify SHA-256 of every shipped cache file against
        ``data/checksums.txt`` after download. Mismatches raise
        :class:`ValueError`.
    quiet : bool, optional
        Suppress progress prints.
    repo_id : str, optional
        Override the HuggingFace dataset repo ID (for testing).

    Returns
    -------
    pathlib.Path
        The local cache root (resolved absolute path).

    Raises
    ------
    ValueError
        If any file fails checksum verification.
    """
    from huggingface_hub import snapshot_download

    target_path = Path(target).expanduser().resolve()
    target_path.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(target_path),
        local_dir_use_symlinks=False,
    )
    cache_root = Path(path)
    if verify_checksums:
        _verify_checksums(cache_root, quiet=quiet)
    return cache_root


def _verify_checksums(cache_root: Path, *, quiet: bool = False) -> None:
    """Verify SHA-256 of every entry in ``data/checksums.txt``.

    Missing files are tolerated (e.g. optional ``model_predictions/`` shards).
    Mismatched files raise :class:`ValueError` (P0 fail).

    Parameters
    ----------
    cache_root : pathlib.Path
        The local cache directory containing the downloaded files.
    quiet : bool, optional
        Suppress the success summary print.

    Raises
    ------
    ValueError
        If any file's SHA-256 does not match the expected value.
    """
    checksums_path = (
        Path(__file__).resolve().parent.parent.parent.parent / "data" / "checksums.txt"
    )
    if not checksums_path.exists():
        if not quiet:
            print(
                f"WARNING: checksums.txt not found at {checksums_path}; "
                "skipping verify"
            )
        return

    expected: dict[str, str] = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sha, fname = line.split(maxsplit=1)
        expected[fname] = sha

    mismatches: list[tuple[str, str, str]] = []
    verified = 0
    for fname, exp_sha in expected.items():
        fpath = cache_root / fname
        if not fpath.exists():
            # Missing files allowed (e.g., optional model_predictions shards).
            continue
        h = hashlib.sha256()
        with fpath.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8192), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != exp_sha:
            mismatches.append((fname, exp_sha[:12], actual[:12]))
        else:
            verified += 1

    if mismatches:
        msg = "Checksum mismatch:\n" + "\n".join(
            f"  {f}: expected {e}..., got {a}..." for f, e, a in mismatches
        )
        raise ValueError(msg)
    if not quiet:
        print(f"Checksums OK: {verified} files verified")


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``v4msb-bench-download``.

    Parameters
    ----------
    argv : list[str] | None
        Optional argv override (used by unit tests).

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(
        description="Download v4msb_bench cache from HuggingFace.",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Local target directory (will be created if missing).",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="HF dataset revision (branch / tag / commit). Default: main.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 checksum verification after download.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress informational output.",
    )
    args = parser.parse_args(argv)
    path = download_cache(
        target=args.target,
        revision=args.revision,
        verify_checksums=not args.no_verify,
        quiet=args.quiet,
    )
    if not args.quiet:
        print(f"Cache at: {path}")
        print(f"Set: export V4MSB_BENCH_CACHE={path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
