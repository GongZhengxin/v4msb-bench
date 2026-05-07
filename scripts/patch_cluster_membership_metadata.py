"""Patch ``cluster_membership.npz`` to embed ``_compute_args`` metadata.

Stage 5 (Branch C) addition: the original Stage 3 build embedded the basic
metadata block (``_artifact_kind``, ``_source_pipeline``, ``_raw_inputs_required``,
``_caveat``). For full reproducibility audit (transparency-mode tarball with
``legacy/`` included) we also embed the exact compute args used by the Stage 1
sprint pipeline (``legacy/derived_artifact_sources/compute_leiden_consensus_clusters.py``
-> ``package_cluster_membership.py``) -- library, n_seeds, graph construction,
consensus method, etc.

The new field is stored as ``np.array(json.dumps(compute_args))`` (numpy 0-d
string array). Loaders treat it as OPTIONAL — older artifacts that lack
``_compute_args`` continue to load fine.

Usage::

    uv run python scripts/patch_cluster_membership_metadata.py \\
        --cache /path/to/dev_cache

The script loads ``<cache>/cluster_membership.npz``, adds (or overwrites)
``_compute_args``, and re-writes the file with ``np.savez_compressed``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


COMPUTE_ARGS: dict[str, object] = {
    "library": "leidenalg",
    "n_seeds": 100,
    "seed_range": "0-99",
    "graph_construction": "CCG_z>4_q<0.01",
    "consensus": "100-seed_coclust_avg_linkage",
    "stage_1_script": "compute_leiden_consensus_clusters.py",
    "stage_2_script": "package_cluster_membership.py",
}

SOURCE_PIPELINE = (
    "legacy/derived_artifact_sources/compute_leiden_consensus_clusters.py + "
    "package_cluster_membership.py"
)

COMPUTE_COMMAND = (
    "uv run python legacy/derived_artifact_sources/compute_leiden_consensus_clusters.py "
    "&& uv run python legacy/derived_artifact_sources/package_cluster_membership.py"
)


def patch_one(npz_path: Path) -> None:
    """Add ``_compute_args`` to a cluster_membership.npz in-place (rewrite)."""
    if not npz_path.exists():
        raise FileNotFoundError(f"cluster_membership.npz not at {npz_path}")
    print(f"  loading {npz_path}")
    with np.load(npz_path, allow_pickle=True) as d:
        arrays: dict[str, np.ndarray] = {k: d[k] for k in d.files}

    compute_args_blob = np.array(json.dumps(COMPUTE_ARGS))
    source_pipeline_blob = np.array(SOURCE_PIPELINE)
    compute_command_blob = np.array(COMPUTE_COMMAND)

    fields_current = (
        str(arrays.get("_compute_args", "")) == str(compute_args_blob)
        and str(arrays.get("_source_pipeline", "")) == str(source_pipeline_blob)
        and str(arrays.get("_compute_command", "")) == str(compute_command_blob)
    )
    if fields_current:
        print("  _compute_args + _source_pipeline + _compute_command already current; "
              "skipping rewrite")
        return
    print("  metadata fields stale or missing; will overwrite")

    arrays["_compute_args"] = compute_args_blob
    arrays["_source_pipeline"] = source_pipeline_blob
    arrays["_compute_command"] = compute_command_blob
    np.savez_compressed(npz_path, **arrays)
    size_mb = npz_path.stat().st_size / 1e6
    print(f"  wrote patched cluster_membership.npz ({size_mb:.2f} MB)")
    print(f"  _compute_args json blob length: {len(json.dumps(COMPUTE_ARGS))}")
    print(f"  _source_pipeline: {SOURCE_PIPELINE}")
    print(f"  _compute_command: {COMPUTE_COMMAND}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Path to the dev cache directory containing cluster_membership.npz.",
    )
    args = parser.parse_args(argv)

    cache: Path = args.cache
    if not cache.is_dir():
        print(f"ERROR: --cache must be a directory: {cache}", file=sys.stderr)
        return 1

    print(f"Patching cluster_membership.npz under {cache}")
    patch_one(cache / "cluster_membership.npz")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
