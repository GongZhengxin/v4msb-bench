"""One-time extraction of 3 derived artifacts to v4msb_bench cache.

Each artifact npz is tagged with metadata fields documenting its provenance
per spec §A v2:

    _artifact_kind = "derived"
    _source_pipeline = path to sprint script that produced it
    _compute_command = how to regenerate from raw inputs
    _raw_inputs_required = list of cache filenames the source pipeline reads
    _caveat = human-readable warning that this is pre-computed

Loaders in v4msb_bench validate ``_artifact_kind == "derived"`` before use.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.stats import rankdata


def _save_with_metadata(path: Path, **arrays_and_meta) -> None:
    np.savez_compressed(path, **arrays_and_meta)
    size_mb = path.stat().st_size / 1e6
    print(f"  wrote {path.name}: {size_mb:.1f} MB")


def build_b4_crossnobis_rdm(target: Path, source_npz: Path) -> None:
    """B4 crossnobis RDM (per area, n_bin × n_pair).

    Source: ``rdm_t_5ms_38bin_447v4_428msb.npz`` produced by
    legacy/derived_artifact_sources/compute_crossnobis_rdm.py.
    """
    print("\n=== Derived artifact 1/3: b4_crossnobis_rdm.npz ===")
    src = np.load(source_npz)
    print(f"  source keys: {list(src.files)[:8]}")
    # Source already has rdm_v4_triu + rdm_msb_triu pre-vectorized.
    rdm_v4_triu = np.asarray(src["rdm_v4_triu"], dtype=np.float32)
    rdm_msb_triu = np.asarray(src["rdm_msb_triu"], dtype=np.float32)
    bin_centers_ms = np.asarray(src["bin_centers_ms"], dtype=np.float64)
    n_img = int(src["n_v4_unit"]) if "n_image" not in src.files else int(src["n_image"])
    # n_image derived from upper-tri size: n_pair = n_img * (n_img - 1) / 2.
    n_pair = rdm_v4_triu.shape[1]
    # Solve n_image: n_img(n_img-1)/2 = n_pair → n_img = (1 + sqrt(1 + 8*n_pair)) / 2
    n_img = int((1 + np.sqrt(1 + 8 * n_pair)) / 2)
    print(f"  V4 triu shape: {rdm_v4_triu.shape}, MSB triu shape: {rdm_msb_triu.shape}, n_image={n_img}")
    metadata = {
        "_artifact_kind": np.array("derived"),
        "_source_pipeline": np.array("legacy/derived_artifact_sources/compute_crossnobis_rdm.py"),
        "_compute_command": np.array(
            "uv run python legacy/derived_artifact_sources/compute_crossnobis_rdm.py"
        ),
        "_raw_inputs_required": np.array(["raster_5ms_v4.npz", "raster_5ms_msb.npz"]),
        "_caveat": np.array(
            "Pre-computed crossnobis-Mahalanobis RDM; LedoitWolf-shrunk Sigma_hat from "
            "trial residuals, 2-fold image-wise split. Recompute requires raster + "
            "shrinkage estimator pipeline (~10 min on full data)."
        ),
    }
    _save_with_metadata(
        target / "b4_crossnobis_rdm.npz",
        rdm_triu_v4=rdm_v4_triu,
        rdm_triu_msb=rdm_msb_triu,
        bin_centers_ms=bin_centers_ms,
        n_image=np.int64(n_img),
        **metadata,
    )


def build_b4b_best_layer_arrays(target: Path, source_jsons: dict[str, Path]) -> None:
    """B4b layer-time RSA best_layer 38-bin sequences per (source, area, ref_DNN).

    Source: ``T1.8.2_B4b_layer_time_RSA.json`` (ResNet50 reference) +
    ``T1.8.3_B4b_*.json`` (DINOv3 reference).
    """
    print("\n=== Derived artifact 2/3: b4b_best_layer_arrays.npz ===")
    arrays: dict[str, np.ndarray] = {}
    for ref_dnn, json_path in source_jsons.items():
        if json_path is None or not json_path.exists():
            continue
        d = json.loads(json_path.read_text())
        bl_t = d.get("best_layer_t", {})
        # bl_t is dict[source_area] = list[38] of layer-indices (e.g. "neural_v4")
        for source_area, seq in bl_t.items():
            if isinstance(seq, list) and len(seq) > 0:
                key = f"{ref_dnn}__{source_area}"
                arrays[key] = np.asarray(seq, dtype=np.int64)

    print(f"  collected {len(arrays)} best_layer sequences (sample keys: "
          f"{sorted(arrays)[:3]} ...)")
    metadata = {
        "_artifact_kind": np.array("derived"),
        "_source_pipeline": np.array(
            "legacy/scripts/sprint_v18_2/t1.8.2_b4b_layer_time_rsa.py + "
            "sprint_v18_3/t1.8.3_b4b_cross_dnn_rsa.py"
        ),
        "_compute_command": np.array(
            "uv run python legacy/scripts/sprint_v18_2/t1.8.2_b4b_layer_time_rsa.py"
        ),
        "_raw_inputs_required": np.array([
            "raster_5ms_v4.npz", "raster_5ms_msb.npz",
            "<ref_DNN_h5_cache_NOT_shipped_~174GB>",
        ]),
        "_caveat": np.array(
            "Pre-computed best_layer 38-bin sequences per (ref_DNN, source, area). "
            "Recompute requires DNN feature h5 cache (~174 GB) which is NOT shipped; "
            "see legacy/CONTRIBUTING.md for retraining workflow."
        ),
    }
    _save_with_metadata(target / "b4b_best_layer_arrays.npz", **arrays, **metadata)


def build_cluster_membership(target: Path, source_npz: Path) -> None:
    """B6 cluster membership artifact."""
    print("\n=== Derived artifact 3/3: cluster_membership.npz ===")
    src = np.load(source_npz, allow_pickle=True)
    print(f"  source keys: {list(src.files)[:10]}")
    arrays = {k: src[k] for k in src.files}
    compute_args = {
        "library": "leidenalg",
        "n_seeds": 100,
        "seed_range": "0-99",
        "graph_construction": "CCG_z>4_q<0.01",
        "consensus": "100-seed_coclust_avg_linkage",
        "stage_1_script": "compute_leiden_consensus_clusters.py",
        "stage_2_script": "package_cluster_membership.py",
    }
    metadata = {
        "_artifact_kind": np.array("derived"),
        "_source_pipeline": np.array(
            "legacy/derived_artifact_sources/compute_leiden_consensus_clusters.py + "
            "package_cluster_membership.py"
        ),
        "_compute_command": np.array(
            "uv run python legacy/derived_artifact_sources/compute_leiden_consensus_clusters.py "
            "&& uv run python legacy/derived_artifact_sources/package_cluster_membership.py"
        ),
        "_raw_inputs_required": np.array(["psth_5ms.npz", "noise_ceiling_5ms.npz"]),
        "_caveat": np.array(
            "Pre-computed cluster membership (Leiden/Infomap/Walktrap on 4 graph variants). "
            "Recompute requires within-area community detection pipeline."
        ),
        "_compute_args": np.array(json.dumps(compute_args)),
    }
    _save_with_metadata(target / "cluster_membership.npz", **arrays, **metadata)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--b4-rdm-source", type=Path, required=True)
    parser.add_argument("--b4b-resnet-json", type=Path, required=True)
    parser.add_argument("--b4b-dinov3-json", type=Path, required=False)
    parser.add_argument("--b4b-resnet-npz", type=Path, required=False)
    parser.add_argument("--cluster-source", type=Path, required=True)
    args = parser.parse_args(argv)

    args.target.mkdir(parents=True, exist_ok=True)
    print(f"Target: {args.target}")

    build_b4_crossnobis_rdm(args.target, args.b4_rdm_source)

    src_jsons = {"resnet50": args.b4b_resnet_json}
    if args.b4b_dinov3_json:
        src_jsons["dinov3"] = args.b4b_dinov3_json
    if args.b4b_resnet_npz:
        src_jsons["resnet50_npz"] = args.b4b_resnet_npz
    build_b4b_best_layer_arrays(args.target, src_jsons)

    build_cluster_membership(args.target, args.cluster_source)
    print("\n=== Derived artifact extraction complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
