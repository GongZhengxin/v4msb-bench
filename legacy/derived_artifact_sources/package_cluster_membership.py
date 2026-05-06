"""LEGACY: paper Stage 1 sprint history. Source for derived artifact
cluster_membership.npz (Stage 2 repackager; see also
`compute_leiden_consensus_clusters.py` for Stage 1).

Renamed from sprint internal name
`qa4_within_clusters/scripts/extract_cluster_deliverables.py` for release
readability.

Algorithm: reads qa4_day2_results_*.json (Stage 1 output) and repackages
the per-(graph, area, algorithm) cluster assignments into
cluster_membership.npz with the derived-artifact metadata block (so
v4msb_bench loaders accept it).

Pipeline stage: 2 of 2.
  Stage 1 (compute_leiden_consensus_clusters) -> qa4_day2_results_*.json
  Stage 2 (this file)                          -> cluster_membership.npz

Library: numpy stdlib. Deterministic (no random).

Contains lab-internal path conventions. Not actively maintained.
See data/cluster_membership.npz `_source_pipeline` metadata for provenance.
"""

"""Q-A 4 Day 2 末 · extract cluster_membership.npz + modularity_null.npz +
cluster_summary.csv from qa4_day2_results_*.json.

Background (gap correction 2026-04-28):
  qa4_day2_main.py 的 docstring 承诺产出 cluster_membership.npz / cluster_summary.csv /
  modularity_null.npz,但 main() 实际只 dump 全部 results 到 qa4_day2_results_*.json
  与 qa4_day2_summary_*.csv。底层数据完整,只是 deliverable schema 没拆开。
  本脚本补齐 brief.md §41-47 spec 要求的 deliverable 文件。

Output schema:
  cluster_membership.npz:
    graphs (str list), areas (str list), algorithms (str list)
    For each (graph, area, alg) combination:
      cluster_id_{graph}_{area}_{alg}: (n_unit,) int32, -1 = zero-degree
      stability_{graph}_{area}: (n_unit,) float, -1 if not active (only Leiden has stability)
    active_idx_{graph}_{area}: (n_active,) int32

  modularity_null.npz:
    For each (graph, area):
      Q_null_{graph}_{area}: (n_iter,) float64
      Q_obs_{graph}_{area}: scalar float64
      Q_z_{graph}_{area}: scalar float64
      Q_p_{graph}_{area}: scalar float64

  cluster_summary.csv:
    Per (graph, area, cluster_id) row with cols:
      graph, area, cluster_id, n_units, mean_z_internal, mean_z_external,
      modularity_contribution, stability_median (Leiden only)

Run:
  uv run python explorations/records/qa4_within_clusters/extract_cluster_deliverables.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


QA1_DIR = Path("explorations/records/qa1_xarea_ccg/data")
QA4_DIR = Path("explorations/records/qa4_within_clusters/data")

N_V4 = 447   # Phase R3 2026-04-30: was 491
N_MSB = 428  # Phase R3 2026-04-30: was 365
V4_OFFSET = 0
MSB_OFFSET = 447  # Phase R3 2026-04-30: was 491


def load_all_results():
    """Load qa4_day2_results JSONs (A_B1_B2 and C) into a dict keyed by (graph, area)."""
    res_dict = {}
    for fname in ["qa4_day2_results_A_B1_B2.json", "qa4_day2_results_C.json"]:
        p = QA4_DIR / fname
        if not p.exists():
            print(f"  [WARN] missing {p}", flush=True)
            continue
        with open(p) as f:
            results = json.load(f)
        for r in results:
            key = (r["graph"], r["area"])
            res_dict[key] = r
    print(f"  loaded {len(res_dict)} (graph, area) results", flush=True)
    return res_dict


def build_cluster_membership_npz(res_dict, out_path):
    """Pack per-unit cluster ids + stability into npz."""
    arrs = {}
    graphs = sorted(set(g for g, _ in res_dict.keys()))
    areas = sorted(set(a for _, a in res_dict.keys()))
    arrs["graphs"] = np.array(graphs)
    arrs["areas"] = np.array(areas)
    arrs["algorithms"] = np.array(["leiden", "infomap", "walktrap"])
    for (g, a), r in res_dict.items():
        n = r["n_units"]
        arrs[f"cluster_id_{g}_{a}_leiden"] = np.array(r["leiden_consensus"], dtype=np.int32)
        arrs[f"cluster_id_{g}_{a}_infomap"] = np.array(r["infomap"], dtype=np.int32)
        arrs[f"cluster_id_{g}_{a}_walktrap"] = np.array(r["walktrap"], dtype=np.int32)

        # Stability (Leiden only,Bootstrap stability defined on active idx).
        # Map back to full unit space: stability=-1 for non-active.
        stab_full = -np.ones(n, dtype=np.float32)
        active = np.array(r["active_idx"], dtype=np.int32)
        stab_active = np.array(r["stability_active"], dtype=np.float32)
        if len(stab_active) == len(active):
            stab_full[active] = stab_active
        arrs[f"stability_{g}_{a}"] = stab_full
        arrs[f"active_idx_{g}_{a}"] = active

    np.savez_compressed(out_path, **arrs)
    print(f"  saved {out_path} ({len(arrs)} keys)", flush=True)


def build_modularity_null_npz(res_dict, out_path):
    arrs = {}
    for (g, a), r in res_dict.items():
        Q_null = np.array(r["Q_null"], dtype=np.float64)
        arrs[f"Q_null_{g}_{a}"] = Q_null
        arrs[f"Q_obs_{g}_{a}"] = np.float64(r["leiden_Q_max"])
        arrs[f"Q_z_{g}_{a}"] = np.float64(r["Q_z_score"])
        arrs[f"Q_p_{g}_{a}"] = np.float64(r["Q_null_p"])
        arrs[f"Q_null_mean_{g}_{a}"] = np.float64(r["Q_null_mean"])
        arrs[f"Q_null_std_{g}_{a}"] = np.float64(r["Q_null_std"])
    np.savez_compressed(out_path, **arrs)
    print(f"  saved {out_path} ({len(arrs)} keys)", flush=True)


def build_cluster_summary_csv(res_dict, out_path):
    """Per-cluster aggregation:n_units / mean internal z / mean external z /
    modularity contribution / stability median.

    Internal z = mean z of edges within cluster (intra-cluster coupling).
    External z = mean z of edges crossing cluster boundary.
    Modularity contribution: per-cluster contribution to Q (Newman).
    """
    # Load adjacency (Graph A) for z-score lookups
    A_path = QA4_DIR / "adjacency_matrices.npz"
    if A_path.exists():
        A_data = np.load(A_path)
        adj_v4 = A_data["A_v4"]
        adj_msb = A_data["A_msb"]
    else:
        print(f"  [WARN] {A_path} not found; mean_z fields will be NaN", flush=True)
        adj_v4 = adj_msb = None

    rows = []
    for (g, a), r in sorted(res_dict.items()):
        leiden = np.array(r["leiden_consensus"])
        stab_full = -np.ones_like(leiden, dtype=np.float32)
        active = np.array(r["active_idx"])
        stab_active = np.array(r["stability_active"], dtype=np.float32)
        if len(stab_active) == len(active):
            stab_full[active] = stab_active

        # Use Graph A adjacency for z-score reference (regardless of g; for B/C
        # the cluster partitions are different but we report z under THE SAME
        # underlying observed-z as Graph A for comparability).
        if a == "V4" and adj_v4 is not None:
            adj_full = adj_v4
        elif a == "MSB" and adj_msb is not None:
            adj_full = adj_msb
        else:
            adj_full = None

        cluster_ids = np.unique(leiden[leiden >= 0])
        for c in cluster_ids:
            mem_idx = np.where(leiden == c)[0]
            n_mem = len(mem_idx)

            # Mean internal / external z (using Graph A adjacency as reference)
            mean_z_int = np.nan
            mean_z_ext = np.nan
            modul_contrib = np.nan
            if adj_full is not None and n_mem >= 2:
                sub = adj_full[np.ix_(mem_idx, mem_idx)]
                iu = np.triu_indices_from(sub, k=1)
                int_w = sub[iu]
                int_w_pos = int_w[int_w > 0]
                if len(int_w_pos) > 0:
                    mean_z_int = float(int_w_pos.mean())
                # External: edges from mem_idx to non-mem
                non_mem = np.setdiff1d(np.arange(adj_full.shape[0]), mem_idx)
                if len(non_mem) > 0:
                    cross = adj_full[np.ix_(mem_idx, non_mem)]
                    cross_pos = cross[cross > 0]
                    if len(cross_pos) > 0:
                        mean_z_ext = float(cross_pos.mean())

                # Newman modularity contribution: (e_cc - a_c²) / total_W
                total_W = adj_full[np.triu_indices_from(adj_full, k=1)].sum()
                if total_W > 0:
                    e_cc = int_w.sum()  # internal edge weights × 2 / 2 = sum once
                    # Cluster total degree (incident edge weights)
                    a_c = adj_full[mem_idx].sum() / 2  # half because adj symmetric
                    modul_contrib = (e_cc / total_W) - (a_c / total_W) ** 2

            stab_mem = stab_full[mem_idx]
            stab_mem_valid = stab_mem[stab_mem >= 0]

            rows.append({
                "graph": g,
                "area": a,
                "cluster_id": int(c),
                "n_units": int(n_mem),
                "mean_z_internal": mean_z_int,
                "mean_z_external": mean_z_ext,
                "modularity_contribution": modul_contrib,
                "stability_median": (float(np.median(stab_mem_valid))
                                       if len(stab_mem_valid) > 0 else np.nan),
                "stability_frac_gt_0.7": (float((stab_mem_valid > 0.7).mean())
                                            if len(stab_mem_valid) > 0 else np.nan),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  saved {out_path} ({len(df)} cluster rows)", flush=True)
    return df


def main():
    print("=" * 70)
    print("Q-A 4 cluster deliverables extraction (gap correction)")
    print("=" * 70)

    print("\n[Stage 1] Load qa4_day2_results JSONs", flush=True)
    res_dict = load_all_results()
    if not res_dict:
        print("  ERROR: no results loaded", flush=True)
        return

    print("\n[Stage 2] Build cluster_membership.npz", flush=True)
    build_cluster_membership_npz(res_dict, QA4_DIR / "cluster_membership.npz")

    print("\n[Stage 3] Build modularity_null.npz", flush=True)
    build_modularity_null_npz(res_dict, QA4_DIR / "modularity_null.npz")

    print("\n[Stage 4] Build cluster_summary.csv (per-cluster aggregation)",
          flush=True)
    df = build_cluster_summary_csv(res_dict, QA4_DIR / "cluster_summary.csv")
    print("\n[Summary table]")
    print(df.round(3).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
