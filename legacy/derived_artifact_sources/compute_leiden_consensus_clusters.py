"""LEGACY: paper Stage 1 sprint history. Source for derived artifact
cluster_membership.npz (Stage 1 of 2-stage pipeline; see also
`package_cluster_membership.py` for Stage 2).

Renamed from sprint internal name
`qa4_within_clusters/scripts/qa4_day2_main.py` for release readability.

Algorithm: CCG (z>4 intersect q<0.01) graph construction -> 3-graph +
3-algorithm community detection (100-seed Leiden consensus + Infomap +
Walktrap), with ARI cross-validation across algorithms. Stage 1 dumps
the full results to `qa4_day2_results_*.json` (intermediate, not shipped).

Pipeline stage: 1 of 2.
  Stage 1 (this file)                  -> qa4_day2_results_*.json
  Stage 2 (package_cluster_membership) -> cluster_membership.npz

Library: leidenalg (Python). Leiden seeds 0-99 -> consensus partition
(deterministic via co-cluster averaging + average-linkage hierarchy).

Contains lab-internal path conventions. Not actively maintained.
See data/cluster_membership.npz `_source_pipeline` metadata for provenance.
"""

"""Q-A 4 Day 2 main · 3-graph community detection + bootstrap + null pipeline.

Per brief.md v1.2.1 deviation §2 + §4-§7:

  Three graphs(并行):
    A  observed-z weighted graph (48K + z>4 ∩ q<0.01)
    B1 V4-density anchor (4.71%):  V4 same as A; MSB top-N by z
    B2 MSB-density anchor (8.02%): V4 top-N by z; MSB same as A
    C  PSTH-residual: z_resid = max(z_obs − z_shuffle_mean, 0)
       (待 48K shuffle 完成后单独跑)

  Per graph(per area V4/MSB):
    1. Three algorithms × consensus partition
       - Leiden(modularity, 100 random seeds → coclust matrix → consensus)
       - Infomap(map equation, deterministic via igraph)
       - Walktrap(random walk hierarchy → as_clustering)
    2. Pairwise ARI(Leiden vs Infomap, Leiden vs Walktrap, Infomap vs Walktrap)
    3. Bootstrap stability:80% sig pair sub-sample × 100 times → per-unit
       co-cluster fraction with original consensus
    4. Maslov-Sneppen rewire null × 1000 → modularity Q z-score
    5. Multi-threshold cluster ARI robustness(z>4 / 5 / 6 / 7 各跑一次 Leiden,
       Day 2 末附加;此脚本不做)

  Zero-degree unit handling:cluster_id = -1, stability = 0;Q-A 3 cluster
    mode 估计显式 exclude。

  Outputs:
    data/cluster_membership.npz
    data/cluster_summary.csv
    data/modularity_null.npz
    data/qa4_day2_summary.json
    figures/qa4_day2_*.png

Run:
  uv run python explorations/records/qa4_within_clusters/qa4_day2_main.py --graphs A,B1,B2
  (Graph C 等 shuffle 完成后用 --graphs C)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import igraph as ig
import leidenalg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))
from modern_neuro_encoder.utils.paper_v4msb_config import load_config

# ─── Parse session arg early ───
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--session", default="260330_Faladi_nsd1w_V4+MSB")
_args, _ = _parser.parse_known_args()

CFG = load_config(_args.session)
QA1_DIR = REPO_ROOT / "explorations/records/qa1_xarea_ccg/data"
QA4_DIR = REPO_ROOT / "explorations/records/qa4_within_clusters/data"
FIG_DIR = REPO_ROOT / "explorations/records/qa4_within_clusters/figures"
QA4_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Pull dim from session config (fallback: derive at runtime from reliability_*.npz)
N_V4 = CFG.session.n_units.get("V4", 447)
N_MSB = CFG.session.n_units.get("MSB", 428)
V4_OFFSET = 0
MSB_OFFSET = N_V4

# Graph A density anchors will be derived from sig pair counts at runtime
# (5377 V4 / 5837 MSB topology sig under R3 cycle on V4 447 / MSB 428)
V4_DENSITY = 5377 / (N_V4 * (N_V4 - 1) // 2)
MSB_DENSITY = 5837 / (N_MSB * (N_MSB - 1) // 2)

# Community detection params from config
_comm = CFG.analysis.community
LEIDEN_N_SEEDS = _comm.leiden_n_seeds
BOOTSTRAP_N = _comm.bootstrap_n_iter
BOOTSTRAP_FRAC = _comm.bootstrap_subsample_frac
NULL_N_REWIRE = _comm.null_n_iter
RNG_SEED = 2027

PALETTE = {"V4": "#1f77b4", "MSB": "#d62728"}


# ============ Adjacency builders ============
def load_qa1_summary():
    df = pd.read_csv(QA1_DIR / "ccg_summary_48k.csv")
    sig = np.load(QA1_DIR / "sig_pair_lists_48k.npz")
    return df, sig


def build_graph_A():
    """Observed-z weighted graph at z>4 ∩ q<0.01 FDR (Day 1 startup output)."""
    d = np.load(QA4_DIR / "adjacency_matrices.npz")
    A_v4 = d["A_v4"].astype(np.float32)
    A_msb = d["A_msb"].astype(np.float32)
    print(f"  [Graph A] V4 nnz={(A_v4>0).sum()//2}, MSB nnz={(A_msb>0).sum()//2}",
          flush=True)
    return A_v4, A_msb


def build_graph_B(anchor):
    """Density-matched control. anchor in {'v4', 'msb'}."""
    df, _ = load_qa1_summary()
    df_v4 = df[df["region"] == "R2_V4"].reset_index(drop=True)
    df_msb = df[df["region"] == "R3_MSB"].reset_index(drop=True)

    n_v4_max = len(df_v4)   # 85491
    n_msb_max = len(df_msb)  # 36856

    if anchor == "v4":
        # V4 anchor (4.71%): V4 → top 5663 by z (same as A); MSB → top 4.71% × 36856
        n_v4_keep = 5663
        n_msb_keep = int(round(V4_DENSITY * (N_MSB * (N_MSB - 1) // 2)))
    elif anchor == "msb":
        # MSB anchor (8.02%): V4 → top 8.02% × 120295; MSB → top 5328 (same as A)
        n_v4_keep = int(round(MSB_DENSITY * (N_V4 * (N_V4 - 1) // 2)))
        n_msb_keep = 5328
    else:
        raise ValueError(anchor)

    # Take top-N V4 / MSB pairs by z-score
    v4_top = df_v4.nlargest(n_v4_keep, "z_score")
    msb_top = df_msb.nlargest(n_msb_keep, "z_score")
    A_v4 = np.zeros((N_V4, N_V4), dtype=np.float32)
    A_msb = np.zeros((N_MSB, N_MSB), dtype=np.float32)
    for _, r in v4_top.iterrows():
        i, j = int(r["pair_a"]) - V4_OFFSET, int(r["pair_b"]) - V4_OFFSET
        if 0 <= i < N_V4 and 0 <= j < N_V4:
            A_v4[i, j] = float(r["z_score"])
            A_v4[j, i] = float(r["z_score"])
    for _, r in msb_top.iterrows():
        i, j = int(r["pair_a"]) - MSB_OFFSET, int(r["pair_b"]) - MSB_OFFSET
        if 0 <= i < N_MSB and 0 <= j < N_MSB:
            A_msb[i, j] = float(r["z_score"])
            A_msb[j, i] = float(r["z_score"])
    print(f"  [Graph B-{anchor}] V4 nnz={(A_v4>0).sum()//2} (target {n_v4_keep}), "
          f"MSB nnz={(A_msb>0).sum()//2} (target {n_msb_keep}); "
          f"density target {V4_DENSITY if anchor == 'v4' else MSB_DENSITY:.4%}",
          flush=True)
    return A_v4, A_msb


def build_graph_C():
    """PSTH-residual: z_resid = max(z_obs - z_shuffle, 0).

    GAP-C8 (R3 cycle, 2026-05-01): prefer prebuilt adjacency_matrices_C.npz
    (constructed externally with FDR-BH per region q<0.01 ∩ z_resid>4) when
    available; else fall back to legacy in-script z_resid>4 only build.
    """
    prebuilt = QA4_DIR / "adjacency_matrices_C.npz"
    if prebuilt.exists():
        d = np.load(prebuilt)
        A_v4 = d["A_v4"].astype(np.float32)
        A_msb = d["A_msb"].astype(np.float32)
        print(f"  [Graph C] prebuilt {prebuilt.name}: "
              f"V4 nnz={(A_v4>0).sum()//2}, MSB nnz={(A_msb>0).sum()//2}",
              flush=True)
        return A_v4, A_msb

    shuf_path = (Path("explorations/records/qa1_xarea_ccg/data/stim_shuffle_null/"
                  "stim_shuffle_null_within_48k.npz"))
    if not shuf_path.exists():
        raise FileNotFoundError(f"Graph C requires {shuf_path} (run "
                                  f"stim_shuffle_null_within_48k.py first)")
    df, sig = load_qa1_summary()
    df_v4 = df[df["region"] == "R2_V4"].reset_index(drop=True)
    df_msb = df[df["region"] == "R3_MSB"].reset_index(drop=True)
    z_obs = df["z_score"].values

    shuf = np.load(shuf_path, mmap_mode="r")
    z_shuf = np.array(shuf["z_score"])
    z_resid = np.maximum(z_obs - z_shuf, 0)

    # Legacy fallback: threshold z_resid > 4 directly (no FDR re-correction)
    r2_mask = (df["region"] == "R2_V4").values
    r3_mask = (df["region"] == "R3_MSB").values
    sig_resid_v4 = (z_resid > 4) & r2_mask
    sig_resid_msb = (z_resid > 4) & r3_mask

    A_v4 = np.zeros((N_V4, N_V4), dtype=np.float32)
    A_msb = np.zeros((N_MSB, N_MSB), dtype=np.float32)
    for idx in np.where(sig_resid_v4)[0]:
        r = df.iloc[idx]
        i, j = int(r["pair_a"]) - V4_OFFSET, int(r["pair_b"]) - V4_OFFSET
        A_v4[i, j] = float(z_resid[idx])
        A_v4[j, i] = float(z_resid[idx])
    for idx in np.where(sig_resid_msb)[0]:
        r = df.iloc[idx]
        i, j = int(r["pair_a"]) - MSB_OFFSET, int(r["pair_b"]) - MSB_OFFSET
        A_msb[i, j] = float(z_resid[idx])
        A_msb[j, i] = float(z_resid[idx])
    print(f"  [Graph C] V4 nnz={(A_v4>0).sum()//2}, MSB nnz={(A_msb>0).sum()//2}",
          flush=True)
    return A_v4, A_msb

# ============ igraph builder ============
def build_igraph(adj):
    n = adj.shape[0]
    iu = np.triu_indices_from(adj, k=1)
    weights = adj[iu]
    mask = weights > 0
    edges = list(zip(iu[0][mask].tolist(), iu[1][mask].tolist()))
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights[mask].tolist()
    return g


def get_active_idx(adj):
    """Indices of non-zero-degree units."""
    return np.where(adj.sum(axis=1) > 0)[0]


# ============ Community detection ============
def run_leiden(g, seed=42):
    return leidenalg.find_partition(g, leidenalg.ModularityVertexPartition,
                                       weights="weight", seed=seed)


def run_infomap(g):
    return g.community_infomap(edge_weights="weight")


def run_walktrap(g):
    return g.community_walktrap(weights="weight").as_clustering()


def consensus_leiden(g, n_seeds=LEIDEN_N_SEEDS):
    """Run Leiden n_seeds times → coclust matrix → average linkage hierarchical
    clustering on (1 - coclust) → consensus partition.

    Returns:
      consensus : (n,) consensus cluster labels
      coclust   : (n, n) co-clustering probability matrix
      Q_per_seed : (n_seeds,) modularity per seed
    """
    n = g.vcount()
    coc = np.zeros((n, n), dtype=np.float64)
    Q_per_seed = np.zeros(n_seeds)
    for s in range(n_seeds):
        p = run_leiden(g, seed=s)
        Q_per_seed[s] = p.quality()
        m = np.array(p.membership)
        for c in np.unique(m):
            idx = np.where(m == c)[0]
            for i in idx:
                coc[i, idx] += 1
    coc /= n_seeds

    # Hierarchical agglomerative clustering on (1 - coclust)
    dist = 1.0 - coc
    np.fill_diagonal(dist, 0)
    cond = squareform(dist, checks=False)
    Z = linkage(cond, method="average")
    consensus = fcluster(Z, t=0.5, criterion="distance") - 1  # 0-indexed
    return consensus, coc, Q_per_seed


def run_3algorithm(adj, label):
    """Run Leiden consensus + Infomap + Walktrap. Returns dict with
    memberships + ARI + modularity."""
    print(f"  [{label}] running 3 algorithms...", flush=True)
    n = adj.shape[0]
    active = get_active_idx(adj)
    if len(active) < 3:
        print(f"    [{label}] too few active nodes ({len(active)}); SKIP",
              flush=True)
        return None

    # Build subgraph on active nodes only
    adj_sub = adj[np.ix_(active, active)]
    g_sub = build_igraph(adj_sub)

    t = time.time()
    leiden_consensus, leiden_coc, Q_seeds = consensus_leiden(g_sub, LEIDEN_N_SEEDS)
    print(f"    Leiden ({LEIDEN_N_SEEDS} seeds → consensus): "
          f"n_cluster={len(np.unique(leiden_consensus))}, "
          f"Q range [{Q_seeds.min():.3f}, {Q_seeds.max():.3f}], "
          f"in {time.time()-t:.1f}s", flush=True)

    t = time.time()
    infomap_part = run_infomap(g_sub)
    infomap_mem = np.array(infomap_part.membership)
    Q_infomap = infomap_part.modularity
    print(f"    Infomap: n_cluster={len(np.unique(infomap_mem))}, Q={Q_infomap:.3f}, "
          f"in {time.time()-t:.1f}s", flush=True)

    t = time.time()
    walktrap_part = run_walktrap(g_sub)
    walktrap_mem = np.array(walktrap_part.membership)
    Q_walktrap = walktrap_part.modularity
    print(f"    Walktrap: n_cluster={len(np.unique(walktrap_mem))}, "
          f"Q={Q_walktrap:.3f}, in {time.time()-t:.1f}s", flush=True)

    # Pairwise ARI
    ari_lei_inf = adjusted_rand_score(leiden_consensus, infomap_mem)
    ari_lei_wlk = adjusted_rand_score(leiden_consensus, walktrap_mem)
    ari_inf_wlk = adjusted_rand_score(infomap_mem, walktrap_mem)
    print(f"    ARI: Leiden-Infomap={ari_lei_inf:.3f}, "
          f"Leiden-Walktrap={ari_lei_wlk:.3f}, "
          f"Infomap-Walktrap={ari_inf_wlk:.3f}", flush=True)

    # Map back to full unit indices (active idx)
    leiden_full = -np.ones(n, dtype=np.int32)
    infomap_full = -np.ones(n, dtype=np.int32)
    walktrap_full = -np.ones(n, dtype=np.int32)
    leiden_full[active] = leiden_consensus
    infomap_full[active] = infomap_mem
    walktrap_full[active] = walktrap_mem

    return {
        "active_idx": active,
        "leiden_consensus": leiden_full,
        "leiden_coc": leiden_coc,
        "leiden_Q_seeds": Q_seeds,
        "infomap": infomap_full,
        "infomap_Q": float(Q_infomap),
        "walktrap": walktrap_full,
        "walktrap_Q": float(Q_walktrap),
        "ari_leiden_infomap": float(ari_lei_inf),
        "ari_leiden_walktrap": float(ari_lei_wlk),
        "ari_infomap_walktrap": float(ari_inf_wlk),
    }


# ============ Bootstrap stability ============
def bootstrap_stability(adj, leiden_consensus_active, active_idx,
                        n_boot=BOOTSTRAP_N, frac=BOOTSTRAP_FRAC, seed=RNG_SEED):
    """Sub-sample 80% of edges × n_boot times; per-unit stability = mean
    co-cluster prob with consensus cluster members."""
    rng = np.random.default_rng(seed)
    n_active = len(active_idx)
    adj_sub = adj[np.ix_(active_idx, active_idx)]
    iu = np.triu_indices(n_active, k=1)
    edge_mask = adj_sub[iu] > 0
    edge_idx = np.where(edge_mask)[0]
    n_edges = len(edge_idx)
    n_keep = int(round(frac * n_edges))

    coc = np.zeros((n_active, n_active), dtype=np.float64)
    print(f"    bootstrap {n_boot}× × {n_keep}/{n_edges} edges", flush=True)
    for b in range(n_boot):
        keep = rng.choice(edge_idx, size=n_keep, replace=False)
        adj_b = np.zeros_like(adj_sub)
        for k in keep:
            i, j = iu[0][k], iu[1][k]
            adj_b[i, j] = adj_sub[i, j]
            adj_b[j, i] = adj_sub[j, i]
        g_b = build_igraph(adj_b)
        if g_b.ecount() < 2:
            continue
        m = np.array(run_leiden(g_b, seed=b).membership)
        for c in np.unique(m):
            idx = np.where(m == c)[0]
            for i in idx:
                coc[i, idx] += 1
    coc /= n_boot

    # Per-unit stability
    stability = np.zeros(n_active)
    for u in range(n_active):
        c = leiden_consensus_active[u]
        peers = np.where(leiden_consensus_active == c)[0]
        peers = peers[peers != u]
        if len(peers) > 0:
            stability[u] = coc[u, peers].mean()
    print(f"    bootstrap stability: median={np.median(stability):.3f}, "
          f"p25={np.quantile(stability, 0.25):.3f}, "
          f"p75={np.quantile(stability, 0.75):.3f}", flush=True)
    return stability, coc


# ============ Maslov-Sneppen rewire null ============
def maslov_sneppen_null(adj, n_iter=NULL_N_REWIRE, seed=RNG_SEED):
    """Degree-preserving rewire null (igraph SIMPLE rewire). Edge weights are
    re-permuted from original after rewire (igraph rewire strips edge attrs).

    Null hypothesis: graph with same degree distribution AND same edge weight
    distribution but random topology — tests if observed Q is non-randomly
    structured beyond degree + weight marginals.

    Returns Q_null distribution (using Leiden modularity).
    """
    rng = np.random.default_rng(seed)
    active = get_active_idx(adj)
    if len(active) < 3:
        return np.array([])
    adj_sub = adj[np.ix_(active, active)]
    g_orig = build_igraph(adj_sub)
    n_swaps = 5 * g_orig.ecount()
    orig_weights = np.array(g_orig.es["weight"], dtype=float)
    n_orig_edges = len(orig_weights)

    Q_null = np.full(n_iter, np.nan, dtype=float)
    print(f"    Maslov-Sneppen rewire null × {n_iter} (n_swaps_per_iter="
          f"{n_swaps}, n_edges={n_orig_edges})", flush=True)
    t = time.time()
    for i in range(n_iter):
        g_null = g_orig.copy()
        try:
            g_null.rewire(n=n_swaps, mode="simple")
        except Exception:
            continue
        n_edges_null = g_null.ecount()
        if n_edges_null != n_orig_edges:
            continue  # rare edge count drift
        # Re-assign weights: random permutation of original weights (native float)
        perm_w = rng.permutation(orig_weights).tolist()
        g_null.es["weight"] = perm_w
        try:
            Q_null[i] = leidenalg.find_partition(
                g_null, leidenalg.ModularityVertexPartition,
                weights="weight", seed=int(rng.integers(0, 1 << 31))
            ).quality()
        except Exception as e:
            if i < 3:
                print(f"      WARN rewire iter {i}: {e}", flush=True)
        if (i + 1) % 200 == 0:
            print(f"      rewire {i+1}/{n_iter} done, "
                  f"elapsed {time.time()-t:.1f}s", flush=True)
    Q_null_valid = Q_null[~np.isnan(Q_null)]
    print(f"    rewire null: {len(Q_null_valid)}/{n_iter} valid; "
          f"discarded {n_iter - len(Q_null_valid)}", flush=True)
    return Q_null_valid


# ============ Per-graph pipeline ============
def run_pipeline_per_area(adj, area, graph_label):
    label = f"{graph_label}-{area}"
    res_3alg = run_3algorithm(adj, label)
    if res_3alg is None:
        return None

    print(f"  [{label}] bootstrap stability...", flush=True)
    stability_active, boot_coc = bootstrap_stability(
        adj, res_3alg["leiden_consensus"][res_3alg["active_idx"]],
        res_3alg["active_idx"]
    )

    print(f"  [{label}] Maslov-Sneppen rewire null...", flush=True)
    Q_null = maslov_sneppen_null(adj)
    Q_obs = res_3alg["leiden_Q_seeds"].max()
    Q_null_mean = float(Q_null.mean()) if len(Q_null) else float("nan")
    Q_null_std = float(Q_null.std()) if len(Q_null) else float("nan")
    Q_z = (Q_obs - Q_null_mean) / Q_null_std if Q_null_std > 0 else float("nan")
    Q_p = (Q_null >= Q_obs).mean() if len(Q_null) else float("nan")
    print(f"    Q_obs={Q_obs:.3f}, Q_null mean={Q_null_mean:.3f}±{Q_null_std:.3f}, "
          f"z={Q_z:.2f}, p={Q_p:.4f}", flush=True)

    return {
        "graph": graph_label,
        "area": area,
        "n_units": int(adj.shape[0]),
        "n_active": int(len(res_3alg["active_idx"])),
        "n_edges": int((adj > 0).sum() // 2),
        "leiden_consensus": res_3alg["leiden_consensus"].tolist(),
        "infomap": res_3alg["infomap"].tolist(),
        "walktrap": res_3alg["walktrap"].tolist(),
        "ari_leiden_infomap": res_3alg["ari_leiden_infomap"],
        "ari_leiden_walktrap": res_3alg["ari_leiden_walktrap"],
        "ari_infomap_walktrap": res_3alg["ari_infomap_walktrap"],
        "leiden_n_clusters": int(len(np.unique(res_3alg["leiden_consensus"][res_3alg["leiden_consensus"] >= 0]))),
        "infomap_n_clusters": int(len(np.unique(res_3alg["infomap"][res_3alg["infomap"] >= 0]))),
        "walktrap_n_clusters": int(len(np.unique(res_3alg["walktrap"][res_3alg["walktrap"] >= 0]))),
        "leiden_Q_max": float(res_3alg["leiden_Q_seeds"].max()),
        "leiden_Q_seeds_mean": float(res_3alg["leiden_Q_seeds"].mean()),
        "infomap_Q": res_3alg["infomap_Q"],
        "walktrap_Q": res_3alg["walktrap_Q"],
        "Q_null_mean": Q_null_mean,
        "Q_null_std": Q_null_std,
        "Q_z_score": Q_z,
        "Q_null_p": float(Q_p),
        "stability_median": float(np.median(stability_active)) if len(stability_active) else float("nan"),
        "stability_p25": float(np.quantile(stability_active, 0.25)) if len(stability_active) else float("nan"),
        "stability_p75": float(np.quantile(stability_active, 0.75)) if len(stability_active) else float("nan"),
        "stability_frac_gt_0.7": float((stability_active > 0.7).mean()) if len(stability_active) else float("nan"),
        "active_idx": res_3alg["active_idx"].tolist(),
        "stability_active": stability_active.tolist(),
        "Q_null": Q_null.tolist(),
    }


# ============ Top-level ============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs", default="A,B1,B2",
                        help="Comma-separated graph labels: A, B1 (V4-anchor), "
                             "B2 (MSB-anchor), C (PSTH-residual)")
    args = parser.parse_args()

    graph_labels = args.graphs.split(",")
    print("=" * 70)
    print(f"Q-A 4 Day 2 main · graphs={graph_labels} · "
          f"Leiden seeds={LEIDEN_N_SEEDS} bootstrap={BOOTSTRAP_N} "
          f"null rewire={NULL_N_REWIRE}")
    print("=" * 70)
    t_total = time.time()

    all_results = []
    for label in graph_labels:
        print(f"\n[Graph {label}]", flush=True)
        if label == "A":
            A_v4, A_msb = build_graph_A()
        elif label == "B1":
            A_v4, A_msb = build_graph_B("v4")
        elif label == "B2":
            A_v4, A_msb = build_graph_B("msb")
        elif label == "C":
            A_v4, A_msb = build_graph_C()
        else:
            raise ValueError(f"unknown graph label: {label}")

        for area, adj in [("V4", A_v4), ("MSB", A_msb)]:
            t_pip = time.time()
            res = run_pipeline_per_area(adj, area, label)
            if res is not None:
                all_results.append(res)
                print(f"  [Graph {label}, {area}] pipeline {time.time()-t_pip:.1f}s",
                      flush=True)

    # Save full results
    out_path = QA4_DIR / f"qa4_day2_results_{'_'.join(graph_labels)}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)

    # Summary table
    summary_rows = []
    for r in all_results:
        summary_rows.append({
            "graph": r["graph"], "area": r["area"],
            "n_units": r["n_units"], "n_active": r["n_active"],
            "n_edges": r["n_edges"],
            "leiden_n_clusters": r["leiden_n_clusters"],
            "infomap_n_clusters": r["infomap_n_clusters"],
            "walktrap_n_clusters": r["walktrap_n_clusters"],
            "leiden_Q_max": r["leiden_Q_max"],
            "infomap_Q": r["infomap_Q"],
            "walktrap_Q": r["walktrap_Q"],
            "Q_null_mean": r["Q_null_mean"],
            "Q_z_score": r["Q_z_score"],
            "Q_null_p": r["Q_null_p"],
            "ari_leiden_infomap": r["ari_leiden_infomap"],
            "ari_leiden_walktrap": r["ari_leiden_walktrap"],
            "ari_infomap_walktrap": r["ari_infomap_walktrap"],
            "stability_median": r["stability_median"],
            "stability_frac_gt_0.7": r["stability_frac_gt_0.7"],
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(QA4_DIR / f"qa4_day2_summary_{'_'.join(graph_labels)}.csv",
                   index=False)
    print(f"\nSaved summary CSV with {len(summary_rows)} rows", flush=True)
    print("\n[Summary table]", flush=True)
    print(df_sum.to_string(index=False), flush=True)

    print(f"\nTotal: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
