# Legacy derived-artifact source archive

This directory ships the original Stage 1 sprint scripts that produced the
3 derived artifacts shipped in the v4msb_bench cache. Files were renamed
from their lab-internal sprint names to function-descriptive names for
release-quality reviewer readability; each file's docstring header records
the original sprint path so audits can be reproduced against the source
monorepo.

These scripts are kept for full reproducibility audit but are NOT actively
maintained -- they reference lab-internal paths and helpers
(`modern_neuro_encoder.utils.schema_adapter`, raw raster + CCG inputs,
QA9 RF cache) that won't exist in this release-only checkout.

## File <-> artifact <-> axis mapping

| Renamed file (this directory) | Derived artifact | v4msb_bench axis | Original sprint name |
|---|---|---|---|
| `compute_random_feature_d_eff_ceiling.py` | `t1a_d_eff_traj_v4.npz` | T1-A control (architectural ceiling) | `scripts/sprint_v16/t1a_control2_random_feature_Deff.py` |
| `compute_crossnobis_rdm.py` | `b4_crossnobis_rdm.npz` | B4 RDM trajectory (crossnobis path) | `scripts/sprint_v18_2/recompute_neural_rdm_5ms_38bin.py` |
| `compute_leiden_consensus_clusters.py` | `cluster_membership.npz` (Stage 1) | B6 lens-3c sender asymmetry | `qa4_within_clusters/scripts/qa4_day2_main.py` |
| `package_cluster_membership.py` | `cluster_membership.npz` (Stage 2) | B6 lens-3c sender asymmetry | `qa4_within_clusters/scripts/extract_cluster_deliverables.py` |

`cluster_membership.npz` is produced by a 2-stage pipeline:

```
compute_leiden_consensus_clusters.py
  (CCG z>4 q<0.01 -> 100-seed Leiden consensus + Infomap + Walktrap)
        |
        v
qa4_day2_results_*.json   (intermediate, NOT shipped: ~tens of MB)
        |
        v
package_cluster_membership.py
  (repackage into shipped .npz with derived metadata block)
        |
        v
cluster_membership.npz
```

## Re-deriving an artifact

To re-derive an artifact, restore the lab-internal helpers (path adapters
under `modern_neuro_encoder.utils.schema_adapter`, raw raster + RF + CCG
inputs from the upstream Neuropixels pipeline) and run the script. The
shipped derived `.npz` embeds `_source_pipeline` metadata pointing to the
exact file (under this `legacy/derived_artifact_sources/` directory) used
to build it.

`cluster_membership.npz` carries an additional `_compute_args` field that
records the leidenalg seed range, graph construction parameters, and
2-stage script names for full audit transparency.

## Snapshot exclusion

`prepare_snapshot.py` excludes `legacy/` by default. Pass `--include-legacy`
for the transparency-mode tarball intended for ICLR/NeurIPS supplementary
or audit submissions.
