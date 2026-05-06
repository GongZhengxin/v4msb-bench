# Legacy sprint scripts — provenance archive

This directory ships the original Stage 1 sprint scripts that produced
the 3 derived artifacts shipped in the v4msb_bench cache (t1a, b4 crossnobis,
cluster_membership). They are kept for full reproducibility audit but are
NOT actively maintained — they reference lab-internal paths and helpers
that won't exist in this release-only checkout.

| Artifact | Pipeline location |
|---|---|
| `t1a_d_eff_traj_v4.npz` | `sprints/sprint_v16/t1a_control2_random_feature_Deff.py` |
| `b4_crossnobis_rdm.npz` | `sprints/sprint_v18_2/recompute_neural_rdm_5ms_38bin.py` |
| `cluster_membership.npz` | 2-stage: `sprints/qa4_within_clusters/qa4_day2_main.py` -> `extract_cluster_deliverables.py` |

To re-derive an artifact, restore the lab-internal helpers (path adapters
under `modern_neuro_encoder.utils.schema_adapter`, raw raster + RF + CCG
inputs from the upstream Neuropixels pipeline) and run the script. The
shipped derived .npz embeds `_source_pipeline` metadata pointing to the
exact script used to build it.

`prepare_snapshot.py` excludes `legacy/` by default. Pass `--include-legacy`
for the transparency-mode tarball intended for ICLR/NeurIPS supplementary
or audit submissions.
