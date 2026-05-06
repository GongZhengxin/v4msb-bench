---
license: cc-by-4.0
size_categories:
  - 100M<n<1B
task_categories:
  - feature-extraction
  - other
tags:
  - neuroscience
  - macaque-neurophysiology
  - V4
  - parietal-cortex
  - NSD
  - representational-similarity
  - simultaneous-recording
  - Neuropixels
pretty_name: V4+MSB Simultaneous Neuropixels Benchmark
configs:
  - config_name: psth_5ms
    data_files:
      - split: full
        path: psth_5ms.npz
  - config_name: raster_5ms
    data_files:
      - split: v4
        path: raster_5ms_v4.npz
      - split: msb
        path: raster_5ms_msb.npz
  - config_name: derived
    data_files:
      - split: b4_crossnobis_rdm
        path: b4_crossnobis_rdm.npz
      - split: b4b_best_layer_arrays
        path: b4b_best_layer_arrays.npz
      - split: cluster_membership
        path: cluster_membership.npz
      - split: t1a_d_eff_traj_v4
        path: t1a_d_eff_traj_v4.npz
citation: |
  @misc{anonymous_v4msb_2026,
    title  = {V4+MSB Simultaneous Neuropixels Benchmark for NeurIPS 2026},
    author = {Anonymous},
    year   = {2026},
    note   = {Under double-blind review at NeurIPS 2026}
  }
---

# V4+MSB Simultaneous Neuropixels Benchmark

Simultaneous Neuropixels recordings from macaque cortical area V4 and the
medial superior bank (MSB) of the intraparietal sulcus during passive viewing
of natural images from the Natural Scenes Dataset (NSD). Released as a
benchmark for evaluating dynamic-population structure in modern deep vision
encoders.

## At a glance

- **875 reliability-passing units** (447 V4 + 428 MSB), simultaneously
  recorded with two Neuropixels probes.
- **10000 NSD natural images**, 4 to 12 repetitions per image, plus a 72-image
  FOB localizer subset retained for completeness.
- **5 ms PSTH** spanning a 300 ms post-onset window (60 bins per trial).
- **Split-half noise ceilings** (Spearman-Brown corrected) at the per-image
  trajectory and per-bin tuning levels for the canonical 993-image, 12-rep
  test subset.
- **Pre-computed derived artifacts** for the four supplementary axes
  (B4 crossnobis RDM, B4b best-layer indices, B6 within-area cluster lens,
  T1-A architectural-ceiling D_eff trajectory) so reviewers can re-run paper
  analyses without re-deriving from raster.
- **Frozen baseline-model predictions** for four reference encoders
  (M1/M2/M3/M4) on the test images.

## Files

| File | Contents |
|---|---|
| `psth_5ms.npz` | Trial-averaged PSTH at 5 ms; keys `v4_psth` (447, 10072, 60), `msb_psth` (428, 10072, 60), `unique_stim`, `trial_count_v4`, `trial_count_msb`, `bin_centers_ms`, `bin_width_ms`, `smoothing_method`. |
| `raster_5ms_v4.npz`, `raster_5ms_msb.npz` | Per-trial 5 ms binned raster for fix-success NSD-test trials; keys `raster_5ms` (n_unit, n_test_trial, 60), `trial_stim_index`, `bin_centers_ms`, `unit_id`, `pre_onset_ms`, `post_onset_ms`. |
| `reliability_v4.npz`, `reliability_msb.npz` | Per-unit Spearman-Brown corrected split-half reliability; keys `unit_id`, `r_full`, `pass_mask`, `mean_fr`, `test_reliab` (one row per channel in raw UnitProp ordering). The `pass_mask` filters to the canonical 447 V4 / 428 MSB reliability-passing subset at threshold 0.16. |
| `noise_ceiling_5ms.npz` | Split-half reliability for the 993 test images; keys `reliability_A_v4` (993, 447), `reliability_A_msb` (993, 428), `reliability_B_v4` (60, 447), `reliability_B_msb` (60, 428), `test_stim`, `bin_centers_ms`, `n_split`. |
| `test_split.json` | NSD train / test stim_index split (9007 / 993, both 1-indexed) plus 72 FOB localizer indices. |
| `b2_floor.npz` | Within-phase split-half drift floor per unit (50 split-half permutations averaged over early and late windows). |
| `b4_crossnobis_rdm.npz` | **Derived.** Pre-computed crossnobis-Mahalanobis RDM at 38 evaluation bins for V4 and MSB (LedoitWolf-shrunk covariance, 2-fold image-wise split). |
| `b4b_best_layer_arrays.npz` | **Derived.** Pre-computed B4b layer-time RSA best-layer 38-bin sequences per (ref_DNN, source, area). |
| `cluster_membership.npz` | **Derived.** Pre-computed B6 within-area cluster-membership arrays (Leiden community detection on RRR-aligned graphs). |
| `t1a_d_eff_traj_v4.npz` | **Derived.** Pre-computed T1-A architectural-ceiling D_eff trajectory (60 bins, V4); sprint v1.6 anchor 214.91 in the [60, 200] ms eval window. |
| `model_predictions/` | Frozen M1/M2/M3/M4 readout predictions for the 993 test images, per area; keys `y_test`, `yp_test` (image, time_bin, unit), `test_stim`, `bin_centers_ms`. |

The four files marked **Derived** carry an `_artifact_kind = "derived"` tag
along with `_source_pipeline`, `_raw_inputs_required`, and `_caveat` metadata
fields. The Python loaders refuse to use untagged derived data.

## Reproducibility

All analysis code lives in the GitHub repo (anonymized for double-blind
review): [ANONYMIZED-URL]. The repo ships console-script entry points that
reproduce every paper number from this cache:

- `v4msb-bench-quick` — 5 minute anchor-match smoke check.
- `v4msb-bench-reproduce-main` — paper Table 1 main-axis results.
- `v4msb-bench-reproduce-supp` — paper Section M.8 supplementary axes plus
  controls.
- `v4msb-bench-prepare-snapshot` — anonymous tarball builder for reviewers.

## Quick usage

```python
import os
from v4msb_bench.data.download import download_cache

cache_path = download_cache(target="~/.v4msb_bench/cache/")
os.environ["V4MSB_BENCH_CACHE"] = str(cache_path)

import v4msb_bench
psth = v4msb_bench.load_psth(area="v4")
nc_a = v4msb_bench.load_noise_ceiling(area="v4", split="A")
```

The CLI form is:

```bash
v4msb-bench-download --target ~/.v4msb_bench/cache/
export V4MSB_BENCH_CACHE=~/.v4msb_bench/cache/
v4msb-bench-quick
```

Checksums are verified by default; pass `--no-verify` to skip.

## License

- Code: MIT (see top-level `LICENSE`).
- Data (this dataset): CC-BY 4.0.

The neural recordings were collected under [ANONYMIZED] institutional
animal-care protocol approval. Stimulus images are from the Natural Scenes
Dataset (Allen et al., 2022); see <https://naturalscenesdataset.org/> for
NSD's own license terms.

## Citation

```bibtex
@misc{anonymous_v4msb_2026,
  title  = {V4+MSB Simultaneous Neuropixels Benchmark for NeurIPS 2026},
  author = {Anonymous},
  year   = {2026},
  note   = {Under double-blind review at NeurIPS 2026}
}
```
