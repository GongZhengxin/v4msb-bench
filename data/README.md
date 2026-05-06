# V4MSB Benchmark Data

## Hosting

HuggingFace Datasets Hub: `https://huggingface.co/datasets/[ANONYMIZED-USERNAME]/v4msb-benchmark`

For NeurIPS double-blind review, anonymous mirror at: `[ANONYMIZED-4OPEN-OR-HF-ANON-URL]`

## Contents

| File | Approx. size | Description |
|---|---|---|
| `psth_5ms.npz` | TBD GB | Trial-averaged PSTH; keys `v4_psth` (447, 10072, 60), `msb_psth` (428, 10072, 60); 5 ms bins, post-onset-aligned |
| `reliability_v4.npz` | TBD MB | Per-unit Spearman-Brown corrected split-half reliability (V4) |
| `reliability_msb.npz` | TBD MB | Same for MSB |
| `noise_ceiling_5ms.npz` | TBD MB | Split-A (per-(image, unit) trajectory) + Split-B (per-(bin, unit) image-tuning) reliability arrays for the 993 test images |
| `test_split.json` | TBD KB | NSD train/test stim_index split (9007 / 993) + FOB localizer indices |
| `model_predictions/` | TBD GB | M1/M2/M3/M4 readout predictions on the 993 test images (Stage 2+) |
| `b4_crossnobis_rdm.npz` | TBD MB | **Derived**. Pre-computed crossnobis-Mahalanobis RDM (38-bin, V4 + MSB) -- see Stage 3 release notes. |
| `b4b_best_layer_arrays.npz` | TBD KB | **Derived**. Pre-computed B4b layer-time RSA best-layer 38-bin sequences per (ref_DNN, source, area). |
| `cluster_membership.npz` | TBD KB | **Derived**. Pre-computed B6 within-area cluster membership arrays. |
| `t1a_d_eff_traj_v4.npz` | ~4 KB | **Derived**. Pre-computed T1-A architectural-ceiling D_eff trajectory (60 bins, V4); sprint v1.6 anchor 214.91 in eval window [60, 200] ms. |

(Sizes filled in at Stage 5 release prep.)

**cluster_membership.npz** reproducibility: requires 2-stage pipeline.
Stage 1 (`legacy/derived_artifact_sources/compute_leiden_consensus_clusters.py`)
generates `qa4_day2_results_*.json` (intermediate, ~tens of MB, NOT shipped --
lab-internal storage). Stage 2 (`package_cluster_membership.py`) repackages
results.json into the shipped npz. Library: `leidenalg` (Python pip install).
100-seed Leiden consensus + Infomap + Walktrap, ARI cross-validation.
Deterministic via averaging (no per-run seed effect).

## License

Code: MIT (see top-level `LICENSE`).
Data: CC-BY 4.0 (this directory).

The neural recordings were collected under [ANONYMIZED] institutional
animal-care protocol approval. Stimulus images are from the Natural Scenes
Dataset (Allen et al., 2022) -- see <https://naturalscenesdataset.org/> for
NSD's own license terms.

## Download

```bash
# Recommended (uses huggingface_hub.snapshot_download)
python data/download.py --target ~/.v4msb_bench/cache/
```

Alternative for users who prefer the `datasets` library:

```python
from datasets import load_dataset
ds = load_dataset("[ANONYMIZED-USERNAME]/v4msb-benchmark", split="test")
```

## Croissant metadata

HF Datasets Hub auto-generates Croissant metadata from the dataset card
YAML frontmatter. Validate with:

```bash
mlcroissant validate \
  --dataset https://huggingface.co/api/datasets/[ANONYMIZED]/v4msb-benchmark/croissant
```

## Checksums

See `checksums.txt` (added at Stage 5 release prep). After download:

```bash
python -m v4msb_bench.data.verify_checksums --cache ~/.v4msb_bench/cache/
```

## Citation

```bibtex
@inproceedings{anonymized2026v4msb,
  title={[ANONYMIZED title]},
  author={[ANONYMIZED]},
  booktitle={NeurIPS 2026 Datasets and Benchmarks Track},
  year={2026}
}
```

## Using v4msb_bench from Python / CLI / Notebooks

### CLI

```bash
v4msb-bench-quick                   # 5-min anchor verify
v4msb-bench-reproduce-main          # paper Table 1 main results
v4msb-bench-reproduce-supp          # paper section M.8 supp + controls
v4msb-bench-prepare-snapshot        # anonymous tarball for reviewers
```

All commands honour the same 3-tier cache resolution as the Python loaders
(`cache_path=` arg > `V4MSB_BENCH_CACHE` env > `~/.v4msb_bench/cache/`).
Pass `--help` to any command for full options.

### Python

```python
import v4msb_bench

psth   = v4msb_bench.load_psth(area="v4")
nc_a   = v4msb_bench.load_noise_ceiling(area="v4", split="A")
nc_b   = v4msb_bench.load_noise_ceiling(area="v4", split="B")
preds  = v4msb_bench.load_model_predictions(model="M4", area="v4")

from v4msb_bench.evaluation.main_axes.b1_psth_baseline import evaluate_b1
out = evaluate_b1(
    psth=psth,
    predictions=preds,
    noise_ceiling_A=nc_a,
    noise_ceiling_B=nc_b,
    area="v4",
)
print(out["numerical_results"]["metric_b_norm"]["median"])  # ~0.624 for M3
```

The other 7 axes follow the same pattern:
`evaluate_b{2,3,5,7}` in `evaluation.main_axes.*`,
`evaluate_b4 / evaluate_b4b / evaluate_b6` in `evaluation.supp_axes.*`,
and the 9 controls in `evaluation.controls.*`.

### Notebooks

```bash
uv run jupyter notebook notebooks/01_quickstart.ipynb           # ~2 min
uv run jupyter notebook notebooks/02_axis_b1_walkthrough.ipynb  # ~3 min
uv run jupyter notebook notebooks/03_compare_models.ipynb       # ~7 min, manual run recommended
```

Notebook 03 (`compare_models`) sweeps all 5 main + 3 supp axes across 4
models x 2 areas; manual cell-by-cell execution is recommended over
`nbconvert --execute` because intermediate plots benefit from inspection.

## Downloading the cache from HuggingFace

The full benchmark cache is hosted on HuggingFace at
`Xiaohong07/v4msb-neuropixels-benchmark` (anonymous-author dataset repo).

CLI:

```bash
v4msb-bench-download --target ~/.v4msb_bench/cache/
```

Python:

```python
from v4msb_bench.data.download import download_cache

cache_path = download_cache(target="~/.v4msb_bench/cache/")
```

SHA-256 checksum verification (against `data/checksums.txt`) is on by
default. Pass `--no-verify` (CLI) or `verify_checksums=False` (Python) to
skip — useful only when re-using a partially-downloaded cache. Mismatches
raise `ValueError` and abort the call.

