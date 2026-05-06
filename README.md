# V4MSB Benchmark

> [Anonymous version for NeurIPS 2026 Datasets and Benchmarks Track review]

V4MSB is a benchmark for evaluating dynamic representation in deep vision models against macaque V4 + MSB cortical recordings. It includes:

- **Dataset**: 875 reliable units (447 V4 + 428 MSB), 10,072 NSD natural images, 5 ms-bin trial-averaged PSTH, simultaneous Neuropixels recording.
- **5 main axes** of evaluation: PSTH baseline (B1), within-trial phase reordering (B2), population dimensionality (B3), cross-area temporal asymmetry (B5), covariance prescription (B7).
- **3 supplementary axes**: RDM trajectory (B4), layer × time RSA (B4b), RRR cluster mode alignment (B6).
- **8 controls**: random-feature D_eff (T1-A), noise-corrected D_eff via cross-validated covariance (T1-B), reliability filter sweep (T1-D), D_eff cross-validation (T1-E), K-sweep (T2-D), M4 prescription bundle (T3-A/B/C/D).

## Quick start

### 1. Install

```bash
git clone <repo-url>
cd v4msb-bench
pip install -e .
```

### 2. Configure cache location

The benchmark expects PSTH cache + reliability + noise-ceiling files at a single root directory.

**Reviewer / end user** (recommended; downloads from HuggingFace):

```bash
python data/download.py --target ~/.v4msb_bench/cache/
```

**Developer / contributor** (point at an existing cache):

```bash
# Set the env var to wherever your cache lives.
# This var is workstation-specific — never commit a real path to the repo.
export V4MSB_BENCH_CACHE=<your-cache-dir>
```

The loader resolves cache root in this order (no fallback to any project-internal path):

1. Explicit `cache_path=` argument (highest priority)
2. `V4MSB_BENCH_CACHE` environment variable
3. `~/.v4msb_bench/cache/`
4. Otherwise: `FileNotFoundError` with the two messages above

### 3. Quick verify

```bash
bash scripts/quick_verify.sh
```

Runs the 5 main axes on a 50-unit × 100-image shipped subset (`data/small_subset/`) in under 5 minutes. Verifies that your environment is set up correctly.

### 4. Reproduce paper main results

```bash
bash scripts/reproduce_main_results.sh
```

Full reproduction: feature extraction → readout fitting → 5 main axes evaluation. Outputs to `results/`.

### 5. Reproduce supplementary results

```bash
bash scripts/reproduce_supp_results.sh
```

3 supplementary axes (B4, B4b, B6) + 8 controls.

## Cite

```bibtex
@inproceedings{anonymized2026v4msb,
  title={[ANONYMIZED title]},
  author={[ANONYMIZED]},
  booktitle={NeurIPS 2026 Datasets and Benchmarks Track},
  year={2026}
}
```

## License

Code: MIT (see `LICENSE`). Data: CC-BY 4.0 (see `data/README.md`).

## Documentation

- `notebooks/01_quickstart.ipynb` — 5-axis evaluation tutorial (recommended starting point).
- `notebooks/02_axis_b1_walkthrough.ipynb` — detailed B1 PSTH baseline walkthrough.
- `notebooks/03_compare_models.ipynb` — side-by-side comparison of all 4 model variants.
- `data/README.md` — dataset description, license, download, checksums.
