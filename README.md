# V4MSB Benchmark

> [Anonymous version for NeurIPS 2026 Datasets and Benchmarks Track review]

V4MSB is a benchmark for evaluating dynamic population representation in deep
vision models against macaque V4 + MSB (mid-superior-bank) cortical recordings.
875 reliable units (447 V4 + 428 MSB) were recorded with simultaneous
Neuropixels probes while the macaque viewed 10,072 NSD natural images.
We supply trial-averaged 5 ms-bin PSTH, 4 frozen baseline-model readout
predictions, and 8 evaluation axes (5 main + 3 supplementary) plus 9 controls.

## Quickstart (5-min reviewer path)

```bash
git clone <release_url> v4msb_bench
cd v4msb_bench
python -m venv .venv
# Activate the venv:
#   Linux/macOS:  source .venv/bin/activate
#   Windows PS:   .\.venv\Scripts\Activate.ps1
python -m pip install -e .[dev]

# Option A: point at an existing cache directory
export V4MSB_BENCH_CACHE=./data/dev_cache
# Option B: download the anonymous reviewer snapshot (~XX GB) via:
#   python -m v4msb_bench.data.download --target ~/.v4msb_bench/cache/

v4msb-bench-quick    # ~5 min smoke verify
```

> **Important on Windows**: always invoke pip as `python -m pip ...` rather
> than bare `pip ...`. On systems with multiple Python installations
> (system Python + miniconda + uv venv) bare `pip` may resolve to the wrong
> interpreter via PATH, silently installing into a different environment.
> `python -m pip` always uses the active Python's pip.

### Downloading the data

The benchmark ships in two flavours:

| Flavour | Size | Contents | Use case |
|---|---|---|---|
| **Lite tarball** (`v4msb_bench_release_v0.1.tar.xz`) | ~397 MB (xz) | psth + raster + 4 small derived + reliability + noise_ceiling + M1 V4/MSB + M4 V4 predictions | OpenReview supp upload (cap 500 MB), fresh-extracted `v4msb-bench-quick` |
| **Full HF dataset** | ~1.7 GB | Lite + b4_crossnobis_rdm.npz + M2/M3 V4/MSB + M4 MSB predictions | `v4msb-bench-reproduce-{main,supp}` full sweep |

Lite -> Full upgrade path (after extracting the tarball):

```bash
v4msb-bench-download --target ./data/dev_cache/
export V4MSB_BENCH_CACHE=./data/dev_cache/
```

`v4msb-bench-download` invokes `huggingface_hub.snapshot_download` against
`Xiaohong07/v4msb-neuropixels-benchmark`, verifies sha256 against
`data/checksums.txt` after fetch, and overlays the missing M2/M3 +
b4_crossnobis files into the lite cache. Pass `--no-verify` to skip the
post-download checksum check.

If you run `v4msb-bench-quick` from the lite tarball without first running
`v4msb-bench-download`, the CLI exits cleanly with code 2 and prints the
download command (no Python traceback). The 2-step flow is the canonical
reviewer cold-start.

### Quick verify B6 lens-3c lite-mode result

`v4msb-bench-quick` reports B6 lens-3c MSB top-1 cluster overlap as
`[1.0, NaN, NaN, 1.0]` on the lite tarball -- the M2/M3 cells are NaN
because the release tarball ships only M1 + M4 predictions for fast
cold-start (~50 s). The M1 + M4 cells equal `1.0` EXACT, which is the
sender-asymmetry signature anchored in paper Sec B6.

The full 4-model anchor `[1.0, 1.0, 1.0, 1.0]` (and the V4 receiver-side
`[0.0, 0.0, 0.0, 0.5]` heterogeneity) is reproduced via the 2-step flow:

```bash
v4msb-bench-download                           # downloads M2/M3 + b4_crossnobis (~1.6 GB)
v4msb-bench-reproduce-supp --area both --axes b6
cat results/supp/b6_v4.json | jq .numerical_results.lens_3c_msb_topk_overlap
cat results/supp/b6_v4.json | jq .numerical_results.lens_3c_v4_topk_overlap
```

See paper Sec M.8 for the full sender-asymmetry numbers and narrative
rationale based on the 4-model anchor table.

## CLI tools

| Command | Wall-clock | What it does |
|---|---|---|
| `v4msb-bench-quick` | <5 min | Smoke verify B1 + B5 + B7 + B6 anchors on the shipped dev cache |
| `v4msb-bench-reproduce-main --area both` | ~10 min | All 5 main axes x 4 models x 2 areas -> `results/main/` |
| `v4msb-bench-reproduce-supp --area both` | ~15 min | 3 supp axes + 9 controls -> `results/supp/` |
| `v4msb-bench-prepare-snapshot --output release.tar.gz` | <1 min | Anonymous reviewer snapshot tarball |

`--area` accepts `v4`, `msb`, or `both` (default `both` for the reproduce
commands). All commands accept `--help` for full option listings.

## Notebooks

| Notebook | Wall-clock | Topic |
|---|---|---|
| `notebooks/01_quickstart.ipynb` | ~2 min | Load data + B1 + B5 walkthrough |
| `notebooks/02_axis_b1_walkthrough.ipynb` | ~3 min | B1 deep dive across 4 models x 2 areas |
| `notebooks/03_compare_models.ipynb` | ~5-7 min | Full 5 main + 3 supp axes comparison heatmap (manual nbconvert recommended) |

Launch with:

```bash
uv run jupyter notebook notebooks/01_quickstart.ipynb
```

## Paper anchors / reproduction

The `v4msb-bench-reproduce-{main,supp}` commands write per-axis JSON outputs
that match the following bitwise / EXACT anchors quoted in the paper. These
are also asserted by the smoke harness (`tests/smoke/`):

- T1-B V4 noise-corrected `D_eff_nc` = `61.010258` (bitwise via raster pipeline)
- B4 RDM `L_pearson` = `2793.86`, `L_crossnobis` = `1312.12` (bitwise)
- B6 lens-3c MSB top-1 cluster recovery = `[1.0, 1.0, 1.0, 1.0]` EXACT
  (sender asymmetry signature)
- T3-A M4 vs M3 align peak gain = `+20.13%` (bitwise)
- B1 V4 M3 metric_b_norm median ~ `0.624`

See `docs/anchors.md` (in release tarball) for the full list.

## Repository layout

```
src/v4msb_bench/
  data/             # cache loaders, 3-tier resolution
  evaluation/
    main_axes/      # b1, b2, b3, b5, b7
    supp_axes/      # b4, b4b, b6
    controls/       # t1a, t1b (critical), t1d, t1e, t2d, t3a..t3d
  features/         # raw feature extraction
  models/           # readout + prediction loaders
  analysis/         # plotting + comparison utilities
  utils/            # shared helpers
tests/              # ~100 pytest cases + smoke harness
notebooks/          # 3 reviewer-facing tutorials
data/               # dev cache + small subset shipped for smoke
configs/            # YAML configs per axis
scripts/            # build_*_artifact.py helpers
```

### Windows note (long-path support)

Installing the `notebooks` or `dev` extras on Windows can fail with
`ERROR: Could not install packages due to an OSError: [Errno 2] No such
file or directory` -- this is the 260-character path limit hitting
`jupyterlab-widgets` deeply-nested extension files. Two paths:

1. Enable Long Path Support: as Administrator, run
   `reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem"
    /v LongPathsEnabled /t REG_DWORD /d 1`
   then reboot.
2. Use `uv` instead of stdlib pip: `uv pip install -e ".[notebooks]"` --
   uv handles long paths more gracefully on Windows.

The minimal `[test]` extra always installs cleanly. Reviewers running
`v4msb-bench-quick` only need `[test]` (matplotlib is auto-installed
via `[notebooks]` if you want to run the Jupyter tutorials).

## Tests

```bash
uv run pytest tests/                                        # ~100 passes, <2 min
uv run python tests/smoke/stage3_supp_controls.py           # full anchor smoke, ~7 min
```

The pytest suite uses synthetic fixtures and runs without the data cache.
The smoke harnesses require `V4MSB_BENCH_CACHE` to point at a real cache.

The test session forces matplotlib's headless `Agg` backend
(`tests/conftest.py` sets `MPLBACKEND=Agg`). If you run tests outside
pytest and hit `_tkinter.TclError: Can't find a usable init.tcl`
(common on Windows base-conda installs with broken Tk), set
`MPLBACKEND=Agg` in the environment before invoking Python.

## Documentation

- `data/README.md` -- dataset description, license, download, checksums,
  Python / CLI / notebook usage examples.
- `notebooks/01_quickstart.ipynb` -- recommended starting point for users.
- Per-axis evaluator docstrings -- see
  `src/v4msb_bench/evaluation/{main_axes,supp_axes,controls}/*.py`.

### Anonymous review

This release candidate (`0.1.0rc1`) is the NeurIPS 2026 double-blind
review version. Author / institution / repository URL fields are
intentionally placeholdered; see `.github/ANONYMOUS_PREP.md` for the
full anonymity workflow and post-acceptance de-anonymization checklist.

## License

Code: MIT (see `LICENSE`). Data: CC-BY 4.0 (see `data/README.md`).

## Citation

```bibtex
@inproceedings{anonymized2026v4msb,
  title={[ANONYMIZED title]},
  author={[ANONYMIZED]},
  booktitle={NeurIPS 2026 Datasets and Benchmarks Track},
  year={2026}
}
```
