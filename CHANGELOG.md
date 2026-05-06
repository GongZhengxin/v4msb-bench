# Changelog

All notable changes to v4msb_bench are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0rc1] - 2026-05-07

Release candidate for NeurIPS 2026 anonymous review. Full feature set
locked; the `0.1.0` final tag is reserved for camera-ready post-acceptance.

### Added
- 5 main evaluation axes (B1, B2, B3, B5, B7) -- paper Table 1.
- 3 supplementary axes (B4 dual-metric, B4b sequence-match, B6 3-lens RRR
  + cluster pattern overlap) -- paper M.4-M.8.
- 9 controls (T1-A through T3-D) -- paper Section M.
- 4 console-script entry points: `v4msb-bench-{quick,reproduce-main,
  reproduce-supp,prepare-snapshot}` (Stage 4) + `v4msb-bench-download`
  (Stage 5).
- 3 Jupyter notebooks (quickstart, B1 walkthrough, model comparison).
- 3 analysis utilities (B4 PC trajectory plot, B7 raw alignment plot,
  cross-axis comparison DataFrame + heatmap).
- HuggingFace dataset card + auto-Croissant frontmatter.
- HuggingFace download.py with sha256 checksum verify.
- Anonymous review prep guide (`.github/ANONYMOUS_PREP.md`).
- CI workflow (Linux + macOS, Python 3.11/3.12).
- Legacy sprint script archive (`legacy/sprints/`) for derived artifact
  provenance.

### Notes
- HF dataset: https://huggingface.co/datasets/Xiaohong07/v4msb-neuropixels-benchmark
  (Xiaohong07 is the anonymous review handle -- see ANONYMOUS_PREP.md
  Section 6 for camera-ready de-anonymization plan).
- Tested locally on Windows + Linux + macOS; CI matrix runs Linux + macOS
  for stability (Windows long-path + Tk fragility on some configs).
- `MPLBACKEND=Agg` is forced by `tests/conftest.py` to avoid TkAgg crashes
  on systems with broken Tk (some Windows base-conda installs).

### Anchors verified bitwise / exact (paper anchors)
- T1-B V4 D_eff_nc = 61.010258 (anchor 61.010257) -- same-seed bitwise.
- B4 V4 L_pearson = 2793.86 (anchor 2793.86) -- bitwise.
- B4 V4 L_crossnobis = 1312.12 (anchor 1312.12) -- bitwise.
- B6 lens-3c MSB top-1 overlap = [1.0, 1.0, 1.0, 1.0] EXACT -- sender-asymmetry signature.
- T3-A M4 vs M3 V4 align peak = +20.13% -- bitwise.

### Reserved for future
- `0.1.0` final tag -- camera-ready, real author/URL fields restored.
- `0.2.0` -- feature additions post-NeurIPS-2026 review feedback.

[0.1.0rc1]: https://huggingface.co/datasets/Xiaohong07/v4msb-neuropixels-benchmark
