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
| `b4_crossnobis_rdm.npz` | TBD MB | **Derived**. Pre-computed crossnobis-Mahalanobis RDM (38-bin, V4 + MSB) — see Stage 3 release notes. |
| `b4b_best_layer_arrays.npz` | TBD KB | **Derived**. Pre-computed B4b layer-time RSA best-layer 38-bin sequences per (ref_DNN, source, area). |
| `cluster_membership.npz` | TBD KB | **Derived**. Pre-computed B6 within-area cluster membership arrays. |
| `t1a_d_eff_traj_v4.npz` | ~4 KB | **Derived**. Pre-computed T1-A architectural-ceiling D_eff trajectory (60 bins, V4); sprint v1.6 anchor 214.91 in eval window [60, 200] ms. |

(Sizes filled in at Stage 5 release prep.)

## License

Code: MIT (see top-level `LICENSE`).
Data: CC-BY 4.0 (this directory).

The neural recordings were collected under [ANONYMIZED] institutional
animal-care protocol approval. Stimulus images are from the Natural Scenes
Dataset (Allen et al., 2022) — see <https://naturalscenesdataset.org/> for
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
