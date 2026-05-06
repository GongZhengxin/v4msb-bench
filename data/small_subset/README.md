# Small subset (shipped in repo)

50 V4 + 50 MSB highest-reliability units × 100 random NSD test images × 60 bin
× 5 ms. Used by `tests/`, `scripts/quick_verify.sh`, and the `notebooks/`
quickstart. Total compressed size ≤ 10 MB (within GitHub repo size).

## Files

| File | Shape | Dtype | Description |
|---|---|---|---|
| `psth_subset_50unit.npz` | `v4_psth (50, 100, 60)`, `msb_psth (50, 100, 60)` | float32 | Trial-averaged PSTH, sliced from full cache |
| `reliability_v4_subset.npz` | unit_id (50,), test_reliab (50,) | int64 / float64 | Top-50-reliability V4 unit IDs + their reliability values |
| `reliability_msb_subset.npz` | unit_id (50,), test_reliab (50,) | int64 / float64 | Same for MSB |
| `noise_ceiling_subset.npz` | reliability_A_v4 (100, 50), reliability_A_msb (100, 50), reliability_B_v4 (60, 50), reliability_B_msb (60, 50), test_stim (100,) | float64 | Split-half noise ceiling restricted to the subset |
| `test_split_subset.json` | dict | — | Train/test/12-rep IDs filtered to the 100 sampled test images |
| `predictions_subset_50unit.npz` | y_test, yp_test (M1..M4 × V4/MSB), each (50, 100, 60) | float32 | M1/M2/M3/M4 predictions on the same 100 images × 50 units, for stage 2 fixtures |

## How it was generated

Run once on a workstation with the full cache (env `V4MSB_BENCH_CACHE` set):

```bash
python scripts/generate_small_subset.py \
    --output data/small_subset/ \
    --n-unit-per-area 50 \
    --n-image 100 \
    --rng-seed 2026
```

The generator selects the top-50 highest-`test_reliab` units per area and a
100-image random subset of the 993 test images (RNG seeded for
reproducibility). The shipped subset is **deterministic** given seed=2026.

## Important: this subset is NOT representative

Anchor numbers reproduced from this subset can deviate from the full
447 + 428 unit cache by up to ±5–10% for any given axis. Stage-3
`tests/test_reproducibility.py` uses a documented ±5% tolerance.
Reviewer first-glance trust comes from the full pipeline at
`scripts/reproduce_main_results.sh` after `data/download.py`.
