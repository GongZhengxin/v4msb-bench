"""Stage 1 smoke harness: data substrate on real PSTH cache.

Per spec §4.5. Hits the real cache (resolved via V4MSB_BENCH_CACHE env var or
~/.v4msb_bench/cache/) to expose integration failures (shape, dtype, NaN
propagation, scale) that the small-subset unit tests cannot.

Run via::

    bash scripts/smoke_harness.sh stage-1

Any assertion failure raises and triggers the smoke-harness `set -e` to halt
with a non-zero exit. The escalation log path (``legacy/refactor_escalation.log``)
is written by the caller wrapper if integration into a larger session demands it;
this script keeps the assertion text self-explanatory so the immediate stderr
output is the diagnostic.
"""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import xarray as xr

import v4msb_bench
from v4msb_bench.data import N_BIN, N_IMAGE, UNIT_COUNT, loader as loader_mod


def _banner(title: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}", flush=True)


def step_1_load_v4_psth() -> xr.DataArray:
    _banner("Step 1 / 7 — load_psth(area='v4') on real cache")
    da = v4msb_bench.load_psth(area="v4")
    expected_shape = (UNIT_COUNT["v4"], N_IMAGE, N_BIN)
    assert da.shape == expected_shape, f"V4 PSTH shape {da.shape} != {expected_shape}"
    assert da.dtype == np.float32, f"V4 PSTH dtype {da.dtype} != float32"
    arr = da.values
    assert np.isfinite(arr).all(), "V4 PSTH contains NaN/Inf"
    assert (arr >= 0).all(), f"V4 PSTH negative values: min = {arr.min()}"
    assert arr.max() < 1000.0, f"V4 PSTH max {arr.max()} > 1000 Hz sanity bound"
    assert da.dims == ("unit", "image", "time_bin"), f"V4 dims {da.dims}"
    assert da["time_bin"].size == N_BIN
    print(f"  V4 PSTH OK · shape={da.shape} · dtype={da.dtype} · "
          f"value range [{arr.min():.3f}, {arr.max():.3f}] Hz")
    return da


def step_2_load_msb_psth() -> xr.DataArray:
    _banner("Step 2 / 7 — load_psth(area='msb') on real cache")
    da = v4msb_bench.load_psth(area="msb")
    expected_shape = (UNIT_COUNT["msb"], N_IMAGE, N_BIN)
    assert da.shape == expected_shape, f"MSB PSTH shape {da.shape} != {expected_shape}"
    assert da.dtype == np.float32, f"MSB PSTH dtype {da.dtype} != float32"
    arr = da.values
    assert np.isfinite(arr).all(), "MSB PSTH contains NaN/Inf"
    assert (arr >= 0).all(), f"MSB PSTH negative values: min = {arr.min()}"
    assert arr.max() < 1000.0, f"MSB PSTH max {arr.max()} > 1000 Hz sanity bound"
    print(f"  MSB PSTH OK · shape={da.shape} · dtype={da.dtype} · "
          f"value range [{arr.min():.3f}, {arr.max():.3f}] Hz")
    return da


def step_3_reliability_mask_consistency() -> None:
    _banner("Step 3 / 7 — reliability_mask post-filter unit count")
    sel_v4 = v4msb_bench.load_reliability_mask(area="v4", threshold=0.16)
    sel_msb = v4msb_bench.load_reliability_mask(area="msb", threshold=0.16)
    assert sel_v4.size == UNIT_COUNT["v4"], (
        f"V4 selection size {sel_v4.size} != {UNIT_COUNT['v4']} (post-filter expectation)"
    )
    assert sel_msb.size == UNIT_COUNT["msb"], (
        f"MSB selection size {sel_msb.size} != {UNIT_COUNT['msb']}"
    )
    nc_v4 = v4msb_bench.load_reliability_mask(area="v4", threshold=0.16, use="noise_ceiling")
    assert nc_v4.size == UNIT_COUNT["v4"]
    nc_arr = nc_v4.values
    assert (nc_arr >= 0).all() and (nc_arr <= 1).all(), \
        f"V4 noise_ceiling out of [0,1]: min={nc_arr.min()} max={nc_arr.max()}"
    print(f"  V4 selection={sel_v4.size}, MSB selection={sel_msb.size}, "
          f"V4 noise_ceiling vals in [{nc_arr.min():.3f}, {nc_arr.max():.3f}]")


def step_4_test_split_disjoint() -> dict:
    _banner("Step 4 / 7 — test_split disjoint + sentinel-free")
    split = v4msb_bench.load_test_split()
    for key in ("train_image_ids", "test_image_ids", "test_subset_12rep_ids", "fob_stim_index"):
        assert key in split, f"missing key {key}"
    train, test = split["train_image_ids"], split["test_image_ids"]
    assert train.size == 9007, f"train size {train.size} != 9007"
    assert test.size == 993, f"test size {test.size} != 993"
    overlap = np.intersect1d(train, test)
    assert overlap.size == 0, f"train/test overlap: {overlap.size}"
    assert int(train.min()) >= 1, f"train sentinel: min={train.min()}"
    assert int(test.min()) >= 1, f"test sentinel: min={test.min()}"
    twelve_rep = split["test_subset_12rep_ids"]
    assert set(twelve_rep.tolist()).issubset(set(test.tolist())), "12-rep ⊄ test"
    print(f"  train={train.size}, test={test.size}, 12-rep={twelve_rep.size}, no sentinel")
    return split


def step_5_noise_ceiling_matrix() -> None:
    _banner("Step 5 / 7 — noise_ceiling shape + value range")
    for area in ("v4", "msb"):
        nc_a = v4msb_bench.load_noise_ceiling(area=area, split="A")
        nc_b = v4msb_bench.load_noise_ceiling(area=area, split="B")
        assert nc_a.shape == (993, UNIT_COUNT[area]), \
            f"{area} split-A shape {nc_a.shape} != (993, {UNIT_COUNT[area]})"
        assert nc_b.shape == (N_BIN, UNIT_COUNT[area]), \
            f"{area} split-B shape {nc_b.shape} != ({N_BIN}, {UNIT_COUNT[area]})"
        for nc, label in [(nc_a, "A"), (nc_b, "B")]:
            arr = nc.values
            assert np.isfinite(arr).all(), f"{area} split-{label} NaN/Inf"
            assert (arr >= 0).all() and (arr <= 1).all(), \
                f"{area} split-{label} out of [0,1]: min={arr.min()} max={arr.max()}"
        print(f"  {area.upper()}: split-A {nc_a.shape}, split-B {nc_b.shape}, all in [0,1]")


def step_6_call_determinism() -> None:
    _banner("Step 6 / 7 — bit-identical determinism on repeat call")
    a = v4msb_bench.load_psth(area="v4")
    b = v4msb_bench.load_psth(area="v4")
    assert np.array_equal(a.values, b.values), "load_psth not bit-identical across calls"
    print("  load_psth bit-identical across two calls [OK]")


def step_7_schema_repr_inspection(da_v4: xr.DataArray, da_msb: xr.DataArray) -> None:
    _banner("Step 7 / 7 — schema / coords / attrs reviewer-inspection")
    for name, da in (("V4", da_v4), ("MSB", da_msb)):
        # Must have all expected coords + attrs.
        for coord in ("unit", "image", "time_bin"):
            assert coord in da.coords, f"{name} missing coord {coord}"
        for attr in ("area", "bin_width_ms", "smoothing_method", "reliability_threshold", "unit_count"):
            assert attr in da.attrs, f"{name} missing attr {attr}"
        # repr printable (exercises xarray's pretty-printer)
        text = repr(da)
        assert len(text) > 0
        print(f"\n  {name} DataArray repr:\n" + textwrap.indent(text, "    "))


def main() -> int:
    print(f"V4MSB Stage 1 smoke harness · v4msb_bench {v4msb_bench.__version__}")
    resolved = loader_mod.resolve_cache_path(None)
    print(f"Resolved cache: {resolved.root}  (source: {resolved.source})")

    da_v4 = step_1_load_v4_psth()
    da_msb = step_2_load_msb_psth()
    step_3_reliability_mask_consistency()
    step_4_test_split_disjoint()
    step_5_noise_ceiling_matrix()
    step_6_call_determinism()
    step_7_schema_repr_inspection(da_v4, da_msb)
    print("\n=== Stage 1 smoke harness PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
