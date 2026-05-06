"""Unit + edge tests for v4msb_bench.data.loader.

23 distinct test cases organized in 5 groups (per Stage 1 plan §C). Each test
guards a different failure mode — none are "走过场" (rubber-stamp) tests:

* Group 1 (load_psth): API contract drift, dtype, value range, NaN, coords
  semantics, determinism. 7 tests.
* Group 2 (load_reliability_mask): selection vs noise_ceiling branch,
  threshold edge, INCONS-6 disambiguation, invalid use. 5 tests.
* Group 3 (load_test_split): keys, disjoint sets, count, sentinel filtering.
  4 tests.
* Group 4 (load_noise_ceiling): split-A/B shapes, NaN-after-clip, determinism.
  4 tests.
* Group 5 (cache path resolution): explicit override, helpful error, env var.
  3 tests.

All tests use the small_subset_cache fixture (real-data slice, NOT synthetic
mock; per spec §0.7).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import v4msb_bench
from v4msb_bench.data import loader as loader_mod


# =============================================================================
# Group 1: load_psth
# =============================================================================


def test_load_psth_v4_subset_shape(small_subset_cache, monkeypatch_unit_count):
    """Returns xr.DataArray with correct dims; subset shape (50, 100, 60)."""
    da = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    assert isinstance(da, xr.DataArray)
    assert da.dims == ("unit", "image", "time_bin")
    assert da.shape == (50, 100, 60)


def test_load_psth_msb_subset_shape(small_subset_cache, monkeypatch_unit_count):
    """MSB subset shape (50, 100, 60); dtype float32."""
    da = v4msb_bench.load_psth(cache_path=small_subset_cache, area="msb")
    assert da.shape == (50, 100, 60)
    assert da.dtype == np.float32


def test_load_psth_value_range_sane(small_subset_cache, monkeypatch_unit_count):
    """Firing-rate-like values: ≥ 0, finite (no NaN/Inf), upper bound < 1000 Hz."""
    da = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    arr = da.values
    assert np.isfinite(arr).all(), "PSTH contains NaN or Inf"
    assert (arr >= 0).all(), f"PSTH contains negative values; min = {arr.min()}"
    assert arr.max() < 1000.0, f"PSTH max {arr.max()} exceeds 1000 Hz sanity bound"


def test_load_psth_coords_unit_int(small_subset_cache, monkeypatch_unit_count):
    """`unit` coord is integer dtype with unique values."""
    da = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    units = da["unit"].values
    assert np.issubdtype(units.dtype, np.integer), f"unit dtype = {units.dtype}"
    assert len(np.unique(units)) == len(units), "unit IDs must be unique"


def test_load_psth_coords_image_nsd_indexed(small_subset_cache, monkeypatch_unit_count):
    """`image` coord values are valid NSD stim_index (1-indexed); no 0 sentinel."""
    da = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    images = da["image"].values
    assert (images >= 1).all(), f"image coord min {images.min()} < 1 — sentinel leak"
    assert images.max() <= 10072, f"image coord max {images.max()} exceeds NSD axis"


def test_load_psth_coords_time_bin_centers(small_subset_cache, monkeypatch_unit_count):
    """`time_bin` coord is 60 bin centers, equispaced 5 ms, starting near 2.5 ms."""
    da = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    bins = da["time_bin"].values
    assert bins.shape == (60,)
    diffs = np.diff(bins)
    assert np.allclose(diffs, 5.0), f"bin spacing not 5 ms: {diffs[:5]}"
    # Bin centers convention: 0..295 ms with 5 ms width, so first center is 2.5
    # OR cache may use 0-indexed centers (0, 5, ...); accept either.
    assert bins[0] in (2.5, 0.0), f"first bin center {bins[0]} unexpected"


def test_load_psth_call_determinism(small_subset_cache, monkeypatch_unit_count):
    """Two consecutive load calls return bit-identical arrays."""
    da1 = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    da2 = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    assert np.array_equal(da1.values, da2.values), "load_psth not deterministic across calls"


# =============================================================================
# Group 2: load_reliability_mask
# =============================================================================


def test_reliability_mask_selection_v4(small_subset_cache, monkeypatch_unit_count):
    """`use='selection'` returns 1-D xr.DataArray of unit IDs."""
    sel = v4msb_bench.load_reliability_mask(cache_path=small_subset_cache, area="v4")
    assert isinstance(sel, xr.DataArray)
    assert sel.ndim == 1
    assert sel.dims == ("unit",)
    assert sel.attrs["use"] == "selection"
    # subset has 50 units; all pass at threshold 0.16 since they're top-50.
    assert sel.size == 50


def test_reliability_mask_selection_msb(small_subset_cache, monkeypatch_unit_count):
    """MSB subset: 50 units, all pass."""
    sel = v4msb_bench.load_reliability_mask(cache_path=small_subset_cache, area="msb")
    assert sel.size == 50
    assert sel.attrs["area"] == "msb"


def test_reliability_mask_threshold_high_empty(small_subset_cache, monkeypatch_unit_count):
    """threshold=2.0 (impossible) raises ValueError, not silent empty array."""
    with pytest.raises(ValueError, match="No units pass threshold"):
        v4msb_bench.load_reliability_mask(
            cache_path=small_subset_cache, area="v4", threshold=2.0
        )


def test_reliability_mask_noise_ceiling_v4(small_subset_cache, monkeypatch_unit_count):
    """`use='noise_ceiling'` returns reliability values, not unit IDs (INCONS-6)."""
    nc = v4msb_bench.load_reliability_mask(
        cache_path=small_subset_cache, area="v4", use="noise_ceiling"
    )
    assert nc.attrs["use"] == "noise_ceiling"
    assert nc.size == 50
    # Reliability values bounded in [0, 1] (Spearman-Brown clipped).
    arr = nc.values
    assert (arr >= 0).all() and (arr <= 1).all(), \
        f"noise_ceiling values out of [0,1]: min {arr.min()} max {arr.max()}"


def test_reliability_mask_use_invalid(small_subset_cache, monkeypatch_unit_count):
    """`use='whatever'` raises ValueError listing legal options."""
    with pytest.raises(ValueError, match="Unknown use"):
        v4msb_bench.load_reliability_mask(
            cache_path=small_subset_cache, area="v4", use="whatever"  # type: ignore[arg-type]
        )


# =============================================================================
# Group 3: load_test_split
# =============================================================================


def test_test_split_keys_complete(small_subset_cache, monkeypatch_unit_count):
    """Returned dict has all 4 spec keys."""
    split = v4msb_bench.load_test_split(cache_path=small_subset_cache)
    for key in ("train_image_ids", "test_image_ids", "test_subset_12rep_ids", "fob_stim_index"):
        assert key in split, f"missing key: {key}"


def test_test_split_train_test_disjoint(small_subset_cache, monkeypatch_unit_count):
    """train ∩ test = ∅."""
    split = v4msb_bench.load_test_split(cache_path=small_subset_cache)
    overlap = np.intersect1d(split["train_image_ids"], split["test_image_ids"])
    assert overlap.size == 0, f"train/test overlap by {overlap.size} elements"


def test_test_split_subset_12rep_subset_of_test(small_subset_cache, monkeypatch_unit_count):
    """12-rep subset ⊆ test set (derived from noise-ceiling cache)."""
    split = v4msb_bench.load_test_split(cache_path=small_subset_cache)
    test_set = set(split["test_image_ids"].tolist())
    twelve_set = set(split["test_subset_12rep_ids"].tolist())
    assert twelve_set.issubset(test_set) or len(test_set) == 0, (
        f"12-rep subset has {len(twelve_set - test_set)} IDs not in test set"
    )


def test_test_split_one_indexed_no_sentinel(small_subset_cache, monkeypatch_unit_count):
    """No 0 sentinel in any of the ID arrays."""
    split = v4msb_bench.load_test_split(cache_path=small_subset_cache)
    for k in ("train_image_ids", "test_image_ids", "test_subset_12rep_ids"):
        arr = split[k]
        if arr.size > 0:
            assert int(arr.min()) >= 1, f"{k} contains 0 sentinel: min={arr.min()}"


# =============================================================================
# Group 4: load_noise_ceiling
# =============================================================================


def test_noise_ceiling_split_a_v4_shape(small_subset_cache, monkeypatch_unit_count):
    """Split A returns (image, unit) shape (100, 50)."""
    nc = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="A")
    assert nc.dims == ("image", "unit")
    assert nc.shape == (100, 50)


def test_noise_ceiling_split_b_msb_shape(small_subset_cache, monkeypatch_unit_count):
    """Split B returns (time_bin, unit) shape (60, 50)."""
    nc = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="msb", split="B")
    assert nc.dims == ("time_bin", "unit")
    assert nc.shape == (60, 50)


def test_noise_ceiling_no_nan_clipped(small_subset_cache, monkeypatch_unit_count):
    """Reliability values are finite and clipped to [0, 1]."""
    nc = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="A")
    arr = nc.values
    assert np.isfinite(arr).all(), "noise_ceiling contains NaN/Inf"
    assert (arr >= 0).all() and (arr <= 1).all(), \
        f"noise_ceiling out of [0,1]: min={arr.min()} max={arr.max()}"


def test_noise_ceiling_call_determinism(small_subset_cache, monkeypatch_unit_count):
    """Two calls return bit-identical arrays."""
    nc1 = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="A")
    nc2 = v4msb_bench.load_noise_ceiling(cache_path=small_subset_cache, area="v4", split="A")
    assert np.array_equal(nc1.values, nc2.values), "noise_ceiling not deterministic"


# =============================================================================
# Group 5: cache path resolution + error paths
# =============================================================================


def test_cache_path_explicit(small_subset_cache, monkeypatch_unit_count):
    """Explicit cache_path arg overrides everything else."""
    resolved = loader_mod.resolve_cache_path(cache_path=small_subset_cache)
    assert resolved.root == small_subset_cache
    assert resolved.source == "explicit_arg"


def test_cache_path_missing_helpful_error(tmp_path, monkeypatch):
    """Missing cache + no env + no default => FileNotFoundError with guidance."""
    nonexistent = tmp_path / "does_not_exist"
    # Clear env var and pretend default home cache doesn't exist by pointing
    # HOME to a tmp dir so ~/.v4msb_bench/cache/ resolves to a fresh empty path.
    monkeypatch.delenv(loader_mod.CACHE_ENV_VAR, raising=False)
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setattr(loader_mod, "DEFAULT_USER_CACHE", fake_home / ".v4msb_bench" / "cache")

    with pytest.raises(FileNotFoundError) as exc_info:
        loader_mod.resolve_cache_path(cache_path=nonexistent)
    msg = str(exc_info.value)
    # Must mention the env var name and download.py for a useful error.
    assert loader_mod.CACHE_ENV_VAR in msg
    assert "download.py" in msg


def test_cache_path_env_var_override(small_subset_cache, monkeypatch, monkeypatch_unit_count):
    """V4MSB_BENCH_CACHE env var resolves when no explicit arg given."""
    monkeypatch.setenv(loader_mod.CACHE_ENV_VAR, str(small_subset_cache))
    resolved = loader_mod.resolve_cache_path(cache_path=None)
    assert resolved.root == small_subset_cache
    assert resolved.source == "env_var"
