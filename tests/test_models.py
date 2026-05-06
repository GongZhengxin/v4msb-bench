"""Stage 2: tests for v4msb_bench.models.{model_predictions, readout_*}.

Includes case 6 (cross-file consistency) per Stage 2 §F fix.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import v4msb_bench
from v4msb_bench.models import (
    PredictionsCache,
    fit_readout_per_bin,
    fit_readout_raised_cosine,
    load_predictions,
)


def test_predictions_cache_dataclass_fields(small_subset_cache, monkeypatch_unit_count,
                                             small_subset_predictions_present):
    """PredictionsCache exposes spec'd fields."""
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    pc = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    assert isinstance(pc, PredictionsCache)
    assert pc.model_id == "M4"
    assert pc.area == "v4"
    for attr in ("y_test", "yp_test", "test_stim", "bin_centers_ms"):
        assert hasattr(pc, attr)
    assert isinstance(pc.y_test, xr.DataArray)
    assert isinstance(pc.yp_test, xr.DataArray)


def test_load_predictions_m4_v4_shape(small_subset_cache, monkeypatch_unit_count,
                                       small_subset_predictions_present):
    """y_test shape on subset (100, 60, 50), float32."""
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    pc = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    assert pc.shape == (100, 60, 50)
    assert pc.y_test.dtype == np.float32
    assert pc.yp_test.dtype == np.float32


def test_load_predictions_y_test_matches_psth_slice(small_subset_cache, monkeypatch_unit_count,
                                                     small_subset_predictions_present):
    """Phase 0 audit: y_test is bitwise = neural PSTH slice on test images."""
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    pc = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    psth = v4msb_bench.load_psth(cache_path=small_subset_cache, area="v4")
    # Slice psth to test_stim, transpose to (image, bin, unit) layout.
    test_imgs = pc.test_stim
    psth_imgs = psth["image"].values
    img_keep = np.isin(psth_imgs, test_imgs)
    psth_test = psth.values[:, img_keep, :].transpose(1, 2, 0)
    assert np.array_equal(pc.y_test.values, psth_test), \
        "y_test does NOT match neural PSTH test slice (Phase 0 audit broken)"


def test_load_predictions_unknown_model(small_subset_cache, monkeypatch_unit_count):
    """Unknown model id raises ValueError."""
    with pytest.raises(ValueError, match="Unknown model"):
        load_predictions(cache_path=small_subset_cache, model="M99", area="v4")  # type: ignore[arg-type]


def test_predictions_cache_call_determinism(small_subset_cache, monkeypatch_unit_count,
                                             small_subset_predictions_present):
    """Two consecutive load_predictions calls yield identical y_test/yp_test."""
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")
    a = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    b = load_predictions(cache_path=small_subset_cache, model="M4", area="v4")
    assert np.array_equal(a.y_test.values, b.y_test.values)
    assert np.array_equal(a.yp_test.values, b.yp_test.values)


def test_predictions_cross_file_consistency(small_subset_cache, monkeypatch_unit_count,
                                              small_subset_predictions_present):
    """Case 6 (Stage 2 §F.4): all 8 predictions npz schema-consistent per area.

    - per area: y_test / yp_test shape match
    - test_stim bitwise identical across all 8 files
    - bin_centers_ms bitwise identical across all 8 files
    - per area: y_test bitwise identical across the 4 models (Phase 0 audit:
      y_test is the PSTH slice; same neural data regardless of model)
    """
    if not small_subset_predictions_present:
        pytest.skip("predictions subset not generated yet")

    caches = {(m, a): load_predictions(cache_path=small_subset_cache, model=m, area=a)
              for m in ("M1", "M2", "M3", "M4") for a in ("v4", "msb")}
    # 1. per-area shape consistency
    for area in ("v4", "msb"):
        shapes = {pc.shape for (m, a), pc in caches.items() if a == area}
        assert len(shapes) == 1, f"{area} shapes vary across models: {shapes}"

    # 2. test_stim bitwise identical (8 files share same NSD test set)
    refs = list(caches.values())
    base_stim = refs[0].test_stim
    for pc in refs[1:]:
        assert np.array_equal(pc.test_stim, base_stim), "test_stim differs across predictions"

    # 3. bin_centers_ms bitwise identical
    base_bc = refs[0].bin_centers_ms
    for pc in refs[1:]:
        assert np.array_equal(pc.bin_centers_ms, base_bc), "bin_centers_ms differs across predictions"

    # 4. per-area y_test bitwise identical across models (Phase 0 invariant)
    for area in ("v4", "msb"):
        ys = [caches[(m, area)].y_test.values for m in ("M1", "M2", "M3", "M4")]
        for y in ys[1:]:
            assert np.array_equal(ys[0], y), \
                f"y_test differs across models in {area} — Phase 0 invariant broken"

    # 5. dtype consistency
    for pc in refs:
        assert pc.y_test.dtype == np.float32
        assert pc.yp_test.dtype == np.float32


def test_fit_readout_per_bin_stub_raises():
    """fit_readout_per_bin raises NotImplementedError pointing at legacy retraining."""
    with pytest.raises(NotImplementedError, match="legacy"):
        fit_readout_per_bin()


def test_fit_readout_raised_cosine_stub_raises():
    """fit_readout_raised_cosine raises NotImplementedError."""
    with pytest.raises(NotImplementedError, match="legacy"):
        fit_readout_raised_cosine()
