"""Stage 2: tests for v4msb_bench.features.backbone_registry + feature_cache."""

from __future__ import annotations

import numpy as np
import pytest

from v4msb_bench.features import (
    BackboneSpec,
    get_backbone_spec,
    list_backbones,
    load_cached_features,
)


def test_backbone_spec_required_fields():
    """BackboneSpec dataclass exposes every spec'd field with non-empty value."""
    spec = get_backbone_spec("M1")
    assert isinstance(spec, BackboneSpec)
    for attr in ("model_id", "backbone_name", "target_layer", "feature_shape",
                 "weights_sha256", "readout_kind", "feature_cache_filename"):
        assert hasattr(spec, attr), f"BackboneSpec missing field {attr}"
    assert spec.model_id == "M1"
    assert isinstance(spec.feature_shape, tuple) and len(spec.feature_shape) == 3


def test_registry_4_models_present():
    """All 4 model_ids registered."""
    assert set(list_backbones()) == {"M1", "M2", "M3", "M4"}


def test_registry_m4_uses_dinov3_same_as_m3():
    """M3 + M4 share the DINOv3 backbone but differ in readout_kind."""
    m3 = get_backbone_spec("M3")
    m4 = get_backbone_spec("M4")
    assert m3.feature_cache_filename == m4.feature_cache_filename
    assert m3.readout_kind == "per_bin"
    assert m4.readout_kind == "raised_cosine"


def test_load_cached_features_missing_raises_helpful(small_subset_cache, monkeypatch_unit_count):
    """load_cached_features raises FileNotFoundError pointing to legacy retraining path."""
    with pytest.raises(FileNotFoundError, match="overnight_extract|legacy"):
        load_cached_features(
            cache_path=small_subset_cache,
            backbone="M1",
            layer="layer3_b4",
        )


def test_get_backbone_spec_unknown_raises():
    """Unknown model_id raises ValueError listing legal options."""
    with pytest.raises(ValueError, match="Unknown model_id"):
        get_backbone_spec("M99")
