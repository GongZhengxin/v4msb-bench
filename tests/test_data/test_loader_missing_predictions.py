"""Verify load_model_predictions raises an informative FileNotFoundError when
a requested prediction file is missing from the cache, and that the message
points the user at v4msb-bench-download.

Stage 6 follow-up (release prep): the lite OpenReview tarball ships only
M1 + M4 predictions; M2/M3 land via v4msb-bench-download. This contract
must be visible to reviewers as a clean error message, not a Python
traceback.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from v4msb_bench.data.loader import load_model_predictions


def _build_minimal_cache(tmp: Path) -> Path:
    """Create a cache dir with the structure load_model_predictions expects
    minus the actual model_predictions/ files."""
    cache = tmp / "cache"
    (cache / "model_predictions").mkdir(parents=True)
    return cache


def test_load_model_predictions_missing_file_raises_with_download_hint(tmp_path):
    cache = _build_minimal_cache(tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        load_model_predictions(cache, model="M2", area="v4")
    msg = str(excinfo.value)
    assert "v4msb-bench-download" in msg
    assert "m2_v4.npz" in msg.lower() or "m2_v4" in msg
    assert "lite release tarball" in msg or "FULL data bundle" in msg


def test_load_model_predictions_missing_msb_file_raises_with_download_hint(tmp_path):
    cache = _build_minimal_cache(tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        load_model_predictions(cache, model="M3", area="msb")
    msg = str(excinfo.value)
    assert "v4msb-bench-download" in msg
    assert "m3_msb.npz" in msg.lower() or "m3_msb" in msg


def test_load_model_predictions_unknown_model_raises_value_error(tmp_path):
    cache = _build_minimal_cache(tmp_path)
    with pytest.raises(ValueError, match="Unknown model"):
        load_model_predictions(cache, model="M99", area="v4")  # type: ignore[arg-type]


def test_load_model_predictions_unknown_area_raises_value_error(tmp_path):
    cache = _build_minimal_cache(tmp_path)
    with pytest.raises(ValueError, match="Unknown area"):
        load_model_predictions(cache, model="M1", area="frontal")  # type: ignore[arg-type]
