"""Thin h5py wrapper for cached DNN backbone features.

Stage 2 v0.1 does not ship the feature caches in the standard data download —
the canonical reviewer workflow is `download.py` (predictions) → eval. Users
who want to retrain readouts must run the legacy/extraction script first to
materialize ``<cache_root>/backbone_features/<spec.feature_cache_filename>``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from v4msb_bench.data.loader import resolve_cache_path
from v4msb_bench.features.backbone_registry import get_backbone_spec


def load_cached_features(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    backbone: str,
    layer: str,
    image_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Load pre-extracted spatial feature maps from h5 cache.

    Parameters
    ----------
    cache_path : str | PathLike | None
    backbone : str
        Either a model_id (M1/M2/M3/M4) or a feature-cache stem
        (``"resnet50_linf_eps2.0"``, ``"cornet_s"``, ``"dinov3_vitb16"``).
    layer : str
        H5 dataset name within the backbone group.
    image_idx : 1-D np.ndarray of int, optional
        If given, slice along the image axis (axis 0) before returning.

    Returns
    -------
    np.ndarray of shape ``(n_image[_idx], C, H, W)``.

    Raises
    ------
    FileNotFoundError
        If the feature cache file is missing — the reviewer workflow does not
        require these caches; only retraining workflows do.
    """
    if backbone in ("M1", "M2", "M3", "M4"):
        filename = get_backbone_spec(backbone).feature_cache_filename
        backbone_h5_key = {
            "M1": "resnet50_linf_eps2.0",
            "M2": "cornet_s",
            "M3": "dinov3_vitb16",
            "M4": "dinov3_vitb16",
        }[backbone]
    else:
        filename = f"{backbone}.h5"
        backbone_h5_key = backbone

    root = resolve_cache_path(cache_path).root
    p = root / "backbone_features" / filename
    if not p.exists():
        raise FileNotFoundError(
            f"Feature cache not found: {p}\n\n"
            f"Backbone feature caches are not part of the standard `download.py` payload.\n"
            f"They are only required for retraining workflows; the canonical reviewer flow\n"
            f"(`download.py` → eval) does not need them. To extract features run\n"
            f"`legacy/scripts/overnight_extract.py` (heavy DL deps required)."
        )
    with h5py.File(p, "r") as f:
        ds = f[backbone_h5_key][layer]
        if image_idx is None:
            return np.asarray(ds[...])
        return np.asarray(ds[image_idx, ...])
