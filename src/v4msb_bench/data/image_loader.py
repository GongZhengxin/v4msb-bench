"""NSD image-set + ID-map access (Stage 2+ scope).

This module is a placeholder in Stage 1 — its public API will be filled in
Stage 2 when feature extraction is ported. We expose only the type stubs so
that downstream imports don't break.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["load_image_id_map"]


def load_image_id_map(*args, **kwargs) -> pd.DataFrame:
    """NOT YET IMPLEMENTED in v0.1 (Stage 1).

    Will return the NSD10k stim_index ↔ nsdId mapping as a DataFrame in
    Stage 2 (feature extraction).
    """
    raise NotImplementedError(
        "load_image_id_map() is scheduled for Stage 2 of the release refactor. "
        "For Stage 1 (data layer), only PSTH / reliability / split / noise-ceiling "
        "loaders are public."
    )
