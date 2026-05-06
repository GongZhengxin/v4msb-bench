"""V4+MSB Neuropixels benchmark — top-level public API.

This package exposes the canonical loaders + (in later stages) the per-axis
evaluation functions. Stage 1 publishes only the data layer.
"""

from v4msb_bench._version import __version__
from v4msb_bench.data import (
    load_noise_ceiling,
    load_psth,
    load_reliability_mask,
    load_test_split,
)

__all__ = [
    "__version__",
    "load_psth",
    "load_reliability_mask",
    "load_test_split",
    "load_noise_ceiling",
]
