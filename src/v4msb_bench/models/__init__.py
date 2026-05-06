"""Model layer: predictions cache + readout fitting stubs.

In v0.1 the public API is read-only: load already-fit predictions via
:func:`load_predictions` (a thin xarray-flavored wrapper around
:func:`v4msb_bench.data.load_model_predictions`). The fitting functions
``fit_readout_per_bin`` / ``fit_readout_raised_cosine`` are placeholders that
raise :class:`NotImplementedError` and direct users to the legacy retraining
path.
"""

from v4msb_bench.models.model_predictions import PredictionsCache, load_predictions
from v4msb_bench.models.readout_per_bin import fit_readout_per_bin
from v4msb_bench.models.readout_raised_cosine import fit_readout_raised_cosine

__all__ = [
    "PredictionsCache",
    "load_predictions",
    "fit_readout_per_bin",
    "fit_readout_raised_cosine",
]
