"""Per-bin factorized readout (M1 / M2 / M3 baseline) — fitting stub.

In v4msb_bench v0.1 the per-bin readout fitting pipeline lives at
``legacy/scripts/fit_factorized_model.py``. This module provides only an API
stub so downstream tooling (e.g., a reviewer-facing CLI) can fail fast with
a guiding error rather than silently importing an absent function.
"""

from __future__ import annotations

from typing import Any


def fit_readout_per_bin(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """NOT YET IMPLEMENTED in v4msb_bench v0.1.

    Run ``legacy/scripts/fit_factorized_model.py`` (heavy DL deps + GPU
    required) to retrain this readout. Pre-fit predictions are shipped under
    ``model_predictions/`` and loaded by :func:`v4msb_bench.models.load_predictions`.

    Raises
    ------
    NotImplementedError
    """
    raise NotImplementedError(
        "fit_readout_per_bin is not part of the v4msb_bench v0.1 public API. "
        "v0.1 ships pre-fit predictions for M1/M2/M3 (per_bin readout) and M4 "
        "(raised_cosine readout). To retrain, see legacy/scripts/fit_factorized_model.py "
        "(heavy DL dependencies + GPU required)."
    )
