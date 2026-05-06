"""Raised-cosine basis readout (M4 prescription) — fitting stub.

See :mod:`v4msb_bench.models.readout_per_bin` for the same rationale: v0.1
ships pre-fit predictions; retraining lives at ``legacy/scripts/``.
"""

from __future__ import annotations

from typing import Any


def fit_readout_raised_cosine(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """NOT YET IMPLEMENTED in v4msb_bench v0.1.

    Raises
    ------
    NotImplementedError
    """
    raise NotImplementedError(
        "fit_readout_raised_cosine is not part of the v4msb_bench v0.1 public API. "
        "v0.1 ships M4 raised-cosine predictions (K_t=10) under model_predictions/m4_*. "
        "To retrain, see legacy/scripts/fit_factorized_model.py."
    )
