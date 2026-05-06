"""Trial-level metadata access (Stage 2+ scope).

In Stage 1 this module is a placeholder: trial-level access is required for
re-deriving the noise-ceiling 12-rep subset from raw raster, which is not
exposed in v0.1. The PSTH cache + ``load_test_split`` already provide all the
trial-aggregated information needed for Stage-1 evaluation.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["load_trial_record"]


def load_trial_record(*args, **kwargs) -> pd.DataFrame:
    """NOT YET IMPLEMENTED in v0.1 (Stage 1).

    Will load TrialRecord_<session>.csv as a DataFrame in Stage 2 when raster
    access is added.
    """
    raise NotImplementedError(
        "load_trial_record() is scheduled for Stage 2 of the release refactor."
    )
