"""Unified PredictionsCache API.

Wraps :func:`v4msb_bench.data.load_model_predictions` in a small dataclass so
downstream code (evaluation modules) can pass a single object instead of
two-array dicts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr

from v4msb_bench.data.loader import (
    Area,
    Model,
    load_model_predictions,
)


@dataclass(frozen=True)
class PredictionsCache:
    """Immutable container of (y_test, yp_test) for one (model, area)."""

    model_id: str
    area: str
    y_test: xr.DataArray  # (image, time_bin, unit)
    yp_test: xr.DataArray  # same shape as y_test
    test_stim: np.ndarray  # (n_test_image,)
    bin_centers_ms: np.ndarray  # (n_bin,)

    @property
    def n_image(self) -> int:
        return int(self.y_test.shape[0])

    @property
    def n_bin(self) -> int:
        return int(self.y_test.shape[1])

    @property
    def n_unit(self) -> int:
        return int(self.y_test.shape[2])

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n_image, self.n_bin, self.n_unit)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict for downstream functions that prefer dicts."""
        return {
            "y_test": self.y_test,
            "yp_test": self.yp_test,
            "test_stim": self.test_stim,
            "bin_centers_ms": self.bin_centers_ms,
            "model_id": self.model_id,
            "area": self.area,
        }


def load_predictions(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    model: Model,
    area: Area,
) -> PredictionsCache:
    """Load a :class:`PredictionsCache` for one (model, area)."""
    raw = load_model_predictions(cache_path, model=model, area=area)
    y_test = raw["y_test"]
    yp_test = raw["yp_test"]
    return PredictionsCache(
        model_id=model,
        area=area,
        y_test=y_test,
        yp_test=yp_test,
        test_stim=np.asarray(y_test["image"].values, dtype=np.int64),
        bin_centers_ms=np.asarray(y_test["time_bin"].values, dtype=np.float64),
    )
