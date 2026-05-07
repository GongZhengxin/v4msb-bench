"""Canonical data loaders for the V4+MSB benchmark.

Cache root resolution order (no fallback to any project-internal path):

1. Explicit ``cache_path=`` keyword argument (highest priority).
2. ``V4MSB_BENCH_CACHE`` environment variable.
3. ``~/.v4msb_bench/cache/``.
4. Otherwise: :class:`FileNotFoundError` with guidance.

Cache contents (canonical filenames, populated by ``data/download.py`` from
HuggingFace or by ``scripts/setup_dev_cache.py`` from a developer source):

* ``psth_5ms.npz`` — keys ``v4_psth`` (447, 10072, 60), ``msb_psth``
  (428, 10072, 60), ``unique_stim`` (10072,), ``trial_count_v4`` (10072,),
  ``trial_count_msb`` (10072,), ``bin_centers_ms`` (60,),
  ``bin_width_ms`` (), ``smoothing_method`` ().
* ``reliability_v4.npz`` / ``reliability_msb.npz`` — keys ``unit_id``,
  ``r_full``, ``pass_mask``, ``mean_fr``, ``test_reliab`` (each one entry per
  channel in raw UnitProp ordering: 481 V4 / 470 MSB; ``pass_mask`` filters
  to the canonical 447 / 428 reliability-passing subset).
* ``noise_ceiling_5ms.npz`` — keys ``reliability_A_v4`` (993, 447),
  ``reliability_A_msb`` (993, 428), ``reliability_B_v4`` (60, 447),
  ``reliability_B_msb`` (60, 428), ``test_stim`` (993,),
  ``bin_centers_ms`` (60,), ``n_split`` ().
* ``test_split.json`` — JSON with ``train_stim_index`` (9007),
  ``test_stim_index`` (993), ``fob_stim_index`` (72), each 1-indexed.

All loaders return :class:`xarray.DataArray` for array-shaped data so that
``unit`` / ``image`` / ``time_bin`` axes are self-documenting.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

AREAS: tuple[str, ...] = ("v4", "msb")

#: Canonical reliability-passing unit count per area (Phase 0 substrate audit).
UNIT_COUNT: dict[str, int] = {"v4": 447, "msb": 428}

#: Total NSD natural-image cache axis. The 0 sentinel is filtered upstream.
N_IMAGE: int = 10072

#: Test-set image count (993 images with 12 reps each on the canonical session).
N_TEST_IMAGE: int = 993

#: Canonical bin grid: 60 bins of 5 ms (post-stimulus-onset).
N_BIN: int = 60

#: Default 5 ms bin centers (post-onset, in ms): 2.5, 7.5, ..., 297.5.
DEFAULT_BIN_CENTERS_MS: np.ndarray = np.arange(N_BIN, dtype=np.float64) * 5.0 + 2.5

Area = Literal["v4", "msb"]

# ---------------------------------------------------------------------------
# Cache-path resolution
# ---------------------------------------------------------------------------

CACHE_ENV_VAR = "V4MSB_BENCH_CACHE"
DEFAULT_USER_CACHE = Path("~/.v4msb_bench/cache").expanduser()

_CACHE_NOT_FOUND_MSG = (
    "V4MSB benchmark cache not found.\n"
    "Reviewer / end user: run `python data/download.py --target ~/.v4msb_bench/cache/` "
    "to fetch from HuggingFace.\n"
    "Developer / contributor: `export {env}=<your-cache-dir>` to point at an existing cache.\n"
    "Resolution order tried: explicit cache_path arg, ${env} env var, {default_user}.\n"
).format(env=CACHE_ENV_VAR, default_user=DEFAULT_USER_CACHE)


@dataclass(frozen=True)
class _ResolvedCache:
    """A resolved cache root + the source that produced it (for debugging)."""

    root: Path
    source: Literal["explicit_arg", "env_var", "default_user_cache"]


def resolve_cache_path(cache_path: str | os.PathLike[str] | None = None) -> _ResolvedCache:
    """Resolve cache root per the documented precedence.

    Parameters
    ----------
    cache_path : str | PathLike | None, optional
        If given and the path exists as a directory, return it.

    Returns
    -------
    _ResolvedCache
        The resolved root and the source that won.

    Raises
    ------
    FileNotFoundError
        If none of the resolution sources point to an existing directory.
    """
    if cache_path is not None:
        p = Path(cache_path)
        if p.is_dir():
            return _ResolvedCache(p, "explicit_arg")
        raise FileNotFoundError(
            f"Explicit cache_path does not exist as a directory: {p}\n\n" + _CACHE_NOT_FOUND_MSG
        )

    env_val = os.environ.get(CACHE_ENV_VAR)
    if env_val:
        p = Path(env_val).expanduser()
        if p.is_dir():
            return _ResolvedCache(p, "env_var")
        raise FileNotFoundError(
            f"{CACHE_ENV_VAR}={env_val!r} does not point to an existing directory.\n\n"
            + _CACHE_NOT_FOUND_MSG
        )

    if DEFAULT_USER_CACHE.is_dir():
        return _ResolvedCache(DEFAULT_USER_CACHE, "default_user_cache")

    raise FileNotFoundError(_CACHE_NOT_FOUND_MSG)


def _resolve_file(filename: str, cache_path: str | os.PathLike[str] | None = None) -> Path:
    """Return ``<cache_root>/<filename>`` if it exists, else raise.

    ``cache_path`` follows :func:`resolve_cache_path` semantics.
    """
    root = resolve_cache_path(cache_path).root
    p = root / filename
    if not p.exists():
        raise FileNotFoundError(
            f"Required cache file missing: {filename} (looked in {root}).\n"
            f"This file should be present in the cache directory. "
            f"Re-run download.py or check setup_dev_cache.py output.\n"
        )
    return p


# ---------------------------------------------------------------------------
# load_psth
# ---------------------------------------------------------------------------


def load_psth(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area,
    bin_size_ms: float = 5.0,
    n_bin: int = N_BIN,
    apply_reliability_mask: bool = True,
    reliability_threshold: float = 0.16,
) -> xr.DataArray:
    """Load trial-averaged PSTH for a single cortical area.

    The shipped PSTH cache stores values **already filtered** to the canonical
    reliability-passing units (447 V4 / 428 MSB) at the project default
    threshold ``test_reliab >= 0.16``. Therefore:

    * ``apply_reliability_mask=True`` (default) and
      ``reliability_threshold=0.16`` returns the cached array as-is.
    * ``apply_reliability_mask=False`` raises :class:`ValueError`: the unfiltered
      raster is not part of the released cache. To inspect raw raster contents
      the user must work directly with the raster cache (not exposed in v0.1).
    * Any other ``reliability_threshold`` value raises :class:`ValueError`
      pointing the user to ``load_reliability_mask`` to obtain a custom unit
      subset.

    Parameters
    ----------
    cache_path : str | PathLike | None, optional
        Cache root override. See module docstring for resolution order.
    area : {"v4", "msb"}
        Cortical area.
    bin_size_ms : float, optional
        Currently must be ``5.0`` (only 5 ms PSTH is shipped). Forward-compat
        knob — values other than 5.0 raise :class:`ValueError`.
    n_bin : int, optional
        Currently must be ``60``. Forward-compat knob.
    apply_reliability_mask : bool, optional
        Must be ``True`` in v0.1. See note above.
    reliability_threshold : float, optional
        Must be ``0.16`` in v0.1. See note above.

    Returns
    -------
    xarray.DataArray
        Dimensions ``("unit", "image", "time_bin")``. Coordinates:

        * ``unit`` (int) — UnitProp 1-indexed unit IDs.
        * ``image`` (int) — NSD ``stim_index`` values (1-indexed; 1..10072).
        * ``time_bin`` (float) — bin center, ms post-onset.

        Attributes:

        * ``area`` : str
        * ``bin_width_ms`` : int
        * ``smoothing_method`` : str
        * ``reliability_threshold`` : float
        * ``unit_count`` : int

    Raises
    ------
    FileNotFoundError
        If the cache or required file is missing.
    ValueError
        If ``area`` is unknown or any forward-compat knob is non-default.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")
    if bin_size_ms != 5.0:
        raise ValueError(
            f"bin_size_ms={bin_size_ms} not supported; only 5.0 ms PSTH is shipped in v0.1."
        )
    if n_bin != N_BIN:
        raise ValueError(f"n_bin={n_bin} not supported; only n_bin={N_BIN} is shipped in v0.1.")
    if not apply_reliability_mask:
        raise ValueError(
            "apply_reliability_mask=False is not supported in v0.1. "
            "The shipped PSTH cache is already filtered to the canonical "
            "447 V4 / 428 MSB reliability-passing units."
        )
    if reliability_threshold != 0.16:
        raise ValueError(
            f"reliability_threshold={reliability_threshold} not supported in v0.1. "
            "The shipped PSTH cache is filtered at the canonical 0.16 threshold. "
            "Use load_reliability_mask() to obtain a custom unit subset."
        )

    p = _resolve_file("psth_5ms.npz", cache_path=cache_path)
    with np.load(p, allow_pickle=True) as d:
        psth = d[f"{area}_psth"]
        unique_stim = d["unique_stim"]
        trial_count = d[f"trial_count_{area}"]
        bin_centers_ms = d["bin_centers_ms"]
        bin_width_ms = int(d["bin_width_ms"])
        smoothing_method = str(d["smoothing_method"])

    expected_n = UNIT_COUNT[area]
    if psth.shape != (expected_n, N_IMAGE, N_BIN):
        raise ValueError(
            f"PSTH cache shape mismatch for area={area}: "
            f"expected ({expected_n}, {N_IMAGE}, {N_BIN}), got {psth.shape}. "
            "Cache may be stale or corrupt."
        )
    if psth.dtype != np.float32:
        # Coerce to float32 to match the documented contract; keep the value.
        psth = psth.astype(np.float32, copy=False)

    # Synthesize unit coords (1-indexed positional labels). The cache does not
    # ship per-unit IDs in this file; reliability files carry the raw ID map.
    unit_coord = np.arange(1, expected_n + 1, dtype=np.int64)

    da = xr.DataArray(
        psth,
        dims=("unit", "image", "time_bin"),
        coords={
            "unit": unit_coord,
            "image": np.asarray(unique_stim, dtype=np.int64),
            "time_bin": np.asarray(bin_centers_ms, dtype=np.float64),
        },
        attrs={
            "area": area,
            "bin_width_ms": bin_width_ms,
            "smoothing_method": smoothing_method,
            "reliability_threshold": reliability_threshold,
            "unit_count": expected_n,
        },
        name=f"psth_{area}",
    )
    da = da.assign_coords(trial_count=("image", np.asarray(trial_count, dtype=np.int64)))
    return da


# ---------------------------------------------------------------------------
# load_reliability_mask
# ---------------------------------------------------------------------------


def load_reliability_mask(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area,
    threshold: float = 0.16,
    use: Literal["selection", "noise_ceiling"] = "selection",
) -> xr.DataArray:
    """Return either the unit-selection mask or per-unit noise-ceiling values.

    Two semantically distinct outputs share this entry point because both are
    "reliability" in the broad sense — keep them disambiguated by the ``use``
    keyword (see INCONS-6 in the verification log).

    Parameters
    ----------
    cache_path : str | PathLike | None
        Cache override.
    area : {"v4", "msb"}
    threshold : float, optional
        Reliability cutoff applied to ``test_reliab`` when
        ``use="selection"``. Default 0.16 (the canonical project threshold).
    use : {"selection", "noise_ceiling"}, optional

        * ``"selection"`` (default) — return the **post-filter** unit-ID array
          (1-D :class:`xarray.DataArray`) for units passing
          ``test_reliab >= threshold``. Length is the number of passing units
          (447 V4 / 428 MSB at the canonical 0.16 threshold).
        * ``"noise_ceiling"`` — return the per-unit ``test_reliab`` array
          restricted to the same passing subset (1-D :class:`xarray.DataArray`,
          length 447 / 428). This is the appropriate divisor for noise-corrected
          Pearson r normalization (B1 ``r_norm`` Metric A).

    Returns
    -------
    xarray.DataArray
        1-D, dimension ``unit``, coords are the post-filter unit IDs.

    Raises
    ------
    ValueError
        If ``area`` or ``use`` is unknown, or threshold rejects all units.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")
    if use not in ("selection", "noise_ceiling"):
        raise ValueError(
            f"Unknown use={use!r}; expected one of ('selection', 'noise_ceiling')."
        )

    p = _resolve_file(f"reliability_{area}.npz", cache_path=cache_path)
    with np.load(p, allow_pickle=True) as d:
        unit_id = np.asarray(d["unit_id"]).astype(np.int64)
        test_reliab = np.asarray(d["test_reliab"]).astype(np.float64)

    pass_mask = test_reliab >= threshold
    n_pass = int(pass_mask.sum())
    if n_pass == 0:
        raise ValueError(
            f"No units pass threshold={threshold} for area={area}. "
            f"Max test_reliab = {test_reliab.max():.4f}. "
            "Lower the threshold or check cache integrity."
        )
    pass_unit_ids = unit_id[pass_mask]

    if use == "selection":
        return xr.DataArray(
            pass_unit_ids,
            dims=("unit",),
            coords={"unit": pass_unit_ids},
            attrs={
                "area": area,
                "threshold": threshold,
                "n_total": int(unit_id.size),
                "n_pass": n_pass,
                "use": "selection",
            },
            name=f"reliability_selection_{area}",
        )

    # use == "noise_ceiling"
    return xr.DataArray(
        test_reliab[pass_mask],
        dims=("unit",),
        coords={"unit": pass_unit_ids},
        attrs={
            "area": area,
            "threshold": threshold,
            "n_total": int(unit_id.size),
            "n_pass": n_pass,
            "use": "noise_ceiling",
            "description": (
                "Spearman-Brown corrected split-half reliability r per passing unit. "
                "Use as divisor for B1 noise-corrected r normalization."
            ),
        },
        name=f"reliability_noise_ceiling_{area}",
    )


# ---------------------------------------------------------------------------
# load_test_split
# ---------------------------------------------------------------------------


def load_test_split(
    cache_path: str | os.PathLike[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load NSD train / test / 12-rep-subset image-ID arrays.

    The 12-rep subset is derived at runtime by intersecting the canonical 993
    test stim IDs with the noise-ceiling cache (``test_stim`` field): every
    image used for noise-ceiling computation has at least 12 trials. This
    matches the project documentation that the 12-rep subset is a
    runtime-derived view, not a separately stored field (resolves INCONS-B).

    Parameters
    ----------
    cache_path : str | PathLike | None

    Returns
    -------
    dict
        Keys (all values are 1-D :class:`numpy.ndarray` of dtype ``int64``):

        * ``train_image_ids`` — 9007 NSD stim_index values (1-indexed).
        * ``test_image_ids`` — 993 stim_index values.
        * ``test_subset_12rep_ids`` — subset of ``test_image_ids`` for which
          a 12-rep noise-ceiling estimate is available (sorted ascending).
        * ``fob_stim_index`` — 72 FOB localizer stim_index values
          (10001..10072), retained for completeness.

    Raises
    ------
    FileNotFoundError
        If the cache or required file is missing.
    ValueError
        If train and test sets overlap (data corruption check).
    """
    p_split = _resolve_file("test_split.json", cache_path=cache_path)
    with p_split.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    train = np.asarray(raw["train_stim_index"], dtype=np.int64)
    test = np.asarray(raw["test_stim_index"], dtype=np.int64)
    fob = np.asarray(raw.get("fob_stim_index", []), dtype=np.int64)

    if train.size + test.size > 0:
        overlap = np.intersect1d(train, test, assume_unique=False)
        if overlap.size > 0:
            raise ValueError(
                f"Train and test stim_index sets overlap by {overlap.size} elements. "
                "Cache integrity violated."
            )

    # Derive the 12-rep subset from the noise-ceiling cache's test_stim field.
    p_nc = _resolve_file("noise_ceiling_5ms.npz", cache_path=cache_path)
    with np.load(p_nc) as nc:
        test_subset_12rep_ids = np.sort(np.asarray(nc["test_stim"], dtype=np.int64))

    return {
        "train_image_ids": train,
        "test_image_ids": test,
        "test_subset_12rep_ids": test_subset_12rep_ids,
        "fob_stim_index": fob,
    }


# ---------------------------------------------------------------------------
# load_noise_ceiling
# ---------------------------------------------------------------------------


def load_noise_ceiling(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area,
    split: Literal["A", "B"] = "A",
) -> xr.DataArray:
    """Per-(unit, image) or per-(unit, bin) split-half noise-ceiling array.

    Parameters
    ----------
    cache_path : str | PathLike | None
    area : {"v4", "msb"}
    split : {"A", "B"}

        * ``"A"`` (default) — per-(image, unit) trajectory split-half. Returns
          a 2-D array of shape ``(993, n_unit)`` (image-axis first).
        * ``"B"`` — per-(bin, unit) image-tuning split-half. Returns shape
          ``(60, n_unit)`` (bin-axis first).

    Returns
    -------
    xarray.DataArray
        2-D, dimensions either ``("image", "unit")`` (split A) or
        ``("time_bin", "unit")`` (split B). Values are Spearman-Brown
        corrected and clipped to ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``area`` or ``split`` is unknown.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")
    if split not in ("A", "B"):
        raise ValueError(f"Unknown split={split!r}; expected one of ('A', 'B').")

    p = _resolve_file("noise_ceiling_5ms.npz", cache_path=cache_path)
    with np.load(p) as d:
        arr = d[f"reliability_{split}_{area}"]
        test_stim = np.asarray(d["test_stim"], dtype=np.int64)
        bin_centers_ms = np.asarray(d["bin_centers_ms"], dtype=np.float64)
        n_split = int(d["n_split"])

    expected_n = UNIT_COUNT[area]
    if split == "A":
        if arr.shape != (N_TEST_IMAGE, expected_n):
            raise ValueError(
                f"Noise ceiling split A shape mismatch for area={area}: "
                f"expected ({N_TEST_IMAGE}, {expected_n}), got {arr.shape}."
            )
        return xr.DataArray(
            np.asarray(arr, dtype=np.float64),
            dims=("image", "unit"),
            coords={"image": test_stim, "unit": np.arange(1, expected_n + 1, dtype=np.int64)},
            attrs={
                "area": area,
                "split": "A",
                "n_split": n_split,
                "description": "Per-(image, unit) trajectory split-half r, Spearman-Brown corrected.",
            },
            name=f"noise_ceiling_A_{area}",
        )

    # split == "B"
    if arr.shape != (N_BIN, expected_n):
        raise ValueError(
            f"Noise ceiling split B shape mismatch for area={area}: "
            f"expected ({N_BIN}, {expected_n}), got {arr.shape}."
        )
    return xr.DataArray(
        np.asarray(arr, dtype=np.float64),
        dims=("time_bin", "unit"),
        coords={
            "time_bin": bin_centers_ms,
            "unit": np.arange(1, expected_n + 1, dtype=np.int64),
        },
        attrs={
            "area": area,
            "split": "B",
            "n_split": n_split,
            "description": "Per-(bin, unit) image-tuning split-half r, Spearman-Brown corrected.",
        },
        name=f"noise_ceiling_B_{area}",
    )


# ---------------------------------------------------------------------------
# load_model_predictions
# ---------------------------------------------------------------------------

Model = Literal["M1", "M2", "M3", "M4"]
MODELS: tuple[str, ...] = ("M1", "M2", "M3", "M4")


def load_model_predictions(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    model: Model,
    area: Area,
) -> dict[str, xr.DataArray]:
    """Load frozen baseline-model predictions on the 993 test images.

    Parameters
    ----------
    cache_path : str | PathLike | None
    model : {"M1", "M2", "M3", "M4"}
    area : {"v4", "msb"}

    Returns
    -------
    dict
        Keys:

        * ``y_test`` — :class:`xarray.DataArray` shape (image, time_bin, unit)
          float32 — ground-truth PSTH at the 993 test images.
        * ``yp_test`` — :class:`xarray.DataArray` same shape — model
          predictions on those same images.

        Both arrays use the same ``image`` coord (sorted test stim_index) and
        ``time_bin`` coord (5 ms bin centers).
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {MODELS}.")
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")

    rel_path = f"model_predictions/{model.lower()}_{area}.npz"
    try:
        p = _resolve_file(rel_path, cache_path=cache_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Required prediction file not found:\n"
            f"  {rel_path}\n\n"
            f"This file is part of the FULL data bundle (~1.6 GB across all\n"
            f"M1-M4 x V4/MSB), which is not shipped in the lite release\n"
            f"tarball (~250 MB) for OpenReview supp size reasons.\n\n"
            f"To download the full data bundle from HuggingFace:\n"
            f"  v4msb-bench-download --target ./data/dev_cache/\n\n"
            f"Or override cache location to an existing full cache:\n"
            f"  export V4MSB_BENCH_CACHE=/path/to/full/cache\n\n"
            f"See README.md 'Reviewer Setup' for the 2-step lite + download flow.\n"
            f"Original error: {exc}"
        ) from exc
    with np.load(p) as d:
        y_test = np.asarray(d["y_test"], dtype=np.float32)
        yp_test = np.asarray(d["yp_test"], dtype=np.float32)
        test_stim = np.asarray(d["test_stim"], dtype=np.int64)
        bin_centers_ms = np.asarray(d["bin_centers_ms"], dtype=np.float64)

    expected_n = UNIT_COUNT[area]
    expected_shape = (N_TEST_IMAGE, N_BIN, expected_n)
    if y_test.shape != expected_shape:
        raise ValueError(
            f"y_test shape {y_test.shape} != expected {expected_shape} "
            f"for model={model} area={area}."
        )
    if yp_test.shape != expected_shape:
        raise ValueError(
            f"yp_test shape {yp_test.shape} != expected {expected_shape} "
            f"for model={model} area={area}."
        )

    common_coords = {
        "image": test_stim,
        "time_bin": bin_centers_ms,
        "unit": np.arange(1, expected_n + 1, dtype=np.int64),
    }
    common_dims = ("image", "time_bin", "unit")
    common_attrs = {"model": model, "area": area, "n_unit": expected_n}

    return {
        "y_test": xr.DataArray(
            y_test,
            dims=common_dims,
            coords=common_coords,
            attrs={**common_attrs, "kind": "ground_truth_psth"},
            name=f"y_test_{model}_{area}",
        ),
        "yp_test": xr.DataArray(
            yp_test,
            dims=common_dims,
            coords=common_coords,
            attrs={**common_attrs, "kind": "model_prediction"},
            name=f"yp_test_{model}_{area}",
        ),
    }


# ---------------------------------------------------------------------------
# load_b2_floor (B2 within-phase split-half drift floor, pre-computed)
# ---------------------------------------------------------------------------


def load_b2_floor(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area,
) -> xr.DataArray:
    """Pre-computed B2 within-phase split-half drift floor per unit.

    Computing the floor from scratch requires raster data (per-trial spike
    counts) and 50 split-half permutations. The shipped benchmark distributes
    the floor as a derived per-unit array so users without raster access can
    still run B2 evaluation.

    Parameters
    ----------
    cache_path : str | PathLike | None
    area : {"v4", "msb"}

    Returns
    -------
    xarray.DataArray
        1-D, dimension ``unit``, length 447 (V4) or 428 (MSB). Values are
        within-phase Jaccard distance floors averaged over 50 split-half
        permutations and over early (60-110 ms) + late (150-200 ms) windows.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")

    p = _resolve_file("b2_floor.npz", cache_path=cache_path)
    with np.load(p) as d:
        floor = np.asarray(d[f"d_floor_{area}"], dtype=np.float64)

    expected_n = UNIT_COUNT[area]
    if floor.shape != (expected_n,):
        raise ValueError(
            f"b2_floor shape {floor.shape} != ({expected_n},) for area={area}."
        )
    return xr.DataArray(
        floor,
        dims=("unit",),
        coords={"unit": np.arange(1, expected_n + 1, dtype=np.int64)},
        attrs={
            "area": area,
            "description": (
                "Within-phase split-half drift floor (Jaccard distance), "
                "averaged over 50 permutations and over early/late windows."
            ),
        },
        name=f"b2_floor_{area}",
    )


# ---------------------------------------------------------------------------
# load_raster (Stage 3, raw raster — T1-B critical path)
# ---------------------------------------------------------------------------


def load_raster(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area,
) -> dict[str, np.ndarray]:
    """Load 5 ms binned raster for fix-success NSD-test trials.

    Source: ``raster_5ms_<area>.npz`` extracted by
    ``scripts/build_raster_artifact.py`` from canonical TrialRaster_*.h5.

    Returns
    -------
    dict
        * ``raster_5ms`` (n_unit, n_test_trial, 60) int — per-trial spike
          counts in 5 ms bins, post-onset window.
        * ``trial_stim_index`` (n_test_trial,) int64 — NSD stim_index per trial.
        * ``bin_centers_ms`` (60,) float — post-onset bin centers.
        * ``unit_id`` (n_unit,) int64 — UnitProp 1-indexed IDs of reliability-
          passing units.
        * ``pre_onset_ms``, ``post_onset_ms`` (int) — extraction window.

    NOTE: This is **raw raster**, not a derived artifact — no `_artifact_kind`
    metadata. T1-B reproducibility (D_eff_V4_nc=61) computes from this directly.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")

    p = _resolve_file(f"raster_5ms_{area}.npz", cache_path=cache_path)
    with np.load(p, allow_pickle=True) as d:
        out = {
            "raster_5ms": np.asarray(d["raster_5ms"]),
            "trial_stim_index": np.asarray(d["trial_stim_index"], dtype=np.int64),
            "bin_centers_ms": np.asarray(d["bin_centers_ms"], dtype=np.float64),
            "unit_id": np.asarray(d["unit_id"], dtype=np.int64),
            "pre_onset_ms": int(d["pre_onset_ms"]),
            "post_onset_ms": int(d["post_onset_ms"]),
        }
    expected_n = UNIT_COUNT[area]
    if out["raster_5ms"].shape[0] != expected_n:
        raise ValueError(
            f"raster_5ms n_unit {out['raster_5ms'].shape[0]} != expected {expected_n} "
            f"for area={area}."
        )
    return out


# ---------------------------------------------------------------------------
# Derived artifacts (Stage 3): B4 crossnobis RDM, B4b best_layer, cluster_mem
# ---------------------------------------------------------------------------


def _validate_derived_metadata(
    payload: dict[str, np.ndarray] | "np.lib.npyio.NpzFile",
    artifact_name: str,
) -> None:
    """Validate that a derived artifact npz carries the required metadata.

    Required fields (must be present + ``_artifact_kind == "derived"``):
        ``_artifact_kind``, ``_source_pipeline``, ``_raw_inputs_required``, ``_caveat``.

    Optional fields (loader is tolerant — older artifacts that lack them still
    validate):
        ``_compute_command`` — shell line to regenerate from raw inputs.
        ``_compute_args`` — JSON-encoded dict (numpy 0-d str array) of the
        Stage 1 sprint pipeline knobs (e.g. library, n_seeds, graph
        construction). Added in Stage 5 transparency-mode prep.
    """
    required = {"_artifact_kind", "_source_pipeline", "_raw_inputs_required", "_caveat"}
    missing = required - set(payload.files if hasattr(payload, "files") else payload.keys())
    if missing:
        raise ValueError(
            f"Derived artifact {artifact_name} is missing required metadata fields "
            f"{missing}. v4msb_bench refuses to use untagged derived data."
        )
    kind = str(payload["_artifact_kind"])
    if kind != "derived":
        raise ValueError(
            f"Derived artifact {artifact_name} has _artifact_kind={kind!r}, "
            f"expected 'derived'."
        )


def load_b4_crossnobis_rdm(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area,
) -> dict[str, np.ndarray]:
    """Load pre-computed B4 crossnobis-Mahalanobis RDM (38-bin).

    **Derived artifact**: pre-computed by
    ``legacy/derived_artifact_sources/compute_crossnobis_rdm.py`` from the
    raster (LedoitWolf-shrunk Sigma_hat; 2-fold image-wise split). Recompute
    requires raster + shrinkage estimator pipeline.

    Returns
    -------
    dict with keys ``rdm_triu`` (n_bin=38, n_pair=492528) float32,
    ``bin_centers_ms`` (38,), ``n_image`` (), plus the metadata block.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")
    p = _resolve_file("b4_crossnobis_rdm.npz", cache_path=cache_path)
    with np.load(p, allow_pickle=True) as d:
        _validate_derived_metadata(d, "b4_crossnobis_rdm")
        return {
            "rdm_triu": np.asarray(d[f"rdm_triu_{area}"], dtype=np.float32),
            "bin_centers_ms": np.asarray(d["bin_centers_ms"], dtype=np.float64),
            "n_image": int(d["n_image"]),
        }


def load_b4b_best_layer_arrays(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    ref_dnn: str = "resnet50",
) -> dict[str, np.ndarray]:
    """Load pre-computed B4b best-layer 38-bin sequences per (source, area).

    **Derived artifact**: pre-computed by
    ``legacy/scripts/sprint_v18_2/t1.8.2_b4b_layer_time_rsa.py`` and
    ``sprint_v18_3/t1.8.3_b4b_cross_dnn_rsa.py``. Recompute requires DNN
    feature h5 cache (~174 GB, NOT shipped).

    Parameters
    ----------
    ref_dnn : str
        Reference DNN ladder name; "resnet50" is the canonical post-D2.

    Returns
    -------
    dict
        Each key is ``"{source}_{area}"`` (e.g. ``"neural_v4"`` or
        ``"M1_msb"``); each value is an int array of length 38 (best layer
        index per eval bin). Plus metadata fields.
    """
    p = _resolve_file("b4b_best_layer_arrays.npz", cache_path=cache_path)
    with np.load(p, allow_pickle=True) as d:
        _validate_derived_metadata(d, "b4b_best_layer_arrays")
        prefix = f"{ref_dnn}__"
        out: dict[str, np.ndarray] = {}
        for k in d.files:
            if k.startswith(prefix):
                short = k[len(prefix):]
                out[short] = np.asarray(d[k], dtype=np.int64)
    if not out:
        raise ValueError(
            f"No best_layer arrays found for ref_dnn={ref_dnn!r}. "
            f"Try one of: 'resnet50' (canonical) or 'dinov3' (cross-DNN)."
        )
    return out


def load_t1a_d_eff_traj(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area = "v4",
) -> dict[str, np.ndarray]:
    """Load pre-computed T1-A architectural-ceiling D_eff trajectory.

    **Derived artifact**: pre-computed by
    ``legacy/derived_artifact_sources/compute_random_feature_d_eff_ceiling.py``
    (renamed from sprint internal name
    ``explorations/records/paper_v4msb/scripts/sprint_v16/t1a_control2_random_feature_Deff.py``).
    The sprint
    pipeline fits a per-unit ridge (alpha=100) on TRAIN (9079 NSD images) using
    4D random Gaussian features (10072, 768, 27, 27) pooled through frozen QA9
    receptive-field masks, then predicts on TEST (993 images) and computes
    D_eff (participation ratio of z-scored covariance) per 5 ms bin. The
    trajectory ``D_eff_test_traj`` (60 bins) is the architectural ceiling
    that DINOv3 ridge results must clear to count as real signal.

    Recompute requires QA9 RF params + 4D random features (~13 GB fp16) +
    per-unit ridge fit; reviewer can re-run sprint script via legacy/.

    Parameters
    ----------
    cache_path : str | PathLike | None
    area : {"v4", "msb"}, optional
        Default "v4" (the canonical sprint v1.6 anchor). MSB is shipped only
        if the dev cache contains ``t1a_d_eff_traj_msb.npz`` (sprint v1.6 did
        not run MSB; v0.1 ships V4 only and raises FileNotFoundError otherwise).

    Returns
    -------
    dict
        Keys:

        * ``d_eff_test_traj`` (n_bin,) float64 — per-bin D_eff on TEST
          predictions. Median over the eval window reproduces the sprint
          anchor 214.91 (V4) bit-identically.
        * ``d_eff_train_traj`` (n_bin,) float64 — per-bin D_eff on TRAIN
          predictions (informational; train ceiling is upper-bounded by
          n_features 10000).
        * ``bin_centers_ms`` (n_bin,) float64 — 5 ms bin centers post-onset.
        * ``eval_window_ms`` (2,) float64 — sprint default [60, 200] ms.
        * ``alpha_ridge`` () float64 — sprint ridge alpha (100.0).
        * ``rng_seed`` () int64 — sprint RNG seed (42).
        * ``feature_shape`` (4,) int64 — sprint feature shape (10072, 768, 27, 27).
        * ``sprint_v16_anchor`` () float64 — 214.91 (V4 D_eff_random_test).

    Raises
    ------
    FileNotFoundError
        If the derived artifact for the requested area is not in the cache.
    ValueError
        If the artifact is missing the ``_artifact_kind = "derived"`` tag.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")
    p = _resolve_file(f"t1a_d_eff_traj_{area}.npz", cache_path=cache_path)
    with np.load(p, allow_pickle=True) as d:
        _validate_derived_metadata(d, f"t1a_d_eff_traj_{area}")
        return {
            "d_eff_test_traj": np.asarray(d["d_eff_test_traj"], dtype=np.float64),
            "d_eff_train_traj": np.asarray(d["d_eff_train_traj"], dtype=np.float64),
            "bin_centers_ms": np.asarray(d["bin_centers_ms"], dtype=np.float64),
            "eval_window_ms": np.asarray(d["eval_window_ms"], dtype=np.float64),
            "alpha_ridge": float(d["alpha_ridge"]),
            "rng_seed": int(d["rng_seed"]),
            "feature_shape": np.asarray(d["feature_shape"], dtype=np.int64),
            "sprint_v16_anchor": float(d["sprint_v16_anchor"]),
        }


def load_cluster_membership(
    cache_path: str | os.PathLike[str] | None = None,
    *,
    area: Area,
    graph: str = "A",
    algo: str = "leiden",
) -> dict[str, np.ndarray]:
    """Load pre-computed cluster membership arrays (B6 RRR cluster lens).

    **Derived artifact**: pre-computed by within-area community detection.

    Returns dict with ``cluster_id`` (n_unit_active,), ``stability``
    (n_unit_active,), ``active_idx`` (n_unit_active,) — indices into the
    canonical 447 V4 / 428 MSB unit set.
    """
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}.")
    A = area.upper()
    p = _resolve_file("cluster_membership.npz", cache_path=cache_path)
    with np.load(p, allow_pickle=True) as d:
        _validate_derived_metadata(d, "cluster_membership")
        return {
            "cluster_id": np.asarray(d[f"cluster_id_{graph}_{A}_{algo}"], dtype=np.int64),
            "stability": np.asarray(d[f"stability_{graph}_{A}"], dtype=np.float64),
            "active_idx": np.asarray(d[f"active_idx_{graph}_{A}"], dtype=np.int64),
        }


__all__ = [
    "AREAS",
    "DEFAULT_BIN_CENTERS_MS",
    "MODELS",
    "N_BIN",
    "N_IMAGE",
    "N_TEST_IMAGE",
    "UNIT_COUNT",
    "Area",
    "Model",
    "CACHE_ENV_VAR",
    "DEFAULT_USER_CACHE",
    "resolve_cache_path",
    "load_psth",
    "load_reliability_mask",
    "load_test_split",
    "load_noise_ceiling",
    "load_model_predictions",
    "load_b2_floor",
    "load_raster",
    "load_b4_crossnobis_rdm",
    "load_b4b_best_layer_arrays",
    "load_t1a_d_eff_traj",
    "load_cluster_membership",
]
