"""One-time extraction: 5 ms binned raster for fix-success test trials.

Reads the canonical TrialRaster_*.h5 (per-area), reliability-filters units,
selects fix-success NSD-test trials, bins 1 ms → 5 ms post-onset window
(50..350 ms of the 1 ms axis → 300 ms / 5 = 60 bins).

Output (one file per area): ``raster_5ms_<area>.npz`` containing:

* ``raster_5ms`` (n_unit, n_test_trial, 60) int16 — binned spike counts
* ``trial_stim_index`` (n_test_trial,) int — NSD stim_index per trial
* ``bin_centers_ms`` (60,) float — post-onset bin centers
* ``unit_id`` (n_unit,) int — UnitProp 1-indexed IDs of reliability-passing units
* metadata fields (raw, NOT a derived artifact)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np


def _bin_5ms(arr_1ms_axis_last: np.ndarray) -> np.ndarray:
    s = arr_1ms_axis_last.shape
    return arr_1ms_axis_last.reshape(*s[:-1], 60, 5).sum(axis=-1).astype(np.int32)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True,
                        help="Target dir (e.g. v4msb_bench dev cache root).")
    parser.add_argument("--raster-h5-v4", type=Path, required=True)
    parser.add_argument("--raster-h5-msb", type=Path, required=True)
    parser.add_argument("--rel-v4", type=Path, required=True,
                        help="Path to reliability_v4.npz (from phase0_audit).")
    parser.add_argument("--rel-msb", type=Path, required=True)
    parser.add_argument("--trial-record", type=Path, required=True,
                        help="TrialRecord_<session>.csv path.")
    parser.add_argument("--test-split", type=Path, required=True,
                        help="nsd_image_split.json path.")
    parser.add_argument("--pre-onset-ms", type=int, default=50)
    parser.add_argument("--post-onset-ms", type=int, default=300)
    args = parser.parse_args(argv)

    # Lazy imports — these helpers come from analysis_codes / pandas / json.
    import json
    import pandas as pd

    # raster IO from the existing analysis_codes module (dev environment only;
    # NOT imported by v4msb_bench v0.1 release code).
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "src"))
    from analysis_codes.io import load_raster_h5_fast  # type: ignore[import-not-found]

    pre = int(args.pre_onset_ms)
    post = int(args.post_onset_ms)
    bin_centers_ms = (np.arange(60, dtype=np.float64) * 5.0 + 2.5)
    args.target.mkdir(parents=True, exist_ok=True)

    # Trial record + test split shared across V4/MSB.
    df = pd.read_csv(args.trial_record)
    fix = df["fix_success"].to_numpy().astype(bool)
    is_test = df["is_test"].to_numpy().astype(bool)
    stim_per_trial = df["stim_index"].to_numpy().astype(np.int64)

    split = json.loads(args.test_split.read_text())
    nsd_test = np.asarray(split["test_stim_index"], dtype=np.int64)

    trial_keep = fix & is_test & np.isin(stim_per_trial, nsd_test)
    test_trials = np.where(trial_keep)[0]
    test_stim_per_trial = stim_per_trial[test_trials]
    print(f"  Common: {len(test_trials)} fix-success NSD-test trials selected.")

    for area, h5_path, rel_path in (
        ("v4", args.raster_h5_v4, args.rel_v4),
        ("msb", args.raster_h5_msb, args.rel_msb),
    ):
        print(f"\n=== {area.upper()} ===")
        rel = np.load(rel_path, allow_pickle=True)
        pass_mask = rel["pass_mask"].astype(bool)
        unit_id = rel["unit_id"][pass_mask].astype(np.int64)
        print(f"  reliability-passing units: {pass_mask.sum()}/{pass_mask.size}")

        print(f"  Loading {h5_path} ...")
        raster_full = load_raster_h5_fast(str(h5_path))  # (n_unit_full, n_trial_full, n_time_full)
        # Apply reliability filter + post-onset slice + test trial slice.
        raster = raster_full[pass_mask][:, :, pre : pre + post]
        raster = raster[:, test_trials, :]
        print(f"  raster slice (units, test_trials, time_1ms): {raster.shape}")

        # Bin 1 ms → 5 ms (sum over 5-bin groups).
        raster_5ms = _bin_5ms(raster)
        # int32 may exceed int16 range; clip to int16 (5 ms count of >32k in one bin
        # would be impossible but be safe).
        if raster_5ms.max() > np.iinfo(np.int16).max:
            print(f"  WARNING: 5 ms bin spike-count max = {raster_5ms.max()} exceeds int16; "
                  f"keeping int32.")
            raster_5ms_dtype = raster_5ms
        else:
            raster_5ms_dtype = raster_5ms.astype(np.int16)
        print(f"  raster_5ms shape: {raster_5ms_dtype.shape}, dtype {raster_5ms_dtype.dtype}, "
              f"max {raster_5ms_dtype.max()}, total nnz frac "
              f"{(raster_5ms_dtype != 0).mean():.3f}")

        out = args.target / f"raster_5ms_{area}.npz"
        np.savez_compressed(
            out,
            raster_5ms=raster_5ms_dtype,
            trial_stim_index=test_stim_per_trial.astype(np.int64),
            bin_centers_ms=bin_centers_ms,
            unit_id=unit_id,
            pre_onset_ms=np.int64(pre),
            post_onset_ms=np.int64(post),
        )
        size_mb = out.stat().st_size / 1e6
        print(f"  wrote {out.name}: {size_mb:.1f} MB")

    print("\n=== Raster artifact extraction complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
