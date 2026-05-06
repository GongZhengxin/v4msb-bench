"""Extract T1-A architectural-ceiling D_eff trajectory as a derived artifact.

T1-A computes the participation-ratio D_eff that the random-feature ridge readout
pipeline (768-channel Gaussian features pooled through frozen QA9 RFs, per-unit
Ridge alpha=100) can reach when fit on TRAIN (9079 NSD images) and evaluated on
TEST (993 images). The TRAIN/TEST split is the architectural ceiling that
DINOv3 ridge results must clear to count as real signal.

Re-running the full source pipeline requires:
    * RF parameters from QA9 phase-b checkpoint (mu_h_deg, mu_w_deg,
      sigma_iso_deg, estimable, nsd_deg per unit).
    * 4D random Gaussian features (10072 images x 768 ch x 27 x 27, fp16, ~13 GB).
    * Per-unit ridge fit + predict on 60 bins (~10-15 min on CPU).

Source: ``legacy/derived_artifact_sources/compute_random_feature_d_eff_ceiling.py``
(renamed from sprint internal name
``explorations/records/paper_v4msb/scripts/sprint_v16/t1a_control2_random_feature_Deff.py``).
This script does NOT re-run that pipeline; it ships the already-computed
``D_eff_test_traj`` (60-bin trajectory)
plus the bin centers, allowing the T1-A loader to reproduce the
214.91 anchor exactly via ``np.median(D_eff_test_traj[eval_window_mask])``.

Per spec convention (see ``build_derived_artifacts.py`` for the other 3 derived
artifacts), the npz carries the metadata fields::

    _artifact_kind = "derived"
    _source_pipeline = path to sprint script
    _compute_command = how to regenerate
    _raw_inputs_required = list of raw inputs the source pipeline reads
    _caveat = human-readable warning that this is pre-computed

Loaders in ``v4msb_bench.data.loader`` validate ``_artifact_kind == "derived"``
before use.

Usage
-----

::

    uv run python scripts/build_t1a_artifact.py \\
        --target  /path/to/v4msb_bench_dev_cache/ \\
        --v4-source /path/to/T1A_control2_random_feature_Deff.npz

If ``--msb-source`` is omitted (the canonical sprint v1.6 only ran V4) the
artifact still ships V4. The MSB axis falls back to V4-only ceiling reporting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# Eval window the sprint script and the T1-A axis both use (median is taken
# over bin centers within [60, 200] ms). Stored only for documentation; the
# loader applies its own eval_window_ms config.
SPRINT_EVAL_WINDOW_MS = (60, 200)
SPRINT_ALPHA = 100.0
SPRINT_RNG_SEED = 42
SPRINT_FEATURE_SHAPE = (10072, 768, 27, 27)
SPRINT_ANCHOR = 214.91


def _save_with_metadata(path: Path, **arrays_and_meta) -> None:
    np.savez_compressed(path, **arrays_and_meta)
    size_kb = path.stat().st_size / 1e3
    print(f"  wrote {path.name}: {size_kb:.1f} KB")


def _build_one_area(
    target: Path,
    *,
    area: str,
    source_npz: Path,
    source_json: Path | None,
) -> None:
    print(f"\n=== Derived artifact: t1a_d_eff_traj_{area}.npz ===")
    if not source_npz.exists():
        raise FileNotFoundError(
            f"T1-A {area.upper()} source npz missing: {source_npz}\n"
            "Re-run the sprint pipeline if you need to regenerate from scratch:\n"
            f"    uv run python legacy/derived_artifact_sources/"
            "compute_random_feature_d_eff_ceiling.py"
        )
    src = np.load(source_npz)
    print(f"  source keys: {list(src.files)}")
    bc = np.asarray(src["bc"], dtype=np.float64)
    d_eff_test_traj = np.asarray(src["D_eff_test_traj"], dtype=np.float64)
    if "D_eff_train_traj" in src.files:
        d_eff_train_traj = np.asarray(src["D_eff_train_traj"], dtype=np.float64)
    else:
        d_eff_train_traj = np.full_like(d_eff_test_traj, np.nan)
    if d_eff_test_traj.shape != bc.shape:
        raise ValueError(
            f"D_eff_test_traj shape {d_eff_test_traj.shape} != bc shape "
            f"{bc.shape} for {area} source {source_npz.name}."
        )

    # Anchor sanity for V4: median over [60, 200] should reproduce 214.91.
    eval_mask = (bc >= SPRINT_EVAL_WINDOW_MS[0]) & (bc <= SPRINT_EVAL_WINDOW_MS[1])
    anchor_reproduced = float(np.median(d_eff_test_traj[eval_mask]))
    print(
        f"  bc shape: {bc.shape}, n_eval_bins: {int(eval_mask.sum())}, "
        f"D_eff_test median in eval window: {anchor_reproduced:.4f}"
    )
    if area == "v4":
        delta_pct = abs(anchor_reproduced - SPRINT_ANCHOR) / SPRINT_ANCHOR * 100
        if delta_pct > 1.0:
            raise ValueError(
                f"V4 anchor reproduction off by {delta_pct:.2f}% "
                f"({anchor_reproduced:.4f} vs anchor {SPRINT_ANCHOR}); "
                "source npz may be stale or from a different run."
            )

    # Optional sidecar JSON sanity (sprint v1.6 ships one with key metadata).
    sprint_meta: dict[str, object] = {}
    if source_json is not None and source_json.exists():
        try:
            sprint_meta = json.loads(source_json.read_text())
            print(f"  sprint sidecar JSON keys: {list(sprint_meta.keys())}")
        except (OSError, json.JSONDecodeError) as e:
            print(f"  WARNING: sidecar JSON unreadable: {e}")

    metadata = {
        "_artifact_kind": np.array("derived"),
        "_source_pipeline": np.array(
            "legacy/derived_artifact_sources/compute_random_feature_d_eff_ceiling.py"
        ),
        "_compute_command": np.array(
            f"uv run python scripts/build_t1a_artifact.py --area {area}"
        ),
        "_raw_inputs_required": np.array([
            "qa9_phase_b_rf_params (mu_h_deg, mu_w_deg, sigma_iso_deg, estimable, nsd_deg)",
            "per_stim_psth_5ms (V4 + MSB neural PSTH, 60-bin)",
            "nsd_image_split (9079/993 train/test)",
        ]),
        "_caveat": np.array(
            "Pre-computed random-feature ridge D_eff trajectory; v0.1 ships as "
            "ready-to-use architectural ceiling reference (V4 anchor "
            f"D_eff_random_test={SPRINT_ANCHOR}, eval window [60, 200] ms). "
            "Recompute requires QA9 RF params + 4D random Gaussian features "
            "(~13 GB fp16) + per-unit ridge fit; reviewer can re-run sprint "
            "script via legacy/."
        ),
    }
    _save_with_metadata(
        target / f"t1a_d_eff_traj_{area}.npz",
        bin_centers_ms=bc,
        d_eff_test_traj=d_eff_test_traj,
        d_eff_train_traj=d_eff_train_traj,
        eval_window_ms=np.asarray(SPRINT_EVAL_WINDOW_MS, dtype=np.float64),
        alpha_ridge=np.float64(SPRINT_ALPHA),
        rng_seed=np.int64(SPRINT_RNG_SEED),
        feature_shape=np.asarray(SPRINT_FEATURE_SHAPE, dtype=np.int64),
        sprint_v16_anchor=np.float64(SPRINT_ANCHOR),
        **metadata,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--target", type=Path, required=True,
                        help="Target cache directory (will be created).")
    parser.add_argument("--v4-source", type=Path, required=True, dest="v4_source",
                        help="Path to T1A_control2_random_feature_Deff.npz "
                        "(V4; from sprint_v16). MUST have keys 'bc' (60,) "
                        "+ 'D_eff_test_traj' (60,).")
    parser.add_argument("--v4-source-json", type=Path, required=False, dest="v4_source_json",
                        help="Optional sidecar JSON with sprint summary "
                        "(T1A_control2_random_feature_Deff.json).")
    parser.add_argument("--msb-source", type=Path, required=False, dest="msb_source",
                        help="Optional MSB version of the same. The canonical sprint "
                        "v1.6 only ran V4; MSB ceiling is undefined in v0.1.")
    parser.add_argument("--msb-source-json", type=Path, required=False, dest="msb_source_json")
    args = parser.parse_args(argv)

    args.target.mkdir(parents=True, exist_ok=True)
    print(f"Target: {args.target}")

    _build_one_area(args.target, area="v4",
                    source_npz=args.v4_source.expanduser().resolve(),
                    source_json=(args.v4_source_json.expanduser().resolve()
                                 if args.v4_source_json else None))

    if args.msb_source is not None:
        _build_one_area(args.target, area="msb",
                        source_npz=args.msb_source.expanduser().resolve(),
                        source_json=(args.msb_source_json.expanduser().resolve()
                                     if args.msb_source_json else None))
    else:
        print("\n  (no --msb-source provided; MSB ceiling not shipped in v0.1)")

    print("\n=== T1-A artifact extraction complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
