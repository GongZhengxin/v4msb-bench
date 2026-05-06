"""Generate the 50-unit × 100-image small subset used by tests + quick_verify.

Reads the full cache via the public ``v4msb_bench.data`` loaders (which honor
``V4MSB_BENCH_CACHE``), selects the top-N highest-``test_reliab`` units per
area + a deterministic random sample of the 993 test images, and writes a
small set of .npz / .json files to a target directory (default
``data/small_subset/`` at repo root).

Run once when the full cache is available; commit the resulting files to the
repo so reviewers can `git clone` and run `pytest` / `quick_verify` without
downloading.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "small_subset",
        help="Target directory (will be created). Default: <repo>/data/small_subset/",
    )
    parser.add_argument("--n-unit-per-area", type=int, default=50, dest="n_unit_per_area")
    parser.add_argument("--n-image", type=int, default=100, dest="n_image")
    parser.add_argument("--rng-seed", type=int, default=2026, dest="rng_seed")
    args = parser.parse_args()

    # Lazy import: this script is invoked outside pytest so we want a clear
    # ImportError if the package isn't installed.
    from v4msb_bench.data import (
        MODELS,
        load_b2_floor,
        load_model_predictions,
        load_noise_ceiling,
        load_psth,
        load_reliability_mask,
        load_test_split,
    )

    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Writing small subset to {out}")
    print(f"n_unit_per_area = {args.n_unit_per_area}")
    print(f"n_image         = {args.n_image}")
    print(f"rng_seed        = {args.rng_seed}")

    rng = np.random.default_rng(args.rng_seed)

    # 1. Top-N V4 + MSB units by test_reliab (drawn from the post-filter pool).
    rel_v4_full = load_reliability_mask(area="v4", use="noise_ceiling")
    rel_msb_full = load_reliability_mask(area="msb", use="noise_ceiling")

    def _top_n_indices(rel: "np.ndarray", n: int) -> np.ndarray:
        return np.argsort(rel)[-n:][::-1]  # descending by reliability

    top_v4_pos = _top_n_indices(rel_v4_full.values, args.n_unit_per_area)
    top_msb_pos = _top_n_indices(rel_msb_full.values, args.n_unit_per_area)

    # 2. 100 random test images.
    split = load_test_split()
    test_ids = split["test_image_ids"]
    sampled_image_ids = np.sort(rng.choice(test_ids, size=args.n_image, replace=False))

    # 3. PSTH subset.
    psth_v4 = load_psth(area="v4")
    psth_msb = load_psth(area="msb")

    # Slice along image axis using stim_index coords.
    image_mask_v4 = np.isin(psth_v4["image"].values, sampled_image_ids)
    image_mask_msb = np.isin(psth_msb["image"].values, sampled_image_ids)

    # Confirm both areas resolve the same image positions (they should — same cache axis).
    assert image_mask_v4.sum() == args.n_image, (
        f"V4 image mask hit {image_mask_v4.sum()} != {args.n_image} expected"
    )
    assert image_mask_msb.sum() == args.n_image

    psth_v4_sub = psth_v4.values[top_v4_pos][:, image_mask_v4, :].astype(np.float32)
    psth_msb_sub = psth_msb.values[top_msb_pos][:, image_mask_msb, :].astype(np.float32)

    # 4. Noise ceiling subset.
    nc_a_v4 = load_noise_ceiling(area="v4", split="A")
    nc_a_msb = load_noise_ceiling(area="msb", split="A")
    nc_b_v4 = load_noise_ceiling(area="v4", split="B")
    nc_b_msb = load_noise_ceiling(area="msb", split="B")

    # NC test_stim is sorted ascending — so we slice on the same image_mask logic.
    nc_image_mask_v4 = np.isin(nc_a_v4["image"].values, sampled_image_ids)
    nc_image_mask_msb = np.isin(nc_a_msb["image"].values, sampled_image_ids)
    rel_a_v4_sub = nc_a_v4.values[nc_image_mask_v4][:, top_v4_pos]
    rel_a_msb_sub = nc_a_msb.values[nc_image_mask_msb][:, top_msb_pos]
    rel_b_v4_sub = nc_b_v4.values[:, top_v4_pos]
    rel_b_msb_sub = nc_b_msb.values[:, top_msb_pos]

    # 5. Reliability files (sliced + simplified for shipped-in-repo size).
    rel_v4_sub_ids = rel_v4_full["unit"].values[top_v4_pos]
    rel_msb_sub_ids = rel_msb_full["unit"].values[top_msb_pos]
    rel_v4_sub_vals = rel_v4_full.values[top_v4_pos]
    rel_msb_sub_vals = rel_msb_full.values[top_msb_pos]

    # ---- Write outputs ----
    np.savez_compressed(
        out / "psth_subset_50unit.npz",
        v4_psth=psth_v4_sub,
        msb_psth=psth_msb_sub,
        unique_stim=sampled_image_ids.astype(np.int64),
        bin_centers_ms=psth_v4["time_bin"].values.astype(np.float64),
        bin_width_ms=np.int64(psth_v4.attrs["bin_width_ms"]),
        smoothing_method=str(psth_v4.attrs["smoothing_method"]),
        v4_unit_id=rel_v4_sub_ids.astype(np.int64),
        msb_unit_id=rel_msb_sub_ids.astype(np.int64),
    )

    np.savez_compressed(
        out / "reliability_v4_subset.npz",
        unit_id=rel_v4_sub_ids.astype(np.int64),
        test_reliab=rel_v4_sub_vals.astype(np.float64),
    )
    np.savez_compressed(
        out / "reliability_msb_subset.npz",
        unit_id=rel_msb_sub_ids.astype(np.int64),
        test_reliab=rel_msb_sub_vals.astype(np.float64),
    )

    np.savez_compressed(
        out / "noise_ceiling_subset.npz",
        reliability_A_v4=rel_a_v4_sub.astype(np.float64),
        reliability_A_msb=rel_a_msb_sub.astype(np.float64),
        reliability_B_v4=rel_b_v4_sub.astype(np.float64),
        reliability_B_msb=rel_b_msb_sub.astype(np.float64),
        test_stim=sampled_image_ids.astype(np.int64),
        bin_centers_ms=psth_v4["time_bin"].values.astype(np.float64),
        n_split=np.int64(nc_a_v4.attrs.get("n_split", 20)),
    )

    # ---- B2 floor subset ----
    try:
        b2_v4 = load_b2_floor(area="v4")
        b2_msb = load_b2_floor(area="msb")
        np.savez_compressed(
            out / "b2_floor_subset.npz",
            d_floor_v4=b2_v4.values[top_v4_pos].astype(np.float64),
            d_floor_msb=b2_msb.values[top_msb_pos].astype(np.float64),
        )
    except FileNotFoundError as e:
        print(f"  WARNING: b2_floor not in cache; small subset skipped (Stage 2+ required). {e}")

    # ---- Predictions subset (one .npz per (model, area)) ----
    pred_dir = out / "predictions_subset"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for model_id in MODELS:
        for area_, top_pos, n_image_in_subset in (
            ("v4", top_v4_pos, args.n_image),
            ("msb", top_msb_pos, args.n_image),
        ):
            try:
                pred = load_model_predictions(model=model_id, area=area_)
            except FileNotFoundError:
                print(f"  WARNING: predictions for {model_id}/{area_} missing — subset skipped.")
                continue
            y = pred["y_test"]
            yp = pred["yp_test"]
            test_imgs = y["image"].values
            img_mask = np.isin(test_imgs, sampled_image_ids)
            assert int(img_mask.sum()) == n_image_in_subset, (
                f"image mask: {model_id}/{area_} got {img_mask.sum()} != {n_image_in_subset}"
            )
            y_sub = y.values[img_mask][:, :, top_pos].astype(np.float32)
            yp_sub = yp.values[img_mask][:, :, top_pos].astype(np.float32)
            np.savez_compressed(
                pred_dir / f"{model_id.lower()}_{area_}.npz",
                y_test=y_sub,
                yp_test=yp_sub,
                test_stim=sampled_image_ids.astype(np.int64),
                bin_centers_ms=psth_v4["time_bin"].values.astype(np.float64),
                model_id=str(model_id),
                area=str(area_),
            )

    test_split_subset = {
        "train_image_ids": [],  # not meaningful in subset; reviewer uses sampled_image_ids only
        "test_image_ids": sampled_image_ids.astype(int).tolist(),
        "test_subset_12rep_ids": sampled_image_ids.astype(int).tolist(),
        "fob_stim_index": [],
        "rng_seed": args.rng_seed,
        "source": "scripts/generate_small_subset.py",
    }
    (out / "test_split_subset.json").write_text(
        json.dumps(test_split_subset, indent=2), encoding="utf-8"
    )

    print(f"\nWrote {len(list(out.glob('*')))} files. Sizes (bytes):")
    for p in sorted(out.glob("*")):
        if p.is_file():
            print(f"  {p.name:40s}  {p.stat().st_size:>12,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
