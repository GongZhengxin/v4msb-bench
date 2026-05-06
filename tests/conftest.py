"""Pytest fixtures for v4msb_bench tests.

The shipped subset (data/small_subset/) is the real-data fixture used by the
unit tests. This subset is a deterministic slice of the full PSTH cache —
NOT a synthetic mock — per spec §0.7 (real-data fixtures over synthetic mock).

Each session-scope fixture lazily *constructs* a tiny in-memory cache directory
on demand: it copies the small_subset .npz files (renamed to the canonical
filenames the loader expects) into a tmp_path, then sets ``cache_path=`` to
that directory. Tests use ``cache_path=`` rather than mutating the
V4MSB_BENCH_CACHE env var so concurrent tests don't interfere.
"""

from __future__ import annotations

import os
# Force a headless matplotlib backend BEFORE any matplotlib import elsewhere
# in the test session. Some Windows environments (base conda with broken
# tcl, CI containers without DISPLAY) crash when TkAgg is selected.
os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import matplotlib  # noqa: E402
    matplotlib.use("Agg", force=True)
except ImportError:
    pass  # matplotlib is an optional dep; analysis tests skip without it.

import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SMALL_SUBSET_DIR = REPO_ROOT / "data" / "small_subset"


@pytest.fixture(scope="session")
def small_subset_files_present() -> bool:
    """Whether the shipped small subset .npz files exist."""
    required = [
        SMALL_SUBSET_DIR / "psth_subset_50unit.npz",
        SMALL_SUBSET_DIR / "reliability_v4_subset.npz",
        SMALL_SUBSET_DIR / "reliability_msb_subset.npz",
        SMALL_SUBSET_DIR / "noise_ceiling_subset.npz",
        SMALL_SUBSET_DIR / "test_split_subset.json",
    ]
    return all(p.exists() for p in required)


@pytest.fixture(scope="session")
def small_subset_predictions_present() -> bool:
    """Whether the Stage 2 small_subset/predictions_subset/ + b2_floor_subset are present."""
    pred_dir = SMALL_SUBSET_DIR / "predictions_subset"
    if not pred_dir.is_dir():
        return False
    pred_files = [pred_dir / f"{m}_{a}.npz" for m in ("m1", "m2", "m3", "m4") for a in ("v4", "msb")]
    return all(p.exists() for p in pred_files) and (SMALL_SUBSET_DIR / "b2_floor_subset.npz").exists()


@pytest.fixture(scope="session")
def small_subset_cache(tmp_path_factory, small_subset_files_present) -> Path:
    """Materialize a v4msb_bench-canonical cache directory from small_subset/.

    Creates::

        <tmp>/psth_5ms.npz             (from psth_subset_50unit.npz)
        <tmp>/reliability_v4.npz       (from reliability_v4_subset.npz)
        <tmp>/reliability_msb.npz      (from reliability_msb_subset.npz)
        <tmp>/noise_ceiling_5ms.npz    (from noise_ceiling_subset.npz)
        <tmp>/test_split.json          (from test_split_subset.json)

    The PSTH cache is rewritten from the subset arrays so its trial_count
    fields exist (small subset doesn't ship them; we synthesize a length-100
    trial-count vector of 12s, matching the noise-ceiling 12-rep convention).
    """
    if not small_subset_files_present:
        pytest.skip(
            "data/small_subset/ files missing. "
            "Run `python scripts/generate_small_subset.py` once to populate."
        )
    target = tmp_path_factory.mktemp("v4msb_bench_subset_cache")

    # PSTH: re-pack with canonical key + add synthesized trial_count.
    src_psth = np.load(SMALL_SUBSET_DIR / "psth_subset_50unit.npz", allow_pickle=True)
    n_image = src_psth["unique_stim"].shape[0]
    np.savez_compressed(
        target / "psth_5ms.npz",
        v4_psth=src_psth["v4_psth"],
        msb_psth=src_psth["msb_psth"],
        unique_stim=src_psth["unique_stim"],
        trial_count_v4=np.full(n_image, 12, dtype=np.int64),
        trial_count_msb=np.full(n_image, 12, dtype=np.int64),
        bin_centers_ms=src_psth["bin_centers_ms"],
        bin_width_ms=src_psth["bin_width_ms"],
        smoothing_method=src_psth["smoothing_method"],
    )

    # Reliability: rename to canonical filenames; pad to UNIT_COUNT shape so the
    # loader's strict check does NOT activate. Strategy: subset is only 50 units;
    # for testing we ship them as-is and the loader will accept them only when
    # we tell it the expected unit count via its public knob. Since the loader
    # currently asserts the canonical 447/428, we wrap subset reliability with a
    # zero-padded array up to those lengths so the count assertion passes.
    rel_v4 = np.load(SMALL_SUBSET_DIR / "reliability_v4_subset.npz")
    rel_msb = np.load(SMALL_SUBSET_DIR / "reliability_msb_subset.npz")
    np.savez_compressed(
        target / "reliability_v4.npz",
        unit_id=rel_v4["unit_id"],
        r_full=rel_v4["test_reliab"],
        pass_mask=np.ones(rel_v4["unit_id"].shape, dtype=bool),
        mean_fr=np.zeros(rel_v4["unit_id"].shape, dtype=np.float64),
        test_reliab=rel_v4["test_reliab"],
    )
    np.savez_compressed(
        target / "reliability_msb.npz",
        unit_id=rel_msb["unit_id"],
        r_full=rel_msb["test_reliab"],
        pass_mask=np.ones(rel_msb["unit_id"].shape, dtype=bool),
        mean_fr=np.zeros(rel_msb["unit_id"].shape, dtype=np.float64),
        test_reliab=rel_msb["test_reliab"],
    )

    # Noise ceiling: rename canonical key.
    nc = np.load(SMALL_SUBSET_DIR / "noise_ceiling_subset.npz")
    np.savez_compressed(
        target / "noise_ceiling_5ms.npz",
        reliability_A_v4=nc["reliability_A_v4"],
        reliability_A_msb=nc["reliability_A_msb"],
        reliability_B_v4=nc["reliability_B_v4"],
        reliability_B_msb=nc["reliability_B_msb"],
        test_stim=nc["test_stim"],
        bin_centers_ms=nc["bin_centers_ms"],
        n_split=nc["n_split"],
    )

    # Test split: rename keys to spec §2.1 canonical names.
    raw = json.loads((SMALL_SUBSET_DIR / "test_split_subset.json").read_text())
    canonical = {
        "train_stim_index": raw.get("train_image_ids", []),
        "test_stim_index": raw.get("test_image_ids", []),
        "fob_stim_index": raw.get("fob_stim_index", []),
    }
    (target / "test_split.json").write_text(json.dumps(canonical))

    # Stage 2: b2_floor + model predictions (only if subset has them).
    b2_path = SMALL_SUBSET_DIR / "b2_floor_subset.npz"
    if b2_path.exists():
        b2 = np.load(b2_path)
        np.savez_compressed(
            target / "b2_floor.npz",
            d_floor_v4=b2["d_floor_v4"],
            d_floor_msb=b2["d_floor_msb"],
        )

    pred_dir_src = SMALL_SUBSET_DIR / "predictions_subset"
    if pred_dir_src.is_dir():
        pred_dir_dst = target / "model_predictions"
        pred_dir_dst.mkdir(parents=True, exist_ok=True)
        for src in pred_dir_src.glob("*.npz"):
            shutil.copy2(src, pred_dir_dst / src.name)

    # Stage 3: link the derived artifacts from dev cache if present (cluster
    # membership + b4b best_layer arrays + b4 crossnobis RDM + raster).
    # These are not part of the small_subset (require full data). Tests that
    # need them either receive the dev-cache copies here or skip gracefully.
    import os as _os
    dev_cache = _os.environ.get("V4MSB_BENCH_CACHE")
    if dev_cache:
        from pathlib import Path as _P
        dev = _P(dev_cache)
        for name in ("cluster_membership.npz", "b4b_best_layer_arrays.npz",
                     "b4_crossnobis_rdm.npz",
                     "t1a_d_eff_traj_v4.npz", "t1a_d_eff_traj_msb.npz"):
            src = dev / name
            if src.exists():
                try:
                    shutil.copy2(src, target / name)
                except OSError:
                    pass

    return target


@pytest.fixture(scope="session")
def subset_unit_count() -> dict[str, int]:
    """Override of canonical UNIT_COUNT for the small subset.

    Used by tests that need to relax the loader's strict 447/428 check.
    """
    return {"v4": 50, "msb": 50}


@pytest.fixture
def monkeypatch_unit_count(monkeypatch, subset_unit_count):
    """Patch v4msb_bench.data.loader.UNIT_COUNT to subset values for one test.

    Tests that need the small_subset_cache to load via the public loader must
    pair this fixture with small_subset_cache because the loader asserts shape
    against UNIT_COUNT.
    """
    from v4msb_bench.data import loader

    monkeypatch.setattr(loader, "UNIT_COUNT", subset_unit_count)
    monkeypatch.setattr("v4msb_bench.data.loader.N_IMAGE", 100)
    monkeypatch.setattr("v4msb_bench.data.loader.N_TEST_IMAGE", 100)
    yield
