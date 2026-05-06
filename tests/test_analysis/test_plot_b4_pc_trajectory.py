"""Unit tests for v4msb_bench.analysis.plot_b4_pc_trajectory.

Uses a tiny synthetic ``b4_out`` containing an embedded per-bin RDM so the
tests are fast (<1 s total) and don't require the dev cache. The function
contract is purely a function of ``rdm_triu`` + ``bin_centers_ms``; the plot
output only needs to respect that contract.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

# Skip the whole module if matplotlib (and sklearn) are unavailable in env.
_HAVE_MPL = importlib.util.find_spec("matplotlib") is not None
_HAVE_SKLEARN = importlib.util.find_spec("sklearn") is not None
pytestmark = pytest.mark.skipif(
    not (_HAVE_MPL and _HAVE_SKLEARN),
    reason="matplotlib and/or scikit-learn not installed",
)


def _make_synthetic_b4_out(n_bin: int = 12, n_image: int = 20, seed: int = 0) -> dict:
    """Construct a minimal b4_out with an embedded per-bin RDM upper-tri."""
    rng = np.random.default_rng(seed)
    n_pair = n_image * (n_image - 1) // 2
    # Make the RDMs slowly drift over time so PCA finds structure.
    base = rng.standard_normal(n_pair).astype(np.float32)
    delta = rng.standard_normal(n_pair).astype(np.float32) * 0.05
    rdm_triu = np.stack([base + delta * t for t in range(n_bin)], axis=0)
    bc = np.linspace(60.0, 250.0, n_bin)
    return {
        "axis_id": "b4",
        "area": "v4",
        "numerical_results": {
            "pearson": {
                "L_pearson": 100.0,
                "rdm_triu": rdm_triu,
                "bin_centers_ms": bc,
            },
        },
    }


def test_plot_b4_pc_trajectory_returns_fig():
    from v4msb_bench.analysis import plot_b4_pc_trajectory

    b4_out = _make_synthetic_b4_out()
    fig = plot_b4_pc_trajectory(b4_out, method="pearson")
    import matplotlib.figure as mfig  # imported lazily after the call

    assert fig is not None
    assert isinstance(fig, mfig.Figure)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_plot_b4_pc_trajectory_has_2d_line():
    """The figure should contain at least one 2-D path with > 1 segment."""
    from matplotlib.collections import LineCollection

    from v4msb_bench.analysis import plot_b4_pc_trajectory

    b4_out = _make_synthetic_b4_out(n_bin=10)
    fig = plot_b4_pc_trajectory(b4_out, method="pearson")
    ax = fig.axes[0]
    line_collections = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert line_collections, "expected at least one LineCollection on the axes"
    segs = line_collections[0].get_segments()
    assert len(segs) > 1, f"expected >1 trajectory segments, got {len(segs)}"
    # Each segment should be a (2, 2) array — start + end in 2-D PC space.
    assert segs[0].shape == (2, 2)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_plot_b4_pc_trajectory_method_param(tmp_path):
    """Both pearson and crossnobis paths return valid figures.

    For ``pearson`` we use the embedded RDM. For ``crossnobis`` we shim
    a fake derived artifact via ``_psth=None`` plus an embedded crossnobis
    payload — but the simpler robust path is to embed under both keys.
    """
    from v4msb_bench.analysis import plot_b4_pc_trajectory

    # pearson via embedded RDM.
    b4_out_p = _make_synthetic_b4_out()
    fig_p = plot_b4_pc_trajectory(b4_out_p, method="pearson")
    assert fig_p is not None

    # crossnobis: write a minimal derived artifact npz to tmp_path so the
    # loader's metadata validator passes, then point cache_path at tmp_path.
    n_bin, n_image = 10, 18
    n_pair = n_image * (n_image - 1) // 2
    rng = np.random.default_rng(1)
    rdm_triu_v4 = (rng.standard_normal((n_bin, n_pair)) * 0.1).astype(np.float32)
    bc = np.linspace(60.0, 245.0, n_bin)
    np.savez(
        tmp_path / "b4_crossnobis_rdm.npz",
        rdm_triu_v4=rdm_triu_v4,
        rdm_triu_msb=rdm_triu_v4,  # same content, fine for test
        bin_centers_ms=bc,
        n_image=n_image,
        _artifact_kind="derived",
        _source_pipeline="test",
        _raw_inputs_required="raster",
        _caveat="synthetic",
    )
    b4_out_c = {
        "axis_id": "b4",
        "area": "v4",
        "numerical_results": {"crossnobis": {"L_crossnobis": 50.0}},
        "_cache_path": str(tmp_path),
    }
    fig_c = plot_b4_pc_trajectory(b4_out_c, method="crossnobis")
    assert fig_c is not None

    import matplotlib.pyplot as plt

    plt.close(fig_p)
    plt.close(fig_c)
