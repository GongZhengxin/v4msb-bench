"""Unit tests for v4msb_bench.analysis.plot_b7_raw_alignment.

Uses synthetic ``b7_out`` mocks so the tests are fast and don't require the
dev cache. The function contract is purely a function of ``topk_align_t`` +
optional ``model_id`` / ``area`` for the anchor line.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

_HAVE_MPL = importlib.util.find_spec("matplotlib") is not None
pytestmark = pytest.mark.skipif(not _HAVE_MPL, reason="matplotlib not installed")


def _make_synthetic_b7_out(
    *,
    model_id: str = "M4",
    area: str = "v4",
    n_bin: int = 60,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    # Make a smooth-ish bell curve of alignment over time.
    bc = np.arange(n_bin, dtype=np.float64) * 5.0 + 2.5
    centre = 120.0
    width = 60.0
    align = 0.4 * np.exp(-0.5 * ((bc - centre) / width) ** 2) + 0.05 * rng.standard_normal(n_bin)
    align = np.clip(align, 0.0, 1.0).astype(np.float64)
    rv = align * 0.9
    return {
        "axis_id": "b7",
        "area": area,
        "model_id": model_id,
        "numerical_results": {
            "rv_t": rv,
            "topk_align_t": align,
            "rv_peak_median": 0.5,
            "rv_late_median": 0.3,
            "topk_align_peak_median": float(np.median(align[(bc >= 80) & (bc <= 160)])),
            "topk_align_late_median": float(np.median(align[(bc >= 200) & (bc <= 250)])),
            "K_subspace": 10,
            "peak_ms": [80, 160],
            "late_ms": [200, 250],
        },
    }


def test_plot_b7_raw_alignment_returns_fig():
    import matplotlib.figure as mfig

    from v4msb_bench.analysis import plot_b7_raw_alignment

    b7_out = _make_synthetic_b7_out()
    fig = plot_b7_raw_alignment(b7_out)
    assert fig is not None
    assert isinstance(fig, mfig.Figure)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_plot_b7_anchor_line_visible_for_m4_v4():
    """show_anchor=True + M4 V4 -> a horizontal line at y=0.461 must exist."""
    import matplotlib.pyplot as plt

    from v4msb_bench.analysis import plot_b7_raw_alignment

    b7_out = _make_synthetic_b7_out(model_id="M4", area="v4")
    fig = plot_b7_raw_alignment(b7_out, show_anchor=True)
    ax = fig.axes[0]
    # axhline produces a Line2D with horizontal y-data == anchor.
    found = False
    for line in ax.get_lines():
        ydata = line.get_ydata()
        if len(ydata) >= 2 and np.allclose(ydata, ydata[0]) and np.isclose(ydata[0], 0.461):
            found = True
            break
    assert found, "expected horizontal line at y=0.461 for M4 V4 anchor"
    plt.close(fig)


def test_plot_b7_anchor_suppressed_for_other_pairs():
    """show_anchor=True but model is not M4 V4 -> anchor line absent."""
    import matplotlib.pyplot as plt

    from v4msb_bench.analysis import plot_b7_raw_alignment

    b7_out = _make_synthetic_b7_out(model_id="M1", area="v4")
    fig = plot_b7_raw_alignment(b7_out, show_anchor=True)
    ax = fig.axes[0]
    for line in ax.get_lines():
        ydata = line.get_ydata()
        if len(ydata) >= 2 and np.allclose(ydata, ydata[0]) and np.isclose(ydata[0], 0.461):
            pytest.fail("anchor line should not appear for non-M4 V4 inputs")
    plt.close(fig)
