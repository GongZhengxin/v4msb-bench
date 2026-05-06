"""Unit tests for v4msb_bench.analysis.compare_metrics."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

_HAVE_PD = importlib.util.find_spec("pandas") is not None
_HAVE_MPL = importlib.util.find_spec("matplotlib") is not None
pytestmark = pytest.mark.skipif(not _HAVE_PD, reason="pandas not installed")


def _mock_results() -> dict:
    """Return a small ``{axis: {area: {model: numerical_results}}}`` payload."""
    return {
        "b1": {
            "v4": {
                "M1": {"numerical_results": {"metric_b_norm": {"median": 0.32}}},
                "M4": {"numerical_results": {"metric_b_norm": {"median": 0.41}}},
            },
            "msb": {
                "M1": {"numerical_results": {"metric_b_norm": {"median": 0.18}}},
                "M4": {"numerical_results": {"metric_b_norm": {"median": 0.27}}},
            },
        },
        "b2": {
            "v4": {
                "M1": {"numerical_results": {"d_floor_median": 0.55}},
                "M4": {"numerical_results": {"d_floor_median": 0.49}},
            },
        },
        "b3": {
            "v4": {
                "M1": {"numerical_results": {"neural": {"d_eff_eval_median": 61.0}}},
                "M4": {"numerical_results": {"neural": {"d_eff_eval_median": 61.0}}},
            },
        },
        "b5": {
            "v4": {
                "M1": {"numerical_results": {"neural": {"asymmetry_index": 0.12}}},
                "M4": {"numerical_results": {"neural": {"asymmetry_index": 0.18}}},
            },
        },
        "b7": {
            "v4": {
                "M1": {"numerical_results": {"topk_align_peak_median": 0.30}},
                "M4": {"numerical_results": {"topk_align_peak_median": 0.461}},
            },
        },
        "b4": {
            "v4": {
                "M1": {"numerical_results": {"pearson": {"L_pearson": 1500.0}}},
                "M4": {"numerical_results": {"pearson": {"L_pearson": 2793.86}}},
            },
        },
    }


def test_compare_metrics_dataframe_schema():
    from v4msb_bench.analysis import compare_metrics

    df = compare_metrics(_mock_results())
    assert list(df.columns) == ["axis", "area", "model", "value"]
    # Spot-check a known value.
    row = df[(df["axis"] == "b7") & (df["area"] == "v4") & (df["model"] == "M4")]
    assert len(row) == 1
    assert np.isclose(row["value"].iloc[0], 0.461)


def test_compare_metrics_default_metric_keys():
    """Default keys must cover the 5 main + 3 supplementary axes."""
    from v4msb_bench.analysis.compare_metrics import DEFAULT_METRIC_KEYS

    expected = {"b1", "b2", "b3", "b5", "b7", "b4", "b4b", "b6"}
    assert set(DEFAULT_METRIC_KEYS) == expected
    # All values are non-empty strings (dotted paths).
    for axis_id, dotted in DEFAULT_METRIC_KEYS.items():
        assert isinstance(dotted, str) and dotted, f"empty path for {axis_id}"


def test_compare_metrics_custom_metric_keys_override():
    from v4msb_bench.analysis import compare_metrics

    custom = {"b1": "metric_b_norm.mean"}  # not present in mock -> NaN
    df = compare_metrics(_mock_results(), metric_keys=custom)
    b1_rows = df[df["axis"] == "b1"]
    assert b1_rows["value"].isna().all()


def test_compare_metrics_missing_metric_returns_nan():
    """Axis with metric path not found in payload -> NaN row, not crash."""
    from v4msb_bench.analysis import compare_metrics

    payload = {
        "b1": {
            "v4": {
                "M1": {"numerical_results": {"unrelated": 1.0}},
            }
        }
    }
    df = compare_metrics(payload)
    assert len(df) == 1
    assert np.isnan(df["value"].iloc[0])


@pytest.mark.skipif(not _HAVE_MPL, reason="matplotlib not installed")
def test_plot_comparison_heatmap_returns_fig():
    import matplotlib.figure as mfig
    import matplotlib.pyplot as plt

    from v4msb_bench.analysis import compare_metrics, plot_comparison_heatmap

    df = compare_metrics(_mock_results())
    fig = plot_comparison_heatmap(df, area="v4")
    assert fig is not None
    assert isinstance(fig, mfig.Figure)
    plt.close(fig)
