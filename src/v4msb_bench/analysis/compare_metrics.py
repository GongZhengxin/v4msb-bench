"""Cross-axis comparison utilities.

Aggregates the scalar headline metric of each axis across a (model, area, axis)
grid into a tidy :class:`pandas.DataFrame` and provides a heatmap visualizer.

pandas is a hard dependency; matplotlib is imported lazily for the heatmap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import matplotlib.axes
    import matplotlib.figure
    import pandas as pd


# Default scalar key per axis (dotted path into ``numerical_results``).
DEFAULT_METRIC_KEYS: dict[str, str] = {
    # Main axes (5)
    "b1": "metric_b_norm.median",
    "b2": "d_floor_median",
    "b3": "neural.d_eff_eval_median",
    "b5": "neural.asymmetry_index",
    "b7": "topk_align_peak_median",
    # Supplementary axes (3)
    "b4": "pearson.L_pearson",
    "b4b": "best_layer_jaccard_median",
    "b6": "rrr_cluster_separation_median",
}


def _resolve_dotted(d: dict[str, Any], dotted: str) -> Any:
    """Walk a dotted path through nested dicts; return None if any segment is missing."""
    cur: Any = d
    for seg in dotted.split("."):
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            return None
    return cur


def compare_metrics(
    results: dict[str, dict],
    *,
    metric_keys: dict[str, str] | None = None,
) -> "pd.DataFrame":
    """Aggregate scalar metrics across (model, area, axis) into a tidy DataFrame.

    Parameters
    ----------
    results : dict
        Nested dict ``{axis_id: {area: {model: numerical_results_or_full_out}}}``.
        Each leaf may be either the full ``evaluate_b*`` output (in which case
        we look inside ``numerical_results``) or the ``numerical_results`` dict
        directly.
    metric_keys : dict[str, str] | None
        Mapping ``{axis_id: dotted_path}`` selecting which scalar to extract.
        Defaults to :data:`DEFAULT_METRIC_KEYS`.

    Returns
    -------
    pandas.DataFrame
        Columns ``["axis", "area", "model", "value"]``. Rows where the metric
        is missing carry ``NaN`` in ``value`` (rather than being dropped) so
        the (axis, area, model) coverage is auditable.
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "compare_metrics requires pandas. Install with `pip install pandas`."
        ) from exc

    keys = dict(DEFAULT_METRIC_KEYS)
    if metric_keys:
        keys.update(metric_keys)

    rows: list[dict[str, Any]] = []
    for axis_id, area_dict in results.items():
        if not isinstance(area_dict, dict):
            continue
        dotted = keys.get(axis_id)
        for area, model_dict in area_dict.items():
            if not isinstance(model_dict, dict):
                continue
            for model, payload in model_dict.items():
                if isinstance(payload, dict):
                    nr = payload.get("numerical_results", payload)
                else:
                    nr = {}
                value = _resolve_dotted(nr, dotted) if dotted else None
                try:
                    fval = float(value) if value is not None else float("nan")
                except (TypeError, ValueError):
                    fval = float("nan")
                rows.append(
                    {
                        "axis": axis_id,
                        "area": area,
                        "model": model,
                        "value": fval,
                    }
                )
    return pd.DataFrame(rows, columns=["axis", "area", "model", "value"])


def plot_comparison_heatmap(
    df: "pd.DataFrame",
    *,
    ax: "matplotlib.axes.Axes | None" = None,
    area: str | None = None,
    title: str | None = None,
) -> "matplotlib.figure.Figure":
    """Heatmap of metric values across (model, axis).

    Parameters
    ----------
    df : pandas.DataFrame
        Output of :func:`compare_metrics`.
    ax : matplotlib.axes.Axes | None
    area : str | None
        If given, restrict to that area; otherwise use the first area present
        (alphabetical for determinism).
    title : str | None

    Returns
    -------
    matplotlib.figure.Figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_comparison_heatmap requires matplotlib. "
            "Install with `pip install matplotlib`."
        ) from exc
    try:
        import pandas as pd  # noqa: F401  (already used by df arg)
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_comparison_heatmap requires pandas."
        ) from exc

    if df.empty:
        raise ValueError("plot_comparison_heatmap: input DataFrame is empty.")

    if area is None:
        areas = sorted(df["area"].dropna().unique())
        if not areas:
            raise ValueError("plot_comparison_heatmap: no areas found in df.")
        area = areas[0]

    sub = df[df["area"] == area]
    if sub.empty:
        raise ValueError(f"plot_comparison_heatmap: no rows for area={area!r}.")

    pivot = sub.pivot_table(
        index="model", columns="axis", values="value", aggfunc="first"
    )
    pivot = pivot.sort_index().sort_index(axis=1)

    if ax is None:
        fig, ax = plt.subplots(figsize=(0.8 * pivot.shape[1] + 2.0, 0.5 * pivot.shape[0] + 1.5))
    else:
        fig = ax.figure

    arr = pivot.to_numpy(dtype=np.float64)
    im = ax.imshow(arr, aspect="auto", cmap="viridis")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(list(pivot.columns), rotation=45, ha="right")
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(list(pivot.index))

    # Annotate cells with values.
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = arr[i, j]
            txt = "—" if not np.isfinite(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", color="white", fontsize=8)

    if title is None:
        title = f"Cross-axis comparison (area={area})"
    ax.set_title(title)
    ax.set_xlabel("axis")
    ax.set_ylabel("model")
    fig.colorbar(im, ax=ax, shrink=0.85, label="value")
    fig.tight_layout()
    return fig
