"""B7 raw top-K alignment trajectory.

Visualises the per-bin top-K subspace alignment ``topk_align_t`` so reviewers
can see the temporal profile of population-covariance alignment between model
and neural activity (rather than just the peak / late window medians).

matplotlib is imported lazily — see module docstring.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import matplotlib.axes
    import matplotlib.figure


# Paper anchor for M4 V4 (sprint v18.3 freeze).
_M4_V4_ANCHOR_TOPK_ALIGN_PEAK: float = 0.461


def _is_m4_v4(b7_out: dict[str, Any]) -> bool:
    """Heuristic: input describes M4 V4."""
    model_id = (b7_out.get("model_id") or "").upper()
    area = (b7_out.get("area") or "").lower()
    return model_id == "M4" and area == "v4"


def plot_b7_raw_alignment(
    b7_out: dict[str, Any],
    *,
    ax: "matplotlib.axes.Axes | None" = None,
    show_anchor: bool = True,
    title: str | None = None,
) -> "matplotlib.figure.Figure":
    """Plot per-bin top-K alignment over time.

    Parameters
    ----------
    b7_out : dict
        Output of :func:`v4msb_bench.evaluation.evaluate_b7`. Required keys
        in ``numerical_results``: ``topk_align_t`` (n_bin,), ``peak_ms``,
        ``late_ms``. ``bin_centers_ms`` may be supplied via ``b7_out['_bc']``;
        otherwise the canonical 5 ms grid is used.
    ax : matplotlib.axes.Axes | None
        Existing axes; new figure created if ``None``.
    show_anchor : bool
        If ``True`` and ``b7_out`` describes M4 V4, draw a dashed horizontal
        line at ``y=0.461`` (paper anchor for ``topk_align_peak``).
    title : str | None
        Optional title. Defaults to ``"B7 top-K alignment ({model} {area})"``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_b7_raw_alignment requires matplotlib. "
            "Install with `pip install matplotlib`."
        ) from exc

    nr = b7_out.get("numerical_results", {})
    if "topk_align_t" not in nr:
        raise ValueError(
            "plot_b7_raw_alignment: b7_out['numerical_results'] missing 'topk_align_t'."
        )
    align = np.asarray(nr["topk_align_t"], dtype=np.float64)
    n_bin = align.size

    bc = b7_out.get("_bc")
    if bc is None:
        # Canonical 5 ms grid from data loader.
        from v4msb_bench.data.loader import DEFAULT_BIN_CENTERS_MS  # noqa: WPS433

        if n_bin == DEFAULT_BIN_CENTERS_MS.size:
            bc = np.asarray(DEFAULT_BIN_CENTERS_MS, dtype=np.float64)
        else:
            # Fallback: 5 ms grid starting at 2.5 ms.
            bc = np.arange(n_bin, dtype=np.float64) * 5.0 + 2.5
    else:
        bc = np.asarray(bc, dtype=np.float64)
    if bc.size != n_bin:
        raise ValueError(
            f"plot_b7_raw_alignment: bin_centers length {bc.size} != align length {n_bin}."
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 3.5))
    else:
        fig = ax.figure

    ax.plot(bc, align, color="#1f77b4", linewidth=1.8, label="top-K alignment")

    # Highlight peak window if provided.
    peak_ms = nr.get("peak_ms")
    late_ms = nr.get("late_ms")
    if peak_ms is not None:
        ax.axvspan(peak_ms[0], peak_ms[1], color="#1f77b4", alpha=0.10, label=f"peak {peak_ms}")
    if late_ms is not None:
        ax.axvspan(late_ms[0], late_ms[1], color="#7f7f7f", alpha=0.10, label=f"late {late_ms}")

    # Mark argmax with a vertical dashed line.
    peak_idx = int(np.argmax(align))
    ax.axvline(
        bc[peak_idx],
        color="#d62728",
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label=f"argmax @ {bc[peak_idx]:.0f}ms",
    )

    if show_anchor and _is_m4_v4(b7_out):
        ax.axhline(
            _M4_V4_ANCHOR_TOPK_ALIGN_PEAK,
            color="#2ca02c",
            linestyle=":",
            linewidth=1.2,
            label=f"paper anchor {_M4_V4_ANCHOR_TOPK_ALIGN_PEAK:.3f}",
        )

    ax.set_xlabel("time bin (ms)")
    ax.set_ylabel("top-K subspace alignment")
    ax.set_ylim(0.0, max(1.0, float(align.max()) * 1.05))
    if title is None:
        model_id = b7_out.get("model_id") or "?"
        area = b7_out.get("area") or "?"
        title = f"B7 top-K alignment ({model_id} {area}, K={nr.get('K_subspace', '?')})"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig
