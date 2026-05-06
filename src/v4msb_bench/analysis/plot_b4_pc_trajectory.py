"""B4 RDM trajectory in PC1 x PC2 space.

The trajectory is the per-bin upper-tri RDM vector (image-pair space) projected
onto its first two principal components via :class:`sklearn.decomposition.PCA`.
The PC plane carries no inherent biological meaning; it is a 2-D visual proxy
for the geometric path that the RDM traces through ``n_pair`` dimensions while
time progresses.

matplotlib + sklearn are imported lazily inside the function so the parent
``v4msb_bench.analysis`` package stays import-safe in headless / minimal
environments. Both raise an informative :class:`ImportError` if missing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - type-checking-only imports
    import matplotlib.axes
    import matplotlib.figure


def _resolve_per_bin_rdm(
    b4_out: dict[str, Any],
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rdm_triu, bin_centers_ms)`` for the requested method.

    Falls back to recomputing from PSTH (1-Pearson) or loading the crossnobis
    derived artifact if ``b4_out`` does not already carry the per-bin RDM.
    """
    nr = b4_out.get("numerical_results", {})
    area = b4_out.get("area")

    if method == "pearson":
        # Try inline RDM first.
        if "rdm_triu" in nr.get("pearson", {}):
            rdm = np.asarray(nr["pearson"]["rdm_triu"], dtype=np.float32)
            bc = np.asarray(nr["pearson"].get("bin_centers_ms"), dtype=np.float64)
            if bc.size == rdm.shape[0]:
                return rdm, bc
        # Recompute from PSTH (test-image slice, eval window).
        psth = b4_out.get("_psth")
        if psth is None:
            raise ValueError(
                "plot_b4_pc_trajectory(method='pearson'): b4_out lacks per-bin RDM "
                "and no '_psth' DataArray was attached. Pass `b4_out['_psth'] = psth` "
                "before calling, or include the rdm_triu in numerical_results."
            )
        from v4msb_bench.data.loader import load_test_split  # noqa: WPS433
        from v4msb_bench.evaluation._common import (  # noqa: WPS433
            compute_rdm_per_t_triu,
            psth_to_uic,
            time_window_mask,
        )

        cfg = b4_out.get("provenance", {}).get("config_snapshot", {}) or {}
        eval_win = tuple(cfg.get("eval_window_ms", [60, 250]))
        cache_path = b4_out.get("_cache_path")
        bc = np.asarray(psth["time_bin"].values, dtype=np.float64)
        psth_arr = psth_to_uic(psth)
        eval_mask = time_window_mask(bc, eval_win)
        split = load_test_split(cache_path)
        test_imgs = split["test_image_ids"]
        psth_imgs = np.asarray(psth["image"].values, dtype=np.int64)
        img_keep = np.isin(psth_imgs, test_imgs)
        psth_eval = psth_arr[:, img_keep, :][:, :, eval_mask]
        rdm = compute_rdm_per_t_triu(psth_eval)
        bc_eval = bc[eval_mask]
        return rdm, bc_eval

    if method == "crossnobis":
        from v4msb_bench.data.loader import load_b4_crossnobis_rdm  # noqa: WPS433

        cache_path = b4_out.get("_cache_path")
        if area is None:
            raise ValueError(
                "plot_b4_pc_trajectory(method='crossnobis'): b4_out['area'] is None."
            )
        payload = load_b4_crossnobis_rdm(cache_path, area=area)
        return (
            np.asarray(payload["rdm_triu"], dtype=np.float32),
            np.asarray(payload["bin_centers_ms"], dtype=np.float64),
        )

    raise ValueError(f"Unknown method={method!r}; expected 'pearson' or 'crossnobis'.")


def plot_b4_pc_trajectory(
    b4_out: dict[str, Any],
    *,
    method: str = "pearson",
    ax: "matplotlib.axes.Axes | None" = None,
    title: str | None = None,
) -> "matplotlib.figure.Figure":
    """Plot B4 RDM trajectory in PC1 x PC2 space.

    Parameters
    ----------
    b4_out : dict
        Output of :func:`v4msb_bench.evaluation.evaluate_b4`. To use
        ``method='pearson'`` when ``rdm_triu`` is not embedded, attach
        ``b4_out['_psth'] = psth_dataarray`` before calling.
    method : {"pearson", "crossnobis"}
        Which RDM trajectory to visualize.
    ax : matplotlib.axes.Axes | None
        Existing axes. If ``None``, a new figure is created.
    title : str | None
        Optional title. Defaults to ``"B4 RDM trajectory ({method}, area={area})"``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the trajectory.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError as exc:  # pragma: no cover - exercised by env-without-mpl tests
        raise ImportError(
            "plot_b4_pc_trajectory requires matplotlib. "
            "Install with `pip install matplotlib`."
        ) from exc
    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_b4_pc_trajectory requires scikit-learn. "
            "Install with `pip install scikit-learn`."
        ) from exc

    rdm_triu, bc = _resolve_per_bin_rdm(b4_out, method=method)
    if rdm_triu.shape[0] < 2:
        raise ValueError(
            f"plot_b4_pc_trajectory: need >= 2 time bins, got {rdm_triu.shape[0]}."
        )

    pca = PCA(n_components=2)
    coords = pca.fit_transform(rdm_triu)  # (n_bin, 2)
    n_bin = coords.shape[0]

    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
    else:
        fig = ax.figure

    # Time-coloured line via LineCollection (segments).
    points = coords.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(bc.min(), bc.max())
    lc = LineCollection(segments, cmap="viridis", norm=norm, linewidth=2.0)
    lc.set_array(bc[:-1])
    ax.add_collection(lc)

    # Scatter the bin points themselves so we can read individual times.
    ax.scatter(coords[:, 0], coords[:, 1], c=bc, cmap="viridis", s=18, zorder=3)

    # Pad axis limits.
    pad_x = 0.05 * (coords[:, 0].max() - coords[:, 0].min() + 1e-12)
    pad_y = 0.05 * (coords[:, 1].max() - coords[:, 1].min() + 1e-12)
    ax.set_xlim(coords[:, 0].min() - pad_x, coords[:, 0].max() + pad_x)
    ax.set_ylim(coords[:, 1].min() - pad_y, coords[:, 1].max() + pad_y)

    # Annotate first / last bin (keep simple labels for headless tests).
    ax.annotate(
        f"t={bc[0]:.0f}ms",
        xy=(coords[0, 0], coords[0, 1]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8,
        color="black",
    )
    ax.annotate(
        f"t={bc[-1]:.0f}ms",
        xy=(coords[-1, 0], coords[-1, 1]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8,
        color="black",
    )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    if title is None:
        area = b4_out.get("area", "?")
        title = f"B4 RDM trajectory ({method}, area={area}, n_bin={n_bin})"
    ax.set_title(title)

    cbar = fig.colorbar(lc, ax=ax, shrink=0.85)
    cbar.set_label("time bin (ms)")
    fig.tight_layout()
    return fig
