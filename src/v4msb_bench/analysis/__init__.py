"""Analysis utilities — plotting + cross-axis comparison wrappers.

Optional dependency: matplotlib. Import lazily so the core package
remains plot-free for headless use. Importing this sub-package does
NOT import matplotlib at module load time; matplotlib is required
only when a plotting function is actually called.
"""

from v4msb_bench.analysis.compare_metrics import (
    compare_metrics,
    plot_comparison_heatmap,
)
from v4msb_bench.analysis.plot_b4_pc_trajectory import plot_b4_pc_trajectory
from v4msb_bench.analysis.plot_b7_raw_alignment import plot_b7_raw_alignment

__all__ = [
    "plot_b4_pc_trajectory",
    "plot_b7_raw_alignment",
    "compare_metrics",
    "plot_comparison_heatmap",
]
