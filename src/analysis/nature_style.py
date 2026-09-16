"""Nature-submission figure style helpers.

Follows the supervisor's figure spec (实施方案 10.2 / 思想讨论 §11):
  * Arial / Helvetica, 6-8 pt
  * single column 89 mm, double column 180 mm
  * vector output (PDF) + 300 dpi PNG preview
  * bold lowercase panel labels (a, b, c) at top-left
  * colour-blind friendly blue/red palette, black-white separable
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM_PER_INCH = 25.4
SINGLE_COL = 89 / MM_PER_INCH
ONE_POINT_FIVE_COL = 140 / MM_PER_INCH
DOUBLE_COL = 180 / MM_PER_INCH

ALERT_COLOR = "#2E86AB"  # blue (spec)
FATIGUE_COLOR = "#A23B72"  # red/magenta (spec)
NEUTRAL_DARK = "#1A1A1A"

_FONT_STACK = ["Arial", "Helvetica", "DejaVu Sans"]


def set_nature_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": _FONT_STACK,
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.0,
            "lines.markersize": 3.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,  # editable text in vector output
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def add_panel_label(ax, label: str, dx: float = -0.14, dy: float = 1.06) -> None:
    ax.text(
        dx,
        dy,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def save_fig(fig: plt.Figure, stem: Path) -> list[Path]:
    """Save as vector PDF (submission) and 300-dpi PNG (quick view)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    fig.savefig(outputs[0])
    fig.savefig(outputs[1], dpi=300)
    plt.close(fig)
    return outputs
