"""Plotting primitives shared by the experiment modules.

Two output contracts are fixed and must not drift, because figures are compared
by raster hash in ``tools/golden_regression.py``:

* the 95 % confidence ellipse patch (``draw_ellipse``) — face/edge colour, alpha
  0.18, linewidth 1.1, centroid marker ``o`` size 4 at zorder 5, no legend entry;
* ``save_figure`` — always writes PNG **and** PDF next to each other, so the
  repo keeps both the raster and the vector version for the manuscript.

Matplotlib is imported lazily: the analysis modules must stay importable (and
testable) on a machine without a display or without matplotlib installed.
"""

from __future__ import annotations

from pathlib import Path


def draw_ellipse(ax, ell: dict | None, color: str, label: str | None = None,
                 alpha_fill: float = 0.18) -> None:
    """Draw one 95 % data ellipse + its centroid, or nothing when ``ell`` is None.

    ``ell`` is the dict produced by ``stats_tests.confidence_ellipse_params``
    (``mu`` / ``width`` / ``height`` / ``angle``); ``label=None`` keeps the patch
    out of the legend, which is the convention of the separability panels.
    """
    if not ell:
        return
    from matplotlib import patches

    ax.add_patch(patches.Ellipse(
        xy=(ell["mu"][0], ell["mu"][1]),
        width=ell["width"],
        height=ell["height"],
        angle=ell["angle"],
        facecolor=color,
        edgecolor=color,
        alpha=alpha_fill,
        linewidth=1.1,
        label=label,
    ))
    ax.plot(ell["mu"][0], ell["mu"][1], marker="o", color=color, markersize=4, zorder=5)


def save_figure(fig, path: str | Path, *, close: bool = True) -> list[Path]:
    """Save ``fig`` as ``<path>.png`` and ``<path>.pdf``; returns the written paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in (".png", ".pdf"):
        target = path.with_suffix(suffix)
        fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
        written.append(target)
    if close:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return written
