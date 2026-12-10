"""Draw the architecture diagram of the package: `docs/assets/architecture.png`.

The diagram names the subpackages, so it is drawn from this script and redrawn when the layout
of the package changes. Run from the repository root::

    python scripts/draw_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets" / "architecture.png"

INK = "#1f2933"
MUTED = "#52606d"
LINE = "#9aa5b1"
# One light fill and one darker edge per group of boxes.
NEUTRAL = ("#f5f7fa", "#9aa5b1")
DATA = ("#e3f2fd", "#1e88e5")
MODEL = ("#fff3e0", "#fb8c00")
EXPLANATION = ("#e8f5e9", "#43a047")

LAYERS = [
    (
        "Data layer",
        "how the data changed",
        DATA,
        [
            ("stride.stats", "tests and descriptive statistics"),
            ("stride.clustering", "changes of the clusters of a class"),
        ],
    ),
    (
        "Model layer",
        "when the model degrades",
        MODEL,
        [("stride.drift", "detectors on the error rate"), ("stride.models", "classifier wrappers")],
    ),
    (
        "Explanation layer",
        "where and why",
        EXPLANATION,
        [
            ("stride.boundary", "decision boundary maps"),
            ("stride.importance", "features that drive the drift"),
            ("stride.recurrence", "prototypes and recurring concepts"),
        ],
    ),
]
SHARED = "stride.base · stride.validation · stride.exceptions · stride.plotting · stride.common"

__all__ = ["draw", "main"]


def _box(ax: Axes, x: float, y: float, width: float, height: float, colors: tuple[str, str], line_width: float = 1.0) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=colors[0],
            edgecolor=colors[1],
            linewidth=line_width,
        )
    )


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=LINE, linewidth=1.2, shrinkA=0, shrinkB=0)
    )


def draw() -> Figure:
    """Draw the diagram.

    Returns:
        The Matplotlib figure. It is not shown and not saved.
    """
    fig, ax = plt.subplots(figsize=(11, 7.6))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 15.2)
    ax.axis("off")
    mono = {"family": "monospace", "fontweight": "bold", "color": INK}
    small = {"fontsize": 9, "color": MUTED}

    # The stream and its source.
    _box(ax, 5.0, 13.4, 12.0, 1.5, NEUTRAL)
    ax.text(11.0, 14.35, "stride.datasets", ha="center", va="center", fontsize=11, **mono)
    ax.text(11.0, 13.8, "stream generators with known drift, river datasets, CSV files", ha="center", va="center", **small)
    ax.text(11.25, 12.78, "a stream, or two windows of it", ha="left", va="center", fontsize=8.5, color=MUTED, style="italic")

    # The three layers.
    width, gap, left, top, bottom = 6.6, 0.6, 0.5, 12.1, 6.1
    for index, (title, question, colors, packages) in enumerate(LAYERS):
        x = left + index * (width + gap)
        _box(ax, x, bottom, width, top - bottom, colors, line_width=1.4)
        ax.text(x + width / 2, top - 0.55, title, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(x + width / 2, top - 1.1, question, ha="center", va="center", fontsize=9, color=MUTED, style="italic")
        slot = (top - 1.5 - bottom - 0.3) / 3
        for row, (name, role) in enumerate(packages):
            y = top - 1.5 - (row + 1) * slot + 0.12
            _box(ax, x + 0.4, y, width - 0.8, slot - 0.24, ("#ffffff", colors[1]))
            ax.text(x + 0.7, y + 0.78, name, ha="left", va="center", fontsize=9.5, **mono)
            ax.text(x + 0.7, y + 0.33, role, ha="left", va="center", fontsize=8.5, color=MUTED)
        _arrow(ax, (11.0 + (index - 1) * 3.4, 13.4), (x + width / 2, top + 0.03))
        _arrow(ax, (x + width / 2, bottom - 0.03), (11.0 + (index - 1) * 3.4, 5.2))

    # The result objects.
    _box(ax, 5.0, 3.7, 12.0, 1.5, NEUTRAL)
    ax.text(11.0, 4.65, "stride.results", ha="center", va="center", fontsize=11, **mono)
    ax.text(
        11.0,
        4.1,
        "DetectionResult  ·  DriftDescription  ·  Explanation (tables and figures)",
        ha="center",
        va="center",
        **small,
    )

    # The two ways to use the package.
    for x, name, role in ((5.0, "your code", "import stride"), (11.3, "stride.dashboard", "the command stride-dashboard")):
        _box(ax, x, 1.35, 5.7, 1.3, NEUTRAL)
        family = "monospace" if "." in name else None
        ax.text(x + 2.85, 2.22, name, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK, family=family)
        ax.text(x + 2.85, 1.72, role, ha="center", va="center", fontsize=9, color=MUTED, family="monospace")
        _arrow(ax, (x + 2.85, 3.7), (x + 2.85, 2.68))

    # What every method shares.
    ax.plot([0.5, 21.5], [0.95, 0.95], color=LINE, linewidth=0.8)
    ax.text(0.5, 0.45, "Shared by every method", ha="left", va="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(21.5, 0.45, SHARED, ha="right", va="center", fontsize=8, color=MUTED, family="monospace")
    return fig


def main() -> None:
    """Save the diagram."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    draw().savefig(OUTPUT, dpi=160, bbox_inches="tight", facecolor="white")
    print(OUTPUT.relative_to(ROOT))  # noqa: T201


if __name__ == "__main__":
    main()
