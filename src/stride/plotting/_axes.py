"""Where a single-panel figure is drawn: on the axes the caller gives, or on a new figure."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = ["figure_and_axes"]


def figure_and_axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes, bool]:
    """Return the figure and the axes to draw on.

    Args:
        ax: Axes given by the caller, or None.
        figsize: Size of the figure that is created when `ax` is None.

    Returns:
        Tuple of the figure, the axes, and whether the figure was created here. A function that
        draws into the axes of a caller leaves the layout and the title of the figure alone.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax, True
    return ax.get_figure(), ax, False
