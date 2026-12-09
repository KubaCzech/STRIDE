"""Text for class labels in figures and tables."""

from typing import Any

import numpy as np

__all__ = ["format_class_label"]


def format_class_label(label: Any) -> str:
    """Return a class label as text for a figure or a table.

    Labels often arrive as floats after a round trip through NumPy or pandas; a class `1.0` is
    written `1`.

    Args:
        label: Class label of any type.

    Returns:
        Whole numbers without decimals; booleans and everything else as `str(label)`.
    """
    if isinstance(label, (bool, np.bool_)):
        return str(label)
    if isinstance(label, (int, float, np.integer, np.floating)) and float(label).is_integer():
        return str(int(label))
    return str(label)
