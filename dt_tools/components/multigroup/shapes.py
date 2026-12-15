"""Shape coercion for evaluated group constants.

A parameter's width is only known once it has been evaluated, so every
quantity is checked against the group count on the way in. These carry the
error messages that name the offending quantity.
"""

from __future__ import annotations

from typing import Any

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


def _vector(name: str, value: Any, groups: int) -> np.ndarray:
    """Coerce to a G-vector, requiring the exact width.

    Args:
        name: For the error message.
        value: The evaluated parameter.
        groups: Expected width.

    Returns:
        A one-dimensional array of length *groups*.

    Raises:
        ValueError: If the shape is wrong.
    """
    array = np.atleast_1d(np.asarray(value, dtype=float))
    if array.ndim != 1 or array.size != groups:
        raise ValueError(
            f"{name} must be {groups} values, one per group, got shape "
            f"{np.shape(value)}"
        )
    return array


def _broadcast(name: str, value: Any, groups: int) -> np.ndarray:
    """Coerce to a G-vector, accepting a single value for every group.

    Used for the geometry of leakage.  A buckling is one number for the whole
    core, and a diffusion coefficient is often quoted the same way, so
    spreading a scalar across the groups is correct rather than a guess --
    which is why the cross sections themselves do not get this treatment.

    Args:
        name: For the error message.
        value: The evaluated parameter.
        groups: Width to broadcast to.

    Returns:
        A one-dimensional array of length *groups*.

    Raises:
        ValueError: If the shape is neither scalar nor *groups* wide.
    """
    array = np.atleast_1d(np.asarray(value, dtype=float))
    if array.ndim == 1 and array.size == 1:
        return np.full(groups, float(array[0]))
    return _vector(name, array, groups)


def _matrix(name: str, value: Any, groups: int) -> np.ndarray:
    """Coerce to a ``(G, G)`` matrix.

    Args:
        name: For the error message.
        value: The evaluated parameter.
        groups: Expected size on both axes.

    Returns:
        A ``(groups, groups)`` array.

    Raises:
        ValueError: If the shape is wrong.
    """
    array = np.asarray(value, dtype=float)
    if array.shape != (groups, groups):
        raise ValueError(
            f"{name} must be {groups} x {groups}, got shape {array.shape}"
        )
    return array
