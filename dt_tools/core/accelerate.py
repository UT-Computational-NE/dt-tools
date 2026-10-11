"""Accelerating a coupled group's fixed-point iteration.

A sweep is a map ``G``: it takes the group's exchanged keys and returns what
one pass makes of them.  Iterating ``x <- G(x)`` until it stops moving is
Picard iteration, and it converges at whatever rate the physics dictates --
slowly when the coupling is strong, and not at all when the map's linearised
spectral radius reaches one.

Anderson acceleration replaces the next iterate with a combination of the
last few, chosen to make the residual ``f = G(x) - x`` as small as the
history allows::

    gamma = argmin || f_k - dF gamma ||
    x_next = (x_k - dX gamma) + beta (f_k - dF gamma)

where ``dX`` and ``dF`` hold the differences between successive iterates and
residuals.  With ``beta = 1`` and no history it is exactly Picard; with a
depth of a few it typically converges several times faster, and it needs
nothing from the components -- no derivatives, no extra evaluations.  This is
the derivative-free relative of Newton, and the same object as GMRES applied
to the fixed-point residual.

What is accelerated
-------------------

Only what can be treated as a vector of numbers.  A key holding a number, a
sequence of them, or an array is packed into the iterate; a key holding
anything else -- a cross-section set, a flag -- is left at whatever the sweep
made of it, which is correct because it is recomputed from the rest.

Cost is ``O(m^2 n)`` per sweep for depth *m* and *n* accelerated values,
in plain Python.  That is nothing for the tens of values a feedback vector
usually holds, and worth measuring before accelerating a whole field.

No third-party dependency: the least-squares problem is ``m x m``, solved
through ridge-regularised normal equations, which is what makes the
regularisation worth having anyway.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: Plain fixed-point iteration.
PICARD = "none"
#: Anderson acceleration over a window of previous iterates.
ANDERSON = "anderson"
#: What ``Twin.acceleration`` accepts.
ACCELERATIONS = (PICARD, ANDERSON)

def pack(values: Mapping[str, Any]) -> tuple[list[float], list[tuple]]:
    """Flatten the numeric part of a set of keys into one vector.

    Args:
        values: Key to value.

    Returns:
        ``(vector, layout)``, where the layout records each packed key and
        how to restore it -- for an array its shape, and for a sequence the
        container to rebuild, so a key holding a tuple does not come back a
        list.  Keys that are not numbers, sequences of numbers or arrays
        are absent from both.
    """
    vector: list[float] = []
    layout: list[tuple] = []
    for key in sorted(values):
        value = values[key]
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            layout.append((key, "scalar", None, 1))
            vector.append(float(value))
            continue
        shape = getattr(value, "shape", None)
        # A numpy scalar has a shape of () and a numpy bool has one too.
        # Packing either would hand back a 0-d float array in its place,
        # changing the type of a key behind the model's back, so leave
        # them where a Python scalar and a Python bool are left.
        if shape == ():
            continue
        flat = value.ravel() if hasattr(value, "ravel") else value
        if shape is None and not isinstance(flat, Sequence):
            continue
        try:
            numbers = [float(item) for item in flat]
        except (TypeError, ValueError):
            continue
        if shape is None:
            container = tuple if isinstance(value, tuple) else list
            layout.append((key, "sequence", container, len(numbers)))
        else:
            layout.append((key, "array", tuple(shape), len(numbers)))
        vector.extend(numbers)
    return vector, layout


def unpack(vector: Sequence[float], layout: Sequence[tuple]) -> dict[str, Any]:
    """Rebuild the packed keys from a vector.

    Args:
        vector: Values in the order :func:`pack` produced.
        layout: The layout it returned.

    Returns:
        Key to value, shaped as it was packed.
    """
    values: dict[str, Any] = {}
    at = 0
    for key, kind, shape, size in layout:
        # For a sequence, *shape* is the container to rebuild rather than a
        # shape: restoring a tuple as a list would change the type of a key
        # behind the model's back, which is what the packing rules above
        # exist to prevent.
        chunk = list(vector[at:at + size])
        at += size
        if kind == "scalar":
            values[key] = chunk[0]
        elif kind == "sequence":
            values[key] = shape(chunk)
        else:
            # An array can only be here if numpy made it, so importing it
            # now cannot fail -- and importing dt_tools still does not.
            import numpy as np  # pylint: disable=import-outside-toplevel

            values[key] = np.asarray(chunk, dtype=float).reshape(shape)
    return values


class Anderson:
    """Anderson acceleration of a fixed-point iteration.

    Holds the window between sweeps, so one belongs to one solve: build it
    where the iteration starts and let it go when the iteration ends.

    Args:
        depth: How many previous residuals to combine.  Zero extrapolates
            from nothing, which is plain Picard with the relaxation
            applied; five is a common default.
        relaxation: The mixing factor on the residual.  One takes the full
            step; less damps it, which is the fix for a group that
            oscillates rather than converges.
        ridge: Tikhonov regularisation of the normal equations, relative to
            their trace.  Guards the window going linearly dependent, which
            it does as the iteration converges.
        restart: Throw the window away when the residual grows past this
            multiple of the smallest seen since the last restart, and take
            a plain step instead.  An extrapolation from a bad window is
            the way Anderson fails, and starting again costs one sweep.

    Raises:
        ValueError: If *depth* < 1, *relaxation* <= 0, *ridge* < 0, or
            *restart* <= 1.
    """

    def __init__(
        self,
        depth: int = 5,
        relaxation: float = 1.0,
        ridge: float = 1e-10,
        restart: float = 2.0,
    ) -> None:
        if depth < 0:
            raise ValueError(f"depth must be >= 0, got {depth}")
        if relaxation <= 0.0:
            raise ValueError(f"relaxation must be > 0, got {relaxation}")
        if ridge < 0.0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        if restart <= 1.0:
            raise ValueError(f"restart must be > 1, got {restart}")
        self.depth = int(depth)
        self.relaxation = float(relaxation)
        self.ridge = float(ridge)
        self.restart = float(restart)
        self._x: list[list[float]] = []
        self._f: list[list[float]] = []
        self._best = float("inf")
        #: How often the window has been thrown away.
        self.restarts = 0

    def reset(self) -> None:
        """Forget the window, keeping the settings.

        The window describes one fixed-point problem.  Reuse across two of
        them extrapolates from history that no longer applies.
        """
        self._x.clear()
        self._f.clear()
        self._best = float("inf")

    def next(self, x: Sequence[float], g: Sequence[float]) -> list[float]:
        """The iterate to sweep from next.

        Args:
            x: What the last sweep started from.
            g: What it produced -- ``G(x)``.

        Returns:
            The next iterate.  The plain step when there is no history to
            extrapolate from, or when the window has just been discarded.
        """
        residual = [gi - xi for xi, gi in zip(x, g)]
        picard = [xi + self.relaxation * fi for xi, fi in zip(x, residual)]

        size = _norm(residual)
        if size > self.restart * self._best:
            self._x.clear()
            self._f.clear()
            self.restarts += 1
            # The old minimum described the window just discarded. Keeping
            # it would restart every sweep whose residual is above it,
            # which is Picard with extra steps.
            self._best = size
        else:
            self._best = min(self._best, size)

        self._x.append(list(x))
        self._f.append(residual)
        # depth m combines m residual *differences*, so m + 1 iterates.
        while len(self._x) > self.depth + 1:
            self._x.pop(0)
            self._f.pop(0)

        if len(self._x) < 2:
            return picard

        d_x = [
            [b - a for a, b in zip(self._x[i], self._x[i + 1])]
            for i in range(len(self._x) - 1)
        ]
        d_f = [
            [b - a for a, b in zip(self._f[i], self._f[i + 1])]
            for i in range(len(self._f) - 1)
        ]
        gamma = _solve_least_squares(d_f, residual, self.ridge)
        if gamma is None:
            return picard

        step = list(picard)
        for weight, dx_row, df_row in zip(gamma, d_x, d_f):
            for index, (dx, df) in enumerate(zip(dx_row, df_row)):
                step[index] -= weight * (dx + self.relaxation * df)
        return step


def _norm(vector: Sequence[float]) -> float:
    """Euclidean norm, without importing anything to get it."""
    return sum(value * value for value in vector) ** 0.5


def _solve_least_squares(
    columns: Sequence[Sequence[float]],
    rhs: Sequence[float],
    ridge: float,
) -> list[float] | None:
    """Least-squares fit of *rhs* by the *columns*, ridge-regularised.

    Solves ``(A'A + ridge * tr(A'A)/m * I) gamma = A' rhs`` by Gaussian
    elimination.  The system is ``m x m`` for a depth of *m*, so its size is
    a handful whatever the model is, and the regularisation is what keeps it
    solvable as the window goes linearly dependent near convergence.

    Args:
        columns: The basis, one vector per column.
        rhs: The vector to fit.
        ridge: Regularisation, relative to the normal matrix's trace.

    Returns:
        The coefficients, or None if the system is singular even so.
    """
    size = len(columns)
    normal = [
        [sum(a * b for a, b in zip(columns[i], columns[j])) for j in range(size)]
        for i in range(size)
    ]
    projected = [sum(a * b for a, b in zip(columns[i], rhs)) for i in range(size)]

    trace = sum(normal[i][i] for i in range(size))
    if trace <= 0.0:
        return None
    shift = ridge * trace / size
    for i in range(size):
        normal[i][i] += shift

    # Gaussian elimination with partial pivoting; size is the depth, so
    # this is a few rows however large the model is.
    for column in range(size):
        pivot = max(
            range(column, size),
            # Bound as a default: the loop variable would otherwise be read
            # when the lambda runs, not when it is made.
            key=lambda row, at=column: abs(normal[row][at]),
        )
        if abs(normal[pivot][column]) < 1e-300:
            return None
        normal[column], normal[pivot] = normal[pivot], normal[column]
        projected[column], projected[pivot] = (
            projected[pivot], projected[column],
        )
        for row in range(column + 1, size):
            factor = normal[row][column] / normal[column][column]
            if factor == 0.0:
                continue
            for j in range(column, size):
                normal[row][j] -= factor * normal[column][j]
            projected[row] -= factor * projected[column]

    gamma = [0.0] * size
    for row in reversed(range(size)):
        total = projected[row] - sum(
            normal[row][j] * gamma[j] for j in range(row + 1, size)
        )
        gamma[row] = total / normal[row][row]
    return gamma


class Accelerator:
    """Anderson over a set of named values.

    Packs what can be treated as numbers, extrapolates, and puts it back
    under the same names and shapes.  Anything else is absent from the
    result and keeps whatever the sweep made of it, which is right: it is
    recomputed from the values that were accelerated.

    One belongs to one solve.  The window is meaningless across two of them,
    and it is discarded if the shapes change underneath it.

    Args:
        depth: Residual differences to combine.  Zero is plain Picard.
        relaxation: Mixing factor on the residual.
        ridge: Regularisation of the least-squares problem.
        restart: Residual growth that throws the window away.
    """

    def __init__(
        self,
        depth: int = 5,
        relaxation: float = 1.0,
        ridge: float = 1e-10,
        restart: float = 2.0,
    ) -> None:
        self._settings = (depth, relaxation, ridge, restart)
        self._layout: list[tuple] | None = None
        self._inner = Anderson(*self._settings)

    @property
    def restarts(self) -> int:
        """How often the window has been thrown away."""
        return self._inner.restarts

    def _fresh(self) -> None:
        """Start again, forgetting the window."""
        self._layout = None
        self._inner.reset()

    def next(
        self, old: Mapping[str, Any], new: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The values to sweep from next.

        Args:
            old: What the last sweep started from.
            new: What it produced.

        Returns:
            The accelerated values, by key.  Empty when there is nothing
            numeric to accelerate, or when the layout has just changed --
            in which case the sweep's own values stand.
        """
        old_vector, old_layout = pack(old)
        new_vector, new_layout = pack(new)
        if not new_layout or old_layout != new_layout:
            self._fresh()
            return {}
        if self._layout is not None and self._layout != new_layout:
            self._fresh()
        self._layout = new_layout
        return unpack(self._inner.next(old_vector, new_vector), new_layout)
