"""An affine fixed point, where the answer and the rate are both known.

For ``g(x) = M x + b`` the fixed point is ``x* = (I - M)^-1 b``, plain
iteration contracts by the spectral radius of *M*, and Anderson on an
affine residual is a secant method -- so it terminates finitely once its
history spans the space.
"""

from __future__ import annotations

import numpy as np

from dt_tools.core.accelerate import Anderson

#: A genuine contraction: rho(M) = 0.7186.  Worth stating, because a matrix
#: that merely looks small can have a spectral radius above one --
#: [[0.9, 0.2], [0.1, 0.85]] does, at 1.0186 -- and then plain iteration
#: diverges while a test comparing the observed rate to rho(M) still
#: passes, since that identity holds either way.
MATRIX = np.array([[0.6, 0.2], [0.1, 0.55]])
OFFSET = np.array([1.0, -0.5])

#: The two affine legs of a coupled group: x = a y + c, y = b x + d.
GAIN_A, GAIN_B, SHIFT_C, SHIFT_D = 0.6, 0.5, 2.0, -1.0


def spectral_radius() -> float:
    """``rho(M)``, the exact rate of plain iteration."""
    return float(max(abs(np.linalg.eigvals(MATRIX))))


def fixed_point() -> np.ndarray:
    """``(I - M)^-1 b``."""
    return np.linalg.solve(np.eye(2) - MATRIX, OFFSET)


def apply(point) -> np.ndarray:
    """One application of ``g``."""
    return MATRIX @ np.asarray(point, dtype=float) + OFFSET


def picard_errors(iterations: int = 60) -> list[float]:
    """Distance to the fixed point after each plain iteration from zero."""
    star, point, errors = fixed_point(), np.zeros(2), []
    for _ in range(iterations):
        point = apply(point)
        errors.append(float(np.linalg.norm(point - star)))
    return errors


def anderson_errors(iterations: int = 8, depth: int = 2,
                    ridge: float | None = None) -> list[float]:
    """The same distances under Anderson acceleration.

    Args:
        iterations: How many iterates to take.
        depth: Anderson history depth.
        ridge: Regularisation, or None for the default.

    Returns:
        The error after each iterate.
    """
    anderson = (Anderson(depth=depth) if ridge is None
                else Anderson(depth=depth, ridge=ridge))
    star, point, errors = fixed_point(), [0.0, 0.0], []
    for _ in range(iterations):
        point = anderson.next(point, list(apply(point)))
        errors.append(float(np.linalg.norm(np.asarray(point) - star)))
    return errors


def loop_fixed_point() -> float:
    """``x* = (c + a d) / (1 - a b)`` for the two-leg loop."""
    return (SHIFT_C + GAIN_A * SHIFT_D) / (1.0 - GAIN_A * GAIN_B)


def sweep_errors(sweeps: int = 12) -> list[float]:
    """Distance to ``x*`` after each Gauss--Seidel sweep of the loop."""
    star, value, errors = loop_fixed_point(), 0.0, []
    for _ in range(sweeps):
        value = GAIN_A * (GAIN_B * value + SHIFT_D) + SHIFT_C
        errors.append(abs(value - star))
    return errors
