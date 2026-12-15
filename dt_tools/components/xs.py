"""Cross sections that may depend on the model state.

A constant cross section is the exception, not the rule.  Absorption in a
resonance absorber broadens with fuel temperature, a macroscopic cross
section tracks fuel burnup and coolant density, and a spectrum-averaged one
moves with anything that shifts the spectrum.

A cross section is a :class:`~dt_tools.components.parameters.Parameter` that
must be non-negative -- everything about declaring dependencies and having
them reach the resolver lives there, and this module adds only the sign
constraint and the naming.  See that module for how the propagation works.

The non-negativity is not cosmetic: the implicit-Euler Bateman solve is
positivity preserving only because removal rates are non-negative, so a
negative cross section would quietly invalidate that guarantee rather than
merely being wrong.

Example:
    A cross section rising with burnup, and one Doppler-broadened by fuel
    temperature::

        Interpolated("burnup", [0.0, 10.0, 30.0], [1.0e-24, 1.4e-24, 1.9e-24])
        Function(lambda ctx: s0 * (t0 / ctx["fuel_temp"]) ** 0.5,
                 depends_on={"fuel_temp"})
"""

from __future__ import annotations

from abc import ABC
from typing import Union

from dt_tools.components import parameters
from dt_tools.components.parameters import Parameter

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = [
    "Constant",
    "CrossSection",
    "Function",
    "Interpolated",
    "as_cross_section",
]

# The classes here are deliberately thin: each is a concrete parameter plus
# the one sign constraint, so a small public surface is the design rather
# than a shortfall.
# pylint: disable=too-few-public-methods


class CrossSection(Parameter, ABC):
    """A :class:`~dt_tools.components.parameters.Parameter` that cannot be negative.

    Mix this in ahead of a concrete parameter class to get the sign
    constraint; the concrete classes below are exactly that.
    """

    def _check(
        self, value: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Reject a negative cross section.

        Applied at construction for a constant or a table, and on every
        evaluation for a callable, since only then is there a value to look
        at.

        Args:
            value: The cross section, scalar or vector.

        Returns:
            *value*, unchanged.

        Raises:
            ValueError: If any entry is negative.  Zero is allowed: a
                nuclide that does not absorb has a cross section of zero.
        """
        array = np.asarray(value, dtype=float)
        if np.any(array < 0.0):
            shown = array.tolist()
            where = "a negative value in" if array.ndim else "the negative value"
            raise ValueError(f"cross section must be >= 0; got {where} {shown}")
        return value


class Constant(parameters.Constant, CrossSection):
    """A cross section that does not depend on anything."""


class Interpolated(parameters.Interpolated, CrossSection):
    """Piecewise-linear lookup of a cross section against one context key."""


class Function(parameters.Function, CrossSection):
    """A cross section from an arbitrary callable with declared dependencies."""


CrossSectionLike = Union[float, "CrossSection"]


def as_cross_section(value: CrossSectionLike) -> CrossSection:
    """Coerce a number to a :class:`Constant`, passing objects through.

    Lets a chain be written with plain floats where nothing varies.

    Args:
        value: A number or a :class:`CrossSection`.

    Returns:
        A :class:`CrossSection`.

    Raises:
        TypeError: If *value* is neither.
    """
    if isinstance(value, CrossSection):
        return value
    if isinstance(value, (int, float, np.floating, np.integer)):
        return Constant(float(value))
    raise TypeError(
        f"expected a number or CrossSection, got {type(value).__name__}"
    )
