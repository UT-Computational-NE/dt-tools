"""Cross sections that may depend on the model state.

A constant cross section is the exception, not the rule.  Absorption in a
resonance absorber broadens with fuel temperature, a macroscopic cross
section tracks fuel burnup and coolant density, and a spectrum-averaged one
moves with anything that shifts the spectrum.

The difficulty is not evaluating such a cross section -- any callable does
that -- but *knowing what it reads*.  A component must declare its context
keys up front so the resolver can check they are produced, and a cross
section buried inside a decay chain is three levels below the component
that has to make that declaration.

So a :class:`CrossSection` declares its dependencies alongside its value.
:class:`~dt_tools.components.bateman.DecayChain` unions them, and
:class:`~dt_tools.components.bateman.ChainBatemanComponent` folds that union
into ``finalizes_from``.  Declaring a temperature-dependent cross section is
therefore all it takes -- the key reaches the resolver on its own, and a
model that forgot to provide it fails at resolve time rather than reading a
stale value.

Example:
    A cross section rising with burnup, and one Doppler-broadened by fuel
    temperature::

        Interpolated("burnup", [0.0, 10.0, 30.0], [1.0e-24, 1.4e-24, 1.9e-24])
        Function(lambda ctx: s0 * (t0 / ctx["fuel_temp"]) ** 0.5,
                 depends_on={"fuel_temp"})
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        "pip install dt_tools[physics]"
    ) from exc

__all__ = [
    "Constant",
    "CrossSection",
    "Function",
    "Interpolated",
    "as_cross_section",
]


class CrossSection(ABC):
    """A cross section evaluated against the model state.

    Subclasses provide :meth:`__call__` and, if they read anything,
    :attr:`depends_on`.
    """

    @property
    def depends_on(self) -> frozenset[str]:
        """Context keys this cross section reads.

        Returns:
            The keys, empty for a constant.  Whatever is listed here is
            added to the owning component's ``finalizes_from``, so it is
            checked by the resolver.
        """
        return frozenset()

    @abstractmethod
    def __call__(self, ctx: Mapping[str, Any]) -> float:
        """Evaluate against *ctx*.

        Args:
            ctx: The model state.  Guaranteed to contain :attr:`depends_on`.

        Returns:
            The cross section, in whatever units make ``sigma * flux`` a
            rate in 1/s.
        """
        ...


class Constant(CrossSection):
    """A cross section that does not depend on anything.

    Args:
        value: The cross section.  Must be non-negative, since a negative
            one would break the positivity guarantee of the Bateman solve.

    Raises:
        ValueError: If *value* is negative.
    """

    def __init__(self, value: float) -> None:
        value = float(value)
        if value < 0.0:
            raise ValueError(f"cross section must be >= 0, got {value}")
        self.value = value

    def __call__(self, ctx: Mapping[str, Any]) -> float:
        """Return the constant, ignoring *ctx*."""
        return self.value

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"Constant({self.value!r})"


class Interpolated(CrossSection):
    """Piecewise-linear lookup against one context key.

    The usual way tabulated data enters a model: a cross section against
    burnup, fuel temperature or coolant density.

    Outside the tabulated range the end value is held rather than
    extrapolated, which is the safe choice for physical data -- linear
    extrapolation of a cross section can reach zero or go negative.  Holding
    is still an approximation the model may not have intended, so pass
    ``strict=True`` to raise instead.

    Args:
        key: Context key to look up.
        points: Abscissae, strictly increasing.
        values: Cross sections at *points*, non-negative.
        strict: Raise if the lookup falls outside *points*, rather than
            holding the end value.

    Raises:
        ValueError: If the table is empty, mismatched in length, not
            strictly increasing, or contains a negative value.
    """

    def __init__(
        self,
        key: str,
        points: Sequence[float],
        values: Sequence[float],
        *,
        strict: bool = False,
    ) -> None:
        self.key = key
        self.points = np.asarray(points, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.strict = strict

        if self.points.size == 0:
            raise ValueError(f"{key!r}: interpolation table is empty")
        if self.points.shape != self.values.shape:
            raise ValueError(
                f"{key!r}: table has {self.points.size} points but "
                f"{self.values.size} values"
            )
        if np.any(np.diff(self.points) <= 0):
            raise ValueError(
                f"{key!r}: interpolation points must be strictly increasing, "
                f"got {self.points.tolist()}"
            )
        if np.any(self.values < 0):
            raise ValueError(
                f"{key!r}: cross sections must be >= 0, got "
                f"{self.values.tolist()}"
            )

    @property
    def depends_on(self) -> frozenset[str]:
        """The single key this table is indexed on."""
        return frozenset({self.key})

    def __call__(self, ctx: Mapping[str, Any]) -> float:
        """Interpolate at ``ctx[self.key]``.

        Raises:
            ValueError: If ``strict`` and the value is out of range.
        """
        x = float(ctx[self.key])
        in_range = self.points[0] <= x <= self.points[-1]
        if self.strict and not in_range:
            raise ValueError(
                f"{self.key}={x} is outside the tabulated range "
                f"[{self.points[0]}, {self.points[-1]}]"
            )
        return float(np.interp(x, self.points, self.values))

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"Interpolated({self.key!r}, {self.points.size} points, "
            f"[{self.points[0]}, {self.points[-1]}])"
        )


class Function(CrossSection):
    """An arbitrary callable with declared dependencies.

    The escape hatch, for a correlation that is not a table -- Doppler
    broadening, a density scaling, a fit.

    The dependencies cannot be inferred from a callable, so they must be
    given.  Understating them is the one way to defeat the resolver's
    checking: the key would be read at evaluation time without ever having
    been validated.

    Args:
        func: Called with the context, returning the cross section.
        depends_on: Context keys *func* reads.

    Raises:
        TypeError: If *func* is not callable.
    """

    def __init__(
        self,
        func: Callable[[Mapping[str, Any]], float],
        depends_on: Iterable[str] = (),
    ) -> None:
        if not callable(func):
            raise TypeError(f"func must be callable, got {type(func).__name__}")
        self.func = func
        self._depends_on = frozenset(depends_on)

    @property
    def depends_on(self) -> frozenset[str]:
        """The declared keys."""
        return self._depends_on

    def __call__(self, ctx: Mapping[str, Any]) -> float:
        """Evaluate *func* against *ctx*.

        Raises:
            ValueError: If the result is negative, which would break the
                positivity guarantee of the Bateman solve.
        """
        value = float(self.func(ctx))
        if value < 0.0:
            raise ValueError(
                f"cross section evaluated to {value}, which is negative; "
                f"depends_on={sorted(self._depends_on)}"
            )
        return value

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"Function(depends_on={sorted(self._depends_on)!r})"


def as_cross_section(value: float | CrossSection) -> CrossSection:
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
