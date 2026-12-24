"""Temperature-dependent material properties.

A property may be given as a number, a sequence of polynomial coefficients
in ascending powers of temperature, or any callable of temperature.
:func:`as_property` coerces all three, so a model rarely names these classes
directly.

Implementations take an array of temperatures and return an array of the same
shape, because the solver evaluates a whole profile at once.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import ClassVar, Union

from dt_tools.core.checkpoint import Checkpointable, _Fixed

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = [
    "Function",
    "Polynomial",
    "Property",
    "PropertyLike",
    "Tabulated",
    "as_property",
]


# A callable protocol: __call__ is the entire interface, by design.
class Property(Checkpointable, ABC):  # pylint: disable=too-few-public-methods
    """A material property evaluated at a temperature.

    Implementations must accept an array of temperatures and return an array
    of the same shape, because the solver evaluates a whole profile at once.

    A property is fixed once built: a pin finds its property band from it
    when the pin is built, so a new value would not reach the band.  Its
    attributes can't be reassigned, and its arrays are read-only copies,
    in a copy or an unpickled property too.  Build a new property instead.
    """

    #: The attributes holding read-only arrays, made read-only again in a
    #: copy or an unpickled property, which would otherwise be writable.
    _read_only: ClassVar[tuple[str, ...]] = ()

    def __setstate__(self, state: dict) -> None:
        """Restore a copy or a pickle, with its arrays read-only again."""
        self.__dict__.update(state)
        for attribute in self._read_only:
            getattr(self, attribute).setflags(write=False)

    @abstractmethod
    def __call__(self, temperature: np.ndarray) -> np.ndarray:
        """Evaluate at *temperature*, in kelvin.

        Args:
            temperature: Scalar or array of temperatures, K.

        Returns:
            The property, broadcast to the shape of *temperature*.
        """
        ...


class Polynomial(Property):
    """A polynomial in temperature, coefficients in ascending powers.

    ``Polynomial([a, b, c])`` is ``a + b*T + c*T**2``.  Most published
    conductivity and heat-capacity correlations are in this form.

    Args:
        coefficients: Coefficients from the constant term upward.

    Raises:
        ValueError: If no coefficients are given.
    """

    coefficients = _Fixed("Coefficients from the constant term upward.")
    _read_only = ("_coefficients",)

    def __init__(self, coefficients: Sequence[float]) -> None:
        self._coefficients = _frozen(coefficients)
        if self.coefficients.size == 0:
            raise ValueError("a polynomial needs at least one coefficient")

    def __call__(self, temperature: np.ndarray) -> np.ndarray:
        """Evaluate by Horner's method."""
        t = np.asarray(temperature, dtype=float)
        result = np.zeros_like(t) + self._coefficients[-1]
        for coefficient in self._coefficients[-2::-1]:
            result = result * t + coefficient
        return result

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"Polynomial({self.coefficients.tolist()!r})"


class Tabulated(Property):
    """Piecewise-linear interpolation of tabulated data.

    Outside the tabulated range the end value is held rather than
    extrapolated: extrapolating a conductivity can reach zero or go
    negative, and either makes the conduction problem meaningless.

    Args:
        temperatures: Abscissae in kelvin, strictly increasing.
        values: The property at those temperatures, all positive.

    Raises:
        ValueError: If the table is empty, mismatched, not strictly
            increasing, or contains a non-positive value.
    """

    temperatures = _Fixed("Abscissae in kelvin, strictly increasing.")
    values = _Fixed("The property at those temperatures.")
    _read_only = ("_temperatures", "_values")

    def __init__(
        self, temperatures: Sequence[float], values: Sequence[float]
    ) -> None:
        self._temperatures = _frozen(temperatures)
        self._values = _frozen(values)
        if self.temperatures.size == 0:
            raise ValueError("a tabulated property needs at least one point")
        if self.temperatures.shape != self.values.shape:
            raise ValueError(
                f"table has {self.temperatures.size} temperatures but "
                f"{self.values.size} values"
            )
        if np.any(np.diff(self.temperatures) <= 0):
            raise ValueError(
                "tabulated temperatures must be strictly increasing, got "
                f"{self.temperatures.tolist()}"
            )
        if np.any(self.values <= 0):
            raise ValueError(
                f"tabulated values must be > 0, got {self.values.tolist()}"
            )

    def __call__(self, temperature: np.ndarray) -> np.ndarray:
        """Interpolate, holding the end values outside the table."""
        return np.interp(
            np.asarray(temperature, dtype=float), self._temperatures, self._values
        )

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"Tabulated({self.temperatures.size} points, "
            f"[{self.temperatures[0]}, {self.temperatures[-1]}] K)"
        )


class Function(Property):
    """An arbitrary callable of temperature.

    For correlations a polynomial cannot express -- the UZrH heat capacity
    has a ``1/T**2`` term, for instance.

    A pin finds its property band by calling *func* when the pin is built,
    and again only when its coolant temperature changes.  State inside
    *func* that changes in between is not seen by the band.

    Args:
        func: Called with an array of temperatures, returning an array.

    Raises:
        TypeError: If *func* is not callable.
    """

    func = _Fixed("Called with an array of temperatures, returning an array.")

    def __init__(self, func: Callable[[np.ndarray], np.ndarray]) -> None:
        if not callable(func):
            raise TypeError(f"func must be callable, got {type(func).__name__}")
        self._func = func

    def __call__(self, temperature: np.ndarray) -> np.ndarray:
        """Evaluate *func* and broadcast the result."""
        t = np.asarray(temperature, dtype=float)
        return np.broadcast_to(
            np.asarray(self._func(t), dtype=float), t.shape
        ).astype(float)

    def __repr__(self) -> str:
        """Return a string representation."""
        name = getattr(self.func, "__name__", repr(self.func))
        return f"Function({name})"


def _frozen(values: Sequence[float]) -> np.ndarray:
    """*values* as a flat, read-only float array of their own."""
    # ravel can return a view, whose writable base would be one step away;
    # the copy owns its data.
    array = np.array(values, dtype=float).ravel().copy()
    array.setflags(write=False)
    return array


PropertyLike = Union[
    float, Sequence[float], Callable[[np.ndarray], np.ndarray], Property
]


def as_property(value: PropertyLike) -> Property:
    """Coerce a shorthand property specification to a :class:`Property`.

    A number becomes a constant, a sequence becomes a
    :class:`Polynomial` in ascending powers of temperature, and any other
    callable is wrapped in :class:`Function`.

    Args:
        value: The specification.

    Returns:
        A :class:`Property`.

    Raises:
        TypeError: If *value* is none of those things.
    """
    if isinstance(value, Property):
        return value
    if isinstance(value, (int, float, np.floating, np.integer)):
        return Polynomial([float(value)])
    if isinstance(value, (list, tuple, np.ndarray)):
        return Polynomial(value)
    if callable(value):
        return Function(value)
    raise TypeError(
        "expected a number, a sequence of polynomial coefficients, a "
        f"callable or a Property, got {type(value).__name__}"
    )
