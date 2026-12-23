"""Values that may depend on the model state, and say which keys they read.

A model parameter is rarely a constant.  A delayed neutron fraction and a
prompt generation time move with core composition; a cross section broadens
with fuel temperature and tracks burnup; a heat transfer coefficient rises
with power.

The difficulty is not *evaluating* such a parameter -- any callable does that
-- but knowing **what it reads**.  A component must declare its context keys
so the resolver can check they are produced, and a parameter buried inside a
decay chain or a kinetics parameter set sits well below the component making
that declaration.

So a :class:`Parameter` carries its dependencies alongside its value.  Its
owner unions them, the component folds that union into ``requires`` or
``finalizes_from``, and the resolver checks the keys.  Declaring the
parameter is the whole of the wiring.

Shape
-----

A parameter may be a scalar, a vector, or an array of any rank.  A generation
time is a scalar, per-group delayed neutron data is an N-vector, a multigroup
cross section is a G-vector, and a group-to-group scattering matrix is G x G
-- all of them the same kind of thing, so all of them this one abstraction::

    Constant(4.6e-5)                                    # a scalar
    Constant([0.038, 0.213, 0.188, 0.407, 0.128, 0.026])  # six groups
    Constant([[0.50, 0.00], [0.02, 1.10]])              # a 2 x 2 scattering matrix
    Interpolated("burnup", [0.0, 30.0], [[1.0, 2.0], [0.8, 1.7]])  # a vector per point
    Function(lambda ctx: ..., depends_on={"fuel_temp"})

Whatever the rank, it is fixed: a parameter's shape may not depend on the
state, because its consumer has already sized its operators around it.

Sign
----

Nothing here constrains the sign: a reactivity, a temperature coefficient or
a reactivity worth is routinely negative.  A parameter that *must* be
positive says so by overriding :meth:`Parameter._check`, which is what
:class:`~dt_tools.components.xs.CrossSection` does.

Requires numpy::

    pip install "reactor-dt-tools[physics]"
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Union

from dt_tools.core.checkpoint import Checkpointable

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = [
    "Constant",
    "FromKey",
    "Function",
    "Interpolated",
    "Parameter",
    "ParameterLike",
    "Polynomial",
    "as_parameter",
]


class Parameter(Checkpointable, ABC):
    """A value evaluated against the model state.

    Subclasses provide :meth:`_evaluate` and, if they read anything,
    :attr:`depends_on`.  Evaluation goes through :meth:`__call__` so that
    :meth:`_check` runs on every result.
    """

    @property
    def depends_on(self) -> frozenset[str]:
        """Context keys this parameter reads.

        Returns:
            The keys, empty for a constant.  Whatever is listed here is
            folded into the owning component's declared keys, so it is
            checked by the resolver rather than trusted.
        """
        return frozenset()

    def __call__(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
        """Evaluate against *ctx*.

        Args:
            ctx: The model state.  Guaranteed to contain :attr:`depends_on`.

        Returns:
            A float for a scalar parameter, an array for one of any higher
            rank.
        """
        return self._check(self._evaluate(ctx))

    @abstractmethod
    def _evaluate(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
        """Produce the value, before any validation."""
        ...

    def _check(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Validate a value, returning it unchanged.

        The hook a constrained parameter overrides.  It runs on every
        evaluation, and concrete classes also apply it to whatever they can
        validate at construction, so a bad constant is rejected when it is
        written rather than when it is first used.

        Args:
            value: The value to check.

        Returns:
            *value*, unchanged.
        """
        return value


class Constant(Parameter):
    """A parameter that does not depend on anything.

    Args:
        value: A number, or a nested sequence for a vector or matrix
            parameter.

    Raises:
        ValueError: If a subclass's :meth:`Parameter._check` rejects it, or
            if the value is empty.
        TypeError: If *value* is not numeric.
    """

    configuration_attrs = ("value",)

    def __init__(
        self, value: Union[float, Sequence[float], Sequence[Sequence[float]]]
    ) -> None:
        array = np.asarray(value, dtype=float)
        if array.ndim > 0 and array.size == 0:
            raise ValueError(
                f"a parameter needs at least one entry, got shape "
                f"{array.shape}"
            )
        # Checked now, so a bad constant is rejected where it is written.
        self._check(float(array) if array.ndim == 0 else array)
        self.value = float(array) if array.ndim == 0 else array

    def _evaluate(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
        """Return the stored value, ignoring *ctx*."""
        return self.value

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"{type(self).__name__}({self.value!r})"


class Interpolated(Parameter):
    """Piecewise-linear lookup against one context key.

    The usual way tabulated data enters a model.  *values* is indexed by
    point along its first axis: ``(len(points),)`` for a scalar parameter,
    ``(len(points), width)`` for a vector one, ``(len(points), G, G)`` for a
    matrix one.  Every entry of the trailing shape is interpolated
    independently.

    Outside the tabulated range the end value is held rather than
    extrapolated: extrapolating physical data can walk it through zero and
    out the other side.  Holding is still an approximation the model may not
    have intended, so ``strict=True`` raises instead.

    Args:
        key: Context key to look up.
        points: Abscissae, strictly increasing.
        values: The parameter at *points*.
        strict: Raise if the lookup falls outside *points*.

    Raises:
        ValueError: If the table is empty, mismatched in length, or not
            strictly increasing.
    """

    configuration_attrs = ("key", "points", "values", "strict")

    def __init__(
        self,
        key: str,
        points: Sequence[float],
        values: Sequence[Any],
        *,
        strict: bool = False,
    ) -> None:
        self.key = key
        self.points = np.asarray(points, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.strict = strict

        if self.points.size == 0:
            raise ValueError(f"{key!r}: interpolation table is empty")
        if self.points.ndim != 1:
            raise ValueError(
                f"{key!r}: interpolation points must be one-dimensional, got "
                f"shape {self.points.shape}"
            )
        if self.values.ndim < 1:
            raise ValueError(
                f"{key!r}: values must be indexed by point along the first "
                f"axis, got a scalar"
            )
        if self.values.size == 0:
            raise ValueError(f"{key!r}: interpolation table has no values")
        if self.values.shape[0] != self.points.size:
            raise ValueError(
                f"{key!r}: table has {self.points.size} points but "
                f"{self.values.shape[0]} values"
            )
        if np.any(np.diff(self.points) <= 0):
            raise ValueError(
                f"{key!r}: interpolation points must be strictly increasing, "
                f"got {self.points.tolist()}"
            )
        self._check(self.values)

    @property
    def depends_on(self) -> frozenset[str]:
        """The single key this table is indexed on."""
        return frozenset({self.key})

    def _evaluate(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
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
        if self.values.ndim == 1:
            return float(np.interp(x, self.points, self.values))
        # One independent interpolation per entry of the trailing shape.
        # Flattening those axes keeps this one loop whatever the rank, so a
        # G x G scattering matrix works exactly as a G-vector does.
        flat = self.values.reshape(self.points.size, -1)
        interpolated = np.array(
            [
                np.interp(x, self.points, flat[:, column])
                for column in range(flat.shape[1])
            ],
            dtype=float,
        )
        return interpolated.reshape(self.values.shape[1:])

    def __repr__(self) -> str:
        """Return a string representation."""
        trailing = "".join(f" x {n}" for n in self.values.shape[1:])
        return (
            f"{type(self).__name__}({self.key!r}, {self.points.size} points"
            f"{trailing}, [{self.points[0]}, {self.points[-1]}])"
        )


class FromKey(Parameter):
    """The value already in the context, used as a parameter.

    The identity parameter.  It exists because "take this from the state" is
    otherwise the one thing the layer cannot say without a lambda, and it
    comes up wherever a quantity is solved by one component and consumed as a
    parameter by another -- a critical rod worth, a coolant temperature used
    as a feedback reference, a measured buckling.

    Args:
        key: Context key to read.
        scale: Multiplied into the value, for the common case of a unit or
            sign change at the boundary.

    Raises:
        ValueError: If *key* is empty.
    """

    configuration_attrs = ("key", "scale")

    def __init__(self, key: str, *, scale: float = 1.0) -> None:
        if not str(key):
            raise ValueError("a key parameter needs a key")
        self.key = str(key)
        self.scale = float(scale)

    @property
    def depends_on(self) -> frozenset[str]:
        """The single key this reads."""
        return frozenset({self.key})

    def _evaluate(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
        """Return ``ctx[key]``, scaled."""
        value = ctx[self.key]
        if self.scale == 1.0:
            return value
        return value * self.scale

    def __repr__(self) -> str:
        """Return a string representation."""
        scale = "" if self.scale == 1.0 else f", scale={self.scale}"
        return f"{type(self).__name__}({self.key!r}{scale})"


class Polynomial(Parameter):
    """A polynomial in one context key, in ascending powers.

    The other way fitted data arrives.  A control rod's integral worth curve
    is classically a cubic in normalised position, and a feedback coefficient
    is often a quadratic in temperature.

    *coefficients* is indexed by power along its first axis, so ``[d, c, b,
    a]`` is ``d + c x + b x^2 + a x^3``.  As with :class:`Interpolated`, any
    trailing shape is carried through, giving one polynomial per entry.

    A *span* rescales the abscissa to ``[0, 1]`` before evaluation, which is
    how such fits are usually published: a rod worth curve is quoted against
    fractional withdrawal while the context holds the raw position.

    Unlike :class:`Interpolated`, this extrapolates -- a polynomial has no
    natural end value to hold -- so a fit used outside its range will go
    wherever its leading term takes it.

    Args:
        key: Context key to evaluate at.
        coefficients: In ascending powers.
        span: ``(low, high)`` mapped to ``[0, 1]`` before evaluation.

    Raises:
        ValueError: If there are no coefficients, or *span* is degenerate.
    """

    configuration_attrs = ("key", "coefficients", "span")

    def __init__(
        self,
        key: str,
        coefficients: Sequence[Any],
        *,
        span: tuple[float, float] | None = None,
    ) -> None:
        self.key = key
        self.coefficients = np.asarray(coefficients, dtype=float)
        if self.coefficients.ndim < 1 or self.coefficients.size == 0:
            raise ValueError(
                f"{key!r}: needs at least one coefficient, got shape "
                f"{self.coefficients.shape}"
            )
        if span is not None:
            low, high = (float(span[0]), float(span[1]))
            if low == high:
                raise ValueError(
                    f"{key!r}: span endpoints must differ, got {span}"
                )
            self.span: tuple[float, float] | None = (low, high)
        else:
            self.span = None
        self._check(self.coefficients)

    @property
    def depends_on(self) -> frozenset[str]:
        """The single key this polynomial is evaluated at."""
        return frozenset({self.key})

    def _evaluate(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
        """Evaluate at ``ctx[self.key]``, rescaled by ``span`` if given."""
        x = float(ctx[self.key])
        if self.span is not None:
            low, high = self.span
            x = (x - low) / (high - low)
        powers = x ** np.arange(self.coefficients.shape[0], dtype=float)
        if self.coefficients.ndim == 1:
            return float(powers @ self.coefficients)
        flat = self.coefficients.reshape(self.coefficients.shape[0], -1)
        return (powers @ flat).reshape(self.coefficients.shape[1:])

    def __repr__(self) -> str:
        """Return a string representation."""
        order = self.coefficients.shape[0] - 1
        span = "" if self.span is None else f", span={self.span}"
        return f"{type(self).__name__}({self.key!r}, order {order}{span})"


class Function(Parameter):
    """An arbitrary callable with declared dependencies.

    The escape hatch, for a correlation that is not a table.

    The dependencies cannot be inferred from a callable, so they must be
    given.  Understating them is the one way to defeat the resolver's
    checking: the key would be read at evaluation time without ever having
    been validated.

    Args:
        func: Called with the context, returning a number or a vector.
        depends_on: Context keys *func* reads.

    Raises:
        TypeError: If *func* is not callable.
    """

    configuration_attrs = ("func", "depends_on")

    def __init__(
        self,
        func: Callable[[Mapping[str, Any]], Union[float, np.ndarray]],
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

    def _evaluate(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
        """Evaluate *func* against *ctx*."""
        value = self.func(ctx)
        array = np.asarray(value, dtype=float)
        return float(array) if array.ndim == 0 else array

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"{type(self).__name__}(depends_on={sorted(self._depends_on)!r})"


ParameterLike = Union[
    float,
    Sequence[Any],
    Callable[[Mapping[str, Any]], Union[float, np.ndarray]],
    Parameter,
]


def as_parameter(value: ParameterLike) -> Parameter:
    """Coerce a shorthand specification to a :class:`Parameter`.

    A number or sequence becomes a :class:`Constant`, and any other callable
    is wrapped in :class:`Function` with no declared dependencies -- which is
    only correct for a callable that reads nothing, so declare them by
    passing a :class:`Function` yourself when it does.

    Args:
        value: The specification.

    Returns:
        A :class:`Parameter`.

    Raises:
        TypeError: If *value* is none of those things.
    """
    if isinstance(value, Parameter):
        return value
    if isinstance(value, (int, float, np.floating, np.integer)):
        return Constant(float(value))
    if isinstance(value, (list, tuple, np.ndarray)):
        return Constant(value)
    if callable(value):
        return Function(value)
    raise TypeError(
        f"expected a number, a sequence, a callable or a Parameter, got "
        f"{type(value).__name__}"
    )
