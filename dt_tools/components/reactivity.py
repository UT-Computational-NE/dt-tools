"""Reactivity: where it comes from, and how the contributions combine.

Every kinetics solver in this package consumes a reactivity and none of them
produce one.  :class:`~dt_tools.components.kinetics.PointKinetics` requires
``rho_total``; something has to say what that is.  This module is that
something: control rods, feedback coefficients, and the sum.

Reactivity is Δk/k
------------------

**Every quantity here is absolute Δk/k, never dollars.**  Stated as loudly as
in :mod:`dt_tools.components.kinetics`, and for the same reason: the two
conventions differ by 1/β ≈ 140 and nothing in the arithmetic can detect the
mistake.

Measured rod worth curves are almost always published in dollars, so the
conversion is a named thing you apply at the boundary rather than a flag
buried in a component::

    ControlRod("TR", in_dollars(Polynomial(...), beta_eff=0.0070))

Sign
----

**A contribution carries its own sign.**  A negative temperature coefficient
produces a negative reactivity, and the sum adds it -- it is not subtracted
by whoever happens to be summing.

This is worth being firm about.  The two hand-written reactivity balances
that preceded this module disagreed: one added its temperature and xenon
terms, the other subtracted them, because their coefficients carried opposite
conventions.  Both were self-consistent and neither was checkable from the
outside.  :class:`ReactivitySum` therefore adds what it is given, and a term
that needs flipping says so once, explicitly, in its weight.

Layout
------

=============================  ===============================================
:class:`ControlRod`            One rod: a name and a worth curve.
:class:`RodBank`               Several rods, plus the critical reference.
:class:`ReactivityFeedback`    A coefficient acting on a state quantity.
:class:`ReactivitySum`         The contributions combined.
:func:`in_dollars`             Convert a worth given in dollars.
=============================  ===============================================

Requires numpy::

    pip install "reactor-dt-tools[physics]"
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Union

from dt_tools.components.parameters import (
    Parameter,
    ParameterLike,
    as_parameter,
)
from dt_tools.core.checkpoint import Checkpointable
from dt_tools.core.component import Component

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = [
    "ControlRod",
    "ReactivityFeedback",
    "ReactivitySum",
    "RodBank",
    "in_dollars",
]


class _Dollars(Parameter):
    """A worth given in dollars, converted to Δk/k on evaluation.

    Args:
        worth: The value in dollars.
        beta_eff: The delayed fraction to multiply by, which may itself
            depend on the state.
    """

    configuration_attrs = ("worth", "beta_eff")

    def __init__(self, worth: ParameterLike, beta_eff: ParameterLike) -> None:
        self.worth = as_parameter(worth)
        self.beta_eff = as_parameter(beta_eff)

    @property
    def depends_on(self) -> frozenset[str]:
        """Whatever the worth and the delayed fraction read."""
        return self.worth.depends_on | self.beta_eff.depends_on

    def _evaluate(self, ctx: Mapping[str, Any]) -> Union[float, np.ndarray]:
        """Dollars times beta_eff."""
        return self.worth(ctx) * self.beta_eff(ctx)

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"in_dollars({self.worth!r})"


def in_dollars(worth: ParameterLike, beta_eff: ParameterLike) -> Parameter:
    """Convert a reactivity given in dollars to absolute Δk/k.

    The one place the conversion happens, so that a measured worth curve can
    be entered in the units it was published in without the factor of 1/β
    leaking into the rest of the model.

    Args:
        worth: Reactivity in dollars.  A number, a callable, or a
            :class:`~dt_tools.components.parameters.Parameter` such as a
            :class:`~dt_tools.components.parameters.Polynomial` worth curve.
        beta_eff: Delayed neutron fraction to multiply by.  May depend on the
            state, since it moves with burnup.

    Returns:
        A parameter evaluating to Δk/k.

    Example:
        >>> worth = in_dollars(
        ...     Polynomial("rod_TR", [-0.0258, 1.3626, 9.2035, -6.8994],
        ...                span=(0.0, 960.0)),
        ...     beta_eff=0.0070,
        ... )
    """
    return _Dollars(worth, beta_eff)


class ControlRod(Checkpointable):
    """One control rod: a name and an integral worth curve.

    Deliberately thin.  The curve is an ordinary
    :class:`~dt_tools.components.parameters.Parameter`, so it already knows
    which context key holds the rod's position and declares it -- a
    :class:`~dt_tools.components.parameters.Polynomial` for a fitted cubic, an
    :class:`~dt_tools.components.parameters.Interpolated` for a measured
    table, a :class:`~dt_tools.components.parameters.Function` for anything
    else.  All this adds is the name.

    Args:
        name: Identifies the rod in error messages and per-rod output keys.
        worth: Reactivity this rod contributes at its current position, Δk/k.

    Raises:
        ValueError: If *name* is empty.
        TypeError: If *worth* is not a number, sequence, callable or
            :class:`~dt_tools.components.parameters.Parameter`.
    """

    configuration_attrs = ("name", "worth")

    def __init__(self, name: str, worth: ParameterLike) -> None:
        if not str(name):
            raise ValueError("a control rod needs a name")
        self.name = str(name)
        self.worth = as_parameter(worth)

    @property
    def depends_on(self) -> frozenset[str]:
        """Context keys the worth curve reads, usually the rod position."""
        return self.worth.depends_on

    def __call__(self, ctx: Mapping[str, Any]) -> float:
        """Evaluate the worth against *ctx*.

        Args:
            ctx: The model state.

        Returns:
            The reactivity contribution, Δk/k.
        """
        return float(self.worth(ctx))

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"ControlRod({self.name!r}, "
            f"depends_on={sorted(self.depends_on)!r})"
        )


class RodBank(Component):
    """Total reactivity from a set of control rods.

    Sums the rods' worths and subtracts a *reference* -- normally the worth
    at the critical configuration, so that the published value is the
    reactivity *relative to critical* rather than an absolute worth.  That is
    what a kinetics solver wants: the excess, not the total.

    Stateless.  Rod positions are inputs to the model, so this is a pure
    function of them and safe to repeat within a coupled group.

    Example:
        >>> from dt_tools.components import FromKey
        >>> bank = RodBank(
        ...     [ControlRod("TR", in_dollars(tr_curve, 0.0070)),
        ...      ControlRod("RR", in_dollars(rr_curve, 0.0070))],
        ...     reference=FromKey("rho_critical"),
        ... )

    Args:
        rods: The rods, each declaring which position key it reads.
        name: Component name.
        reactivity_key: Context key the total is written to, Δk/k.
        reference: Subtracted from the total.  A number, or
            :class:`~dt_tools.components.parameters.FromKey` to take it from
            the state -- the critical worth drifts with burnup and poisons,
            so it is usually solved elsewhere rather than fixed.  Zero
            publishes the absolute worth.
        per_rod_prefix: Also publish each rod's contribution under
            ``f"{prefix}{rod.name}"``.  Useful for attributing a reactivity
            trace; None keeps them out of the context.

    Raises:
        ValueError: If no rods are given, if two share a name, or if the
            per-rod keys would collide with the total.
    """

    configuration_attrs = (
        "rods", "reactivity_key", "reference", "per_rod_prefix"
    )

    def __init__(
        self,
        rods: Iterable[ControlRod],
        *,
        name: str = "rod_bank",
        reactivity_key: str = "rho_rods",
        reference: ParameterLike = 0.0,
        per_rod_prefix: str | None = None,
    ) -> None:
        self.rods = list(rods)
        if not self.rods:
            raise ValueError("a rod bank needs at least one rod")
        seen = [rod.name for rod in self.rods]
        duplicates = sorted({n for n in seen if seen.count(n) > 1})
        if duplicates:
            raise ValueError(
                f"rod names must be unique, got {duplicates} more than once"
            )
        self._name = str(name)
        self.reactivity_key = reactivity_key
        self.reference = as_parameter(reference)
        self.per_rod_prefix = per_rod_prefix
        if per_rod_prefix is not None:
            clash = sorted(
                n for n in (f"{per_rod_prefix}{r.name}" for r in self.rods)
                if n == reactivity_key
            )
            if clash:
                raise ValueError(
                    f"per-rod key {clash[0]!r} collides with the total; "
                    "choose a different per_rod_prefix or reactivity_key"
                )

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """Every rod's position, and whatever the reference reads."""
        keys = set(self.reference.depends_on)
        for rod in self.rods:
            keys |= set(rod.depends_on)
        return keys

    @property
    def provides(self) -> set[str]:
        """The total, and the per-rod breakdown if asked for."""
        keys = {self.reactivity_key}
        if self.per_rod_prefix is not None:
            keys |= {f"{self.per_rod_prefix}{rod.name}" for rod in self.rods}
        return keys

    def execute(self, ctx: Any) -> None:
        """Sum the rod worths and publish the excess over the reference."""
        total = 0.0
        for rod in self.rods:
            worth = rod(ctx)
            total += worth
            if self.per_rod_prefix is not None:
                ctx[f"{self.per_rod_prefix}{rod.name}"] = worth
        ctx[self.reactivity_key] = total - float(self.reference(ctx))

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"RodBank(name={self._name!r}, "
            f"rods={[rod.name for rod in self.rods]!r})"
        )


class ReactivityFeedback(Component):
    """Reactivity from a state quantity, through a coefficient.

    The usual shape of a feedback: ``rho = alpha * (x - x_ref)``, with *x* a
    fuel temperature, a coolant density or a void fraction.

    The coefficient is a
    :class:`~dt_tools.components.parameters.Parameter`, so it need not be
    constant.  Doppler feedback is genuinely nonlinear -- it goes roughly as
    the square root of absolute temperature -- and a tabulated or fitted
    coefficient captures that without anyone rewriting the component.

    **The sign lives in the coefficient.**  A fuel temperature coefficient is
    negative, so this publishes a negative reactivity as the fuel heats, and
    :class:`ReactivitySum` adds it unchanged.

    Stateless: a function of the state, so it is safe to repeat within a
    coupled group -- which it will be, since this is normally the component
    that closes the power/temperature loop.

    Example:
        >>> feedback = ReactivityFeedback(
        ...     value_key="fuel_temp",
        ...     coefficient=-1.05e-4,      # dk/k per K
        ...     reference=293.15,
        ...     reactivity_key="rho_temp",
        ... )

    Args:
        value_key: Context key holding the quantity fed back on.
        coefficient: Δk/k per unit of that quantity.  May depend on state.
        reference: Value at which the feedback is zero.  May depend on state.
        reactivity_key: Context key the reactivity is written to.
        name: Component name.

    Raises:
        TypeError: If a parameter is not a number, sequence, callable or
            :class:`~dt_tools.components.parameters.Parameter`.
    """

    configuration_attrs = (
        "value_key", "coefficient", "reference", "reactivity_key"
    )

    def __init__(
        self,
        *,
        value_key: str,
        coefficient: ParameterLike,
        reference: ParameterLike = 0.0,
        reactivity_key: str = "rho_feedback",
        name: str = "reactivity_feedback",
    ) -> None:
        self.value_key = value_key
        self.coefficient = as_parameter(coefficient)
        self.reference = as_parameter(reference)
        self.reactivity_key = reactivity_key
        self._name = str(name)

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """The quantity, plus whatever the coefficient and reference read."""
        return (
            {self.value_key}
            | set(self.coefficient.depends_on)
            | set(self.reference.depends_on)
        )

    @property
    def provides(self) -> set[str]:
        """The reactivity."""
        return {self.reactivity_key}

    def execute(self, ctx: Any) -> None:
        """Publish ``coefficient * (value - reference)``."""
        offset = float(ctx[self.value_key]) - float(self.reference(ctx))
        ctx[self.reactivity_key] = float(self.coefficient(ctx)) * offset

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"ReactivityFeedback(name={self._name!r}, "
            f"{self.value_key!r} -> {self.reactivity_key!r})"
        )


class ReactivitySum(Component):
    """The reactivity contributions, combined.

    The hub of the model: rods, temperature feedback, poisons and any bias
    meet here, and the result is what the kinetics integrates.

    **Adds what it is given.**  Each contribution is expected to carry its own
    sign, so a negative temperature coefficient has already produced a
    negative reactivity by the time it arrives.  Weights are available for
    data that does not follow that convention, but a weight of ``-1`` is a
    statement that the *source* is signed the other way, and is worth a
    comment where it appears.

    Stateless, and normally inside the coupled group, since the feedback
    terms depend on quantities the reactivity itself drives.

    Example:
        >>> total = ReactivitySum(["rho_rods", "rho_temp", "rho_xenon"])

    Args:
        terms: Context keys to combine.  A sequence adds them all; a mapping
            of key to weight scales each first.
        total_key: Context key the sum is written to, Δk/k.
        name: Component name.

    Raises:
        ValueError: If no terms are given, or the total collides with one of
            them.
    """

    configuration_attrs = ("terms", "total_key")

    def __init__(
        self,
        terms: Union[Sequence[str], Mapping[str, float]],
        *,
        total_key: str = "rho_total",
        name: str = "reactivity_sum",
    ) -> None:
        if isinstance(terms, Mapping):
            self.terms = {str(k): float(v) for k, v in terms.items()}
        else:
            self.terms = {str(k): 1.0 for k in terms}
        if not self.terms:
            raise ValueError("a reactivity sum needs at least one term")
        if total_key in self.terms:
            raise ValueError(
                f"the total {total_key!r} is also one of the terms, which "
                "would make this component depend on its own output"
            )
        self.total_key = total_key
        self._name = str(name)

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """Every term."""
        return set(self.terms)

    @property
    def provides(self) -> set[str]:
        """The total."""
        return {self.total_key}

    def execute(self, ctx: Any) -> None:
        """Publish the weighted sum of the terms."""
        ctx[self.total_key] = sum(
            weight * float(ctx[key]) for key, weight in self.terms.items()
        )

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"ReactivitySum(name={self._name!r}, "
            f"terms={sorted(self.terms)!r} -> {self.total_key!r})"
        )
