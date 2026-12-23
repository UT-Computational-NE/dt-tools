"""Point kinetics with externally supplied parameters and any group count.

The point kinetics equations, for *N* precursor groups:

.. math::

    \\frac{dn}{dt} &= \\frac{\\rho - \\beta}{\\Lambda} n
                    + \\sum_i \\lambda_i C_i + S \\\\
    \\frac{dC_i}{dt} &= \\frac{\\beta_i}{\\Lambda} n - \\lambda_i C_i

:class:`PointKinetics` gives power from reactivity;
:class:`InversePointKinetics` gives the reactivity that produced a measured
power.

Nothing here fixes *N*.  One group, six, eight or any other number works,
because the group count is read from the data you pass rather than written
into the solver.

Every parameter comes from outside, and any of them may be a constant, a
table, or a function of the context -- see
:mod:`dt_tools.components.parameters`.  That matters because ``beta_eff`` and
the generation time genuinely move with core state, and a twin that already
computes a fuel temperature or a burnup should be able to feed it straight
back in.

Reactivity is Δk/k
------------------

**Reactivity is absolute Δk/k throughout, never dollars.**  Stated loudly
because the two conventions differ by a factor of 1/β ≈ 140, and nothing in
the equations can detect the mistake -- the answer is simply wrong.  If you
hold dollars, multiply by ``beta_eff`` at the boundary:

    rho_absolute = rho_dollars * beta_eff

Layout
------

=============================  ===============================================
:class:`DelayedNeutronData`    Per-group fractions and decay constants.
:class:`KineticsParameters`    Those, plus β_eff, Λ and any neutron source.
:class:`PointKinetics`         Power from reactivity.
:class:`InversePointKinetics`  Reactivity from measured power.
=============================  ===============================================

Requires numpy, and scipy for ``InversePointKinetics`` with
``between_samples="constant_reactivity"``::

    pip install "reactor-dt-tools[physics]"
"""

# Past the 1000-line cap. Point kinetics and its inverse share their
# parameters, their state (_PointKineticsState) and exact step, so they
# live together; the delayed-neutron data could move to its own module if
# this grows again.
# pylint: disable=too-many-lines

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from operator import attrgetter
from typing import Any, Literal, Self, get_args

from dt_tools.components.parameters import (
    Constant,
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
    "U235_FAST_6GROUP",
    "U235_THERMAL_6GROUP",
    "DelayedNeutronData",
    "InversePointKinetics",
    "KineticsParameters",
    "PointKinetics",
    "PromptCriticalError",
    "UnresolvedStepError",
]


def _round_down(value: float, figures: int = 3) -> str:
    """Positive *value* to *figures* significant figures, rounded down.

    For a bound the reader will follow: rounded up, it can land past the
    limit it was meant to keep them inside.
    """
    scale = 10.0 ** (math.floor(math.log10(value)) - figures + 1)
    return f"{math.floor(value / scale * (1.0 - 1e-12)) * scale:.{figures}g}"


def _above(value: float, limit: float) -> str:
    """*value* to four significant figures, or as many as it takes to read
    as greater than *limit*."""
    texts = (f"{value:.{figures}g}" for figures in range(4, 17))
    return next((text for text in texts if float(text) > limit), repr(value))


class PromptCriticalError(RuntimeError):
    """Raised when reactivity reaches or exceeds the delayed fraction.

    At ρ = β the prompt term ``(ρ - β)/Λ`` stops being negative and the
    reactor is critical on prompt neutrons alone.  Raised by
    :class:`~dt_tools.components.multigroup.MultigroupKinetics`, whose
    implicit Euler will happily keep integrating past it and return a finite,
    plausible-looking power, so this is checked rather than left to be
    noticed.  :class:`PointKinetics` steps exactly there and does not raise
    it.

    Attributes:
        reactivity: The offending reactivity, Δk/k.
        beta_eff: The delayed fraction it was compared against.
    """

    def __init__(self, reactivity: float, beta_eff: float) -> None:
        self.reactivity = reactivity
        self.beta_eff = beta_eff
        super().__init__(
            f"reactivity {reactivity:.6g} dk/k has reached the delayed "
            f"fraction beta_eff={beta_eff:.6g} "
            f"({reactivity / beta_eff:.4g}$), so the reactor is prompt "
            "critical. Reactivity here is absolute dk/k, not dollars -- a "
            "value that looks like dollars is the usual cause."
        )


class UnresolvedStepError(RuntimeError):
    """Raised when power grows too far in one step for the step to be trusted.

    A step holds reactivity constant, so feedback cannot act inside it.  The
    solve itself is exact at any step; what fails is the coupling, once power
    e-folds more than ``efold_limit`` times before feedback sees it.

    Attributes:
        reactivity: The reactivity of the step, Δk/k.
        beta_eff: The delayed fraction.
        growth_rate: The asymptotic growth rate at that reactivity, 1/s.
        dt: The step size, s.
        efold_limit: The limit on ``growth_rate * dt``, or None if the step
            overflowed within it, or with no limit set.
    """

    def __init__(
        self,
        reactivity: float,
        beta_eff: float,
        growth_rate: float,
        dt: float,
        efold_limit: float | None,
    ) -> None:
        self.reactivity = reactivity
        self.beta_eff = beta_eff
        self.growth_rate = growth_rate
        self.dt = dt
        self.efold_limit = efold_limit
        efolds = growth_rate * dt
        if efold_limit is None:
            efolds_text = f"{efolds:.4g}"
            advice = "The power overflowed; take a smaller dt."
        else:
            efolds_text = _above(efolds, efold_limit)
            advice = (
                f"That is past efold_limit={efold_limit:.3g}. Take dt <= "
                f"{_round_down(efold_limit / growth_rate)} s, or "
                "efold_limit=None if the reactivity really is constant across "
                "the step."
            )
        super().__init__(
            f"reactivity {reactivity:.6g} dk/k "
            f"({reactivity / beta_eff:.4g}$) grows power at "
            f"{growth_rate:.4g}/s, so a {dt:.4g} s step e-folds it "
            f"{efolds_text} times with no feedback. {advice} "
            "Reactivity here is absolute dk/k, not dollars -- a value that "
            "looks like dollars is the usual cause."
        )


class DelayedNeutronData(Checkpointable):
    """Per-group delayed neutron fractions and precursor decay constants.

    The fractions are *relative*: they are normalised to sum to one on
    construction, and scaled by ``beta_eff`` when the equations are
    assembled.  That split is how the data is published and how it behaves --
    the relative distribution is close to fixed for a given fuel, while the
    total delayed fraction moves with the core.

    Args:
        fractions: Relative delayed fraction per group, all positive.
        decay_constants: Precursor decay constants per group, 1/s, all
            positive.
        name: Identifier, used in error messages and reprs.

    Raises:
        ValueError: If the two differ in length, are empty, or contain a
            non-positive entry.
    """

    def __init__(
        self,
        fractions: Sequence[float],
        decay_constants: Sequence[float],
        name: str = "",
    ) -> None:
        self.name = name
        raw = np.asarray(fractions, dtype=float).ravel()
        self.decay_constants = np.asarray(decay_constants, dtype=float).ravel()

        if raw.size == 0:
            raise ValueError(f"{self._label}: needs at least one group")
        if raw.size != self.decay_constants.size:
            raise ValueError(
                f"{self._label}: {raw.size} fractions but "
                f"{self.decay_constants.size} decay constants"
            )
        if np.any(raw <= 0):
            raise ValueError(
                f"{self._label}: every fraction must be > 0, got "
                f"{raw.tolist()}"
            )
        if np.any(self.decay_constants <= 0):
            raise ValueError(
                f"{self._label}: every decay constant must be > 0, got "
                f"{self.decay_constants.tolist()}"
            )
        self.fractions = raw / raw.sum()

    @property
    def _label(self) -> str:
        """A name for error messages, even when none was given."""
        return self.name or "delayed neutron data"

    @property
    def groups(self) -> int:
        """Number of precursor groups."""
        return int(self.fractions.size)

    def collapse(self, name: str | None = None) -> "DelayedNeutronData":
        """Collapse to a single group, preserving the mean precursor lifetime.

        The one-group decay constant is the harmonic mean weighted by the
        fractions, ``1 / sum(f_i / lambda_i)``, which is the choice that keeps
        the total delayed neutron *holdback* -- the critical equilibrium
        precursor inventory per unit power -- unchanged.  Preserving that
        rather than the arithmetic mean is what makes a one-group model track
        the long-term behaviour of the multigroup one.

        Args:
            name: Name for the collapsed data.

        Returns:
            One-group data derived from this set.  Derived, not tabulated:
            no new nuclear data is introduced.
        """
        lifetime = float((self.fractions / self.decay_constants).sum())
        return DelayedNeutronData(
            [1.0],
            [1.0 / lifetime],
            name=name or f"{self.name or 'data'} collapsed to one group",
        )

    def __len__(self) -> int:
        """Number of precursor groups."""
        return self.groups

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"DelayedNeutronData(name={self.name!r}, groups={self.groups}, "
            f"decay_constants={self.decay_constants.tolist()!r})"
        )


#: Six-group delayed neutron data for U-235 *thermal* fission.  Precursors,
#: longest-lived first: Br-87, I-137, Br-89, I-138, Br-90, Br-91.
#:
#: G. R. Keepin's thermal-fission groups (*Physics of Nuclear Kinetics*,
#: Addison-Wesley, 1965), as printed in J. R. Lamarsh and A. J. Baratta,
#: *Introduction to Nuclear Engineering*, 3rd ed. (Prentice Hall, 2001),
#: Table 3.5.  The decay constants are its λᵢ column.  The fractions are its
#: βᵢ column divided by its total β = 0.0065, to three places.
#:
#: There is deliberately no eight-group set here.  The solver does not care
#: how many groups there are, so pass your own::
#:
#:     DelayedNeutronData(fractions, decay_constants, name="my 8-group set")
#:
#: rather than have this module carry constants it cannot source.
U235_THERMAL_6GROUP = DelayedNeutronData(
    fractions=[0.033, 0.219, 0.196, 0.395, 0.115, 0.042],
    decay_constants=[1.24e-2, 3.05e-2, 1.11e-1, 3.01e-1, 1.14e0, 3.01e0],
    name="U-235 thermal, 6 group",
)

#: Six-group delayed neutron data for U-235 *fast* fission, same precursors.
#:
#: G. R. Keepin's fast-fission groups (*Physics of Nuclear Kinetics*,
#: Addison-Wesley, 1965), as printed in the Keepin column of Table 5 of
#: H.-J. Zhou et al., Chin. Phys. C 40 (2016) 068201, arXiv:1510.06276.
U235_FAST_6GROUP = DelayedNeutronData(
    fractions=[0.038, 0.213, 0.188, 0.407, 0.128, 0.026],
    decay_constants=[1.27e-2, 3.17e-2, 1.15e-1, 3.11e-1, 1.40e0, 3.87e0],
    name="U-235 fast, 6 group",
)


def _fingerprint(value: Any) -> Any:
    """*value*'s float bits and shape, equal for values that convert to the
    same floats.

    A plain float, the usual scalar, takes the fast path through its hex,
    which keeps ``-0.0`` apart from ``0.0`` as ``==`` would not.

    Raises:
        TypeError, ValueError, OverflowError: If *value* does not convert
            to floats.
    """
    if isinstance(value, float):
        return value.hex()
    array = np.asarray(value, dtype=float)
    return array.shape, array.tobytes()


class KineticsParameters(Checkpointable):
    """Everything the equations need, any of it state-dependent.

    ``beta_eff`` and the generation time are the ones that genuinely move
    with core state, so those are the ones usually worth making functions of
    the context.  The per-group arrays can be too: the relative delayed
    fractions shift as plutonium builds in, which makes a burnup-indexed
    table for ``fractions`` a realistic thing to want.  Decay constants are
    nuclear constants and are accepted as parameters only for uniformity.

    Example:
        A generation time that falls as the core heats::

            KineticsParameters(
                U235_THERMAL_6GROUP,
                beta_eff=0.0070,
                generation_time=Function(
                    lambda ctx: 4.6e-5 * (1 - 2e-5 * (ctx["fuel_temp"] - 293.15)),
                    depends_on={"fuel_temp"},
                ),
            )

    Args:
        data: Group structure and the default per-group values.
        beta_eff: Total delayed neutron fraction, Δk/k.
        generation_time: Prompt neutron generation time Λ, s.
        source: Neutron source, in the same units as power per second.  A
            subcritical startup needs one; a critical model does not.
        fractions: Override for the relative per-group fractions.  Must
            evaluate to ``data.groups`` entries.
        decay_constants: Override for the per-group decay constants, 1/s.

    The five parameters can be reassigned later, in any form the
    constructor takes: ``params.beta_eff = 0.0072``.  A checkpoint keeps
    the reassignment, and a reassigned ``data``.

    Raises:
        TypeError: If a parameter is not a number, sequence, callable or
            :class:`~dt_tools.components.parameters.Parameter`.
    """

    #: The five parameters, in the constructor's order.
    _PARAMETER_NAMES = (
        "beta_eff",
        "generation_time",
        "source",
        "fractions",
        "decay_constants",
    )

    #: The parameters that None sets to the data's own values.
    _FROM_DATA = ("fractions", "decay_constants")

    def __init__(
        self,
        data: DelayedNeutronData,
        *,
        beta_eff: ParameterLike,
        generation_time: ParameterLike,
        source: ParameterLike = 0.0,
        fractions: ParameterLike | None = None,
        decay_constants: ParameterLike | None = None,
    ) -> None:
        self.data = data
        # Each goes through as_parameter, in __setattr__.
        self.beta_eff = beta_eff
        self.generation_time = generation_time
        self.source = source
        self.fractions = fractions
        self.decay_constants = decay_constants
        # The last all-Constant evaluation, and what it was built from.
        self._reused: tuple[tuple, _Evaluated] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """What a copy or a pickle takes: everything but the stored set.

        Copied, its arrays would come back writable, so a copy builds and
        freezes its own.
        """
        state = self.__dict__.copy()
        state["_reused"] = None
        return state

    def checkpoint_args(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Rebuild from the data and parameters as they are now.

        Not from the constructor's arguments, which a reassignment leaves
        behind.  Each parameter is already a Parameter, so it is stored as
        one: a callable wrapped in a Function is stored as that Function.  A
        subclass's own arguments are kept as they were given.

        A plain Constant on the data's own array is stored as None, so the
        rebuilt one reads the rebuilt data's array as this one does.
        """
        args, kwargs = super().checkpoint_args()
        kwargs = {key: value for key, value in kwargs.items() if key != "data"}
        kwargs.update(zip(self._PARAMETER_NAMES, self._parameters))
        for name in self._FROM_DATA:
            parameter = kwargs[name]
            if type(parameter) is Constant and (  # pylint: disable=unidiomatic-typecheck
                parameter.value is getattr(self.data, name)
            ):
                kwargs[name] = None
        return (self.data, *args[1:]), kwargs

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute, making any of the five parameters a Parameter.

        None for ``fractions`` or ``decay_constants`` means the data's own
        values, as in the constructor.

        Raises:
            TypeError: If a parameter is not a number, sequence, callable
                or :class:`~dt_tools.components.parameters.Parameter`.
        """
        if name in self._PARAMETER_NAMES:
            if value is None and name in self._FROM_DATA:
                value = getattr(self.data, name)
            value = as_parameter(value)
        super().__setattr__(name, value)

    @property
    def groups(self) -> int:
        """Number of precursor groups."""
        return self.data.groups

    @property
    def depends_on(self) -> frozenset[str]:
        """Context keys any of the parameters read.

        The union.  Empty when everything is constant, which is what lets a
        purely constant kinetics model declare no extra requirements.
        """
        keys: frozenset[str] = frozenset()
        for parameter in self._parameters:
            keys = keys | parameter.depends_on
        return keys

    #: The five parameters, in the constructor's order.
    _parameters = property(attrgetter(*_PARAMETER_NAMES))

    def _constant_key(self) -> tuple | None:
        """What an evaluation depends on when every parameter is a Constant.

        Each value's shape and float bytes, so a reassigned parameter or
        value, an array or list edited in place, a new shape and ``-0.0``
        each count as a change; and the group count, which the evaluation is
        checked against.

        None while any parameter is not a Constant: even one that declares no
        keys may read outside state, so it is called every time.  A subclass
        of Constant counts as one, so it must neither vary nor read the
        context.  None too for a value that does not convert, so the error
        comes from evaluating it.
        """
        parameters = self._parameters
        if not all(isinstance(parameter, Constant) for parameter in parameters):
            return None
        try:
            return (self.groups,) + tuple(
                _fingerprint(parameter.value) for parameter in parameters
            )
        except (TypeError, ValueError, OverflowError):
            return None

    def evaluate(self, ctx: Mapping[str, Any]) -> "_Evaluated":
        """Evaluate every parameter against *ctx*.

        When every parameter is a
        :class:`~dt_tools.components.parameters.Constant`, the set built the
        first time is returned again until one of their values changes.  A
        subclass of Constant counts as one, so it must return the same value
        every time and read nothing from the context.  The arrays in a set
        are read-only, so no caller can corrupt one for the next.

        Args:
            ctx: The model state.

        Returns:
            The evaluated set, validated.

        Raises:
            KeyError: If *ctx* omits a key the parameters declared.  Caught
                here so the message names the kinetics parameters rather
                than surfacing from inside one of them.
            ValueError: If a value is unphysical or the wrong width.
        """
        # Only an all-Constant evaluation is stored, under a key that is
        # never None, so a None key cannot match.  With nothing stored there
        # is nothing to match, and the key waits until the set is built, so
        # an evaluation that raises does not pay for it.
        stored = self._reused
        key = None if stored is None else self._constant_key()
        if stored is not None and stored[0] == key:
            return stored[1]

        # Membership rather than set(ctx): a Context is mapping-shaped but
        # this must also accept a plain dict and the read-only view handed
        # to finalize_step.
        missing = sorted(key for key in self.depends_on if key not in ctx)
        if missing:
            raise KeyError(
                f"kinetics parameters need {missing}, which the given state "
                "does not provide"
            )

        beta_eff = float(self.beta_eff(ctx))
        generation_time = float(self.generation_time(ctx))
        source = float(self.source(ctx))
        fractions = np.atleast_1d(np.asarray(self.fractions(ctx), dtype=float))
        decay_constants = np.atleast_1d(
            np.asarray(self.decay_constants(ctx), dtype=float)
        )

        if beta_eff <= 0.0:
            raise ValueError(f"beta_eff must be > 0, got {beta_eff}")
        if generation_time <= 0.0:
            raise ValueError(
                f"generation_time must be > 0, got {generation_time}"
            )
        if source < 0.0:
            raise ValueError(f"source must be >= 0, got {source}")
        for name, values in (
            ("fractions", fractions),
            ("decay_constants", decay_constants),
        ):
            if values.size != self.groups:
                raise ValueError(
                    f"{name} evaluated to {values.size} entries but this "
                    f"model has {self.groups} groups"
                )
            if np.any(values <= 0):
                raise ValueError(
                    f"every entry of {name} must be > 0, got "
                    f"{values.tolist()}"
                )

        # Renormalised on every evaluation, because a state-dependent
        # override has no other opportunity: beta_eff carries the magnitude,
        # so the fractions must only carry the distribution.
        fractions = fractions / fractions.sum()
        # A copy, because the parameter may hand back an array it keeps.
        decay_constants = decay_constants.copy()
        for values in (fractions, decay_constants):
            values.flags.writeable = False
        evaluated = _Evaluated(
            beta_eff=beta_eff,
            generation_time=generation_time,
            source=source,
            fractions=fractions,
            decay_constants=decay_constants,
        )
        if stored is None:
            key = self._constant_key()
        if key is not None:
            self._reused = (key, evaluated)
        return evaluated

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"KineticsParameters(groups={self.groups}, "
            f"depends_on={sorted(self.depends_on)!r})"
        )


class _Evaluated:
    """One evaluation of the parameters, and the matrices built from it."""

    __slots__ = (
        "beta_eff",
        "decay_constants",
        "fractions",
        "generation_time",
        "source",
    )

    def __init__(
        self,
        beta_eff: float,
        generation_time: float,
        source: float,
        fractions: np.ndarray,
        decay_constants: np.ndarray,
    ) -> None:
        self.beta_eff = beta_eff
        self.generation_time = generation_time
        self.source = source
        self.fractions = fractions
        self.decay_constants = decay_constants

    @property
    def groups(self) -> int:
        """Number of precursor groups."""
        return int(self.fractions.size)

    def matrix(self, reactivity: float) -> np.ndarray:
        """The ``(1 + N, 1 + N)`` point-kinetics matrix at this reactivity.

        Args:
            reactivity: Δk/k, not dollars.

        Returns:
            The matrix, with power first and the precursors after it.
        """
        size = self.groups + 1
        matrix = np.zeros((size, size))
        matrix[0, 0] = (reactivity - self.beta_eff) / self.generation_time
        matrix[0, 1:] = self.decay_constants
        matrix[1:, 0] = (
            self.fractions * self.beta_eff / self.generation_time
        )
        matrix[1:, 1:] = -np.diag(self.decay_constants)
        return matrix

    def source_vector(self) -> np.ndarray:
        """The ``(1 + N,)`` source vector; only power is driven directly."""
        vector = np.zeros(self.groups + 1)
        vector[0] = self.source
        return vector

    def propagate(
        self, reactivity: float, state: np.ndarray, dt: float
    ) -> tuple[np.ndarray, float]:
        """Advance *state* by *dt* at constant *reactivity*, exactly.

        ``y(dt) = e^{A dt} y + dt φ(A dt) s`` with ``φ(z) = (e^z - 1)/z``,
        through the eigendecomposition of ``A``, whose eigenvalues are the
        inhour roots.  Exact at any reactivity and any step.

        Args:
            reactivity: Δk/k, not dollars.
            state: Power first, then the precursors.
            dt: Step size, s.

        Returns:
            The new state, and the dominant growth rate in 1/s.
        """
        rates, vectors = np.linalg.eig(self.matrix(reactivity))
        exponents = rates * dt
        modes = np.linalg.solve(
            vectors, np.column_stack([state, self.source_vector()])
        )
        with np.errstate(over="ignore", invalid="ignore"):
            phi = np.where(exponents == 0.0, 1.0, np.expm1(exponents) / exponents)
            # A mode with nothing in it stays at zero, even where its
            # exponential overflows: inf * 0 would make it NaN.
            homogeneous = np.where(
                modes[:, 0] == 0.0, 0.0, np.exp(exponents) * modes[:, 0]
            )
            driven = np.where(modes[:, 1] == 0.0, 0.0, dt * phi * modes[:, 1])
            advanced = vectors @ (homogeneous + driven)
        return np.real(advanced), float(np.max(rates.real))

    def critical_precursors(self, power: float) -> np.ndarray:
        """Critical equilibrium precursor inventory at *power*.

        From ``dC_i/dt = 0``, so ``C_i = beta_i * n / (lambda_i * Lambda)``.
        """
        return (
            self.fractions
            * self.beta_eff
            * power
            / (self.decay_constants * self.generation_time)
        )


class _PointKineticsState(Component, ABC):
    """The committed state point kinetics and its inverse both keep.

    Power first, then one precursor inventory per group.  A subclass names
    its main output in :attr:`_output_key`; the precursors join it when
    ``precursor_key`` is set.

    Args:
        parameters: The parameter set.
        name: Component name.
        precursor_key: Publish the precursor inventory under this key as
            well, or None.
    """

    state_attrs = ("_state",)

    def __init__(
        self,
        parameters: KineticsParameters,
        name: str,
        precursor_key: str | None,
    ) -> None:
        self.parameters = parameters
        self._name = str(name)
        self.precursor_key = precursor_key
        self._state = np.zeros(parameters.groups + 1)

    @property
    @abstractmethod
    def _output_key(self) -> str:
        """The context key of the main output."""
        ...

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def provides(self) -> set[str]:
        """The main output, and the precursors if asked for."""
        keys = {self._output_key}
        if self.precursor_key is not None:
            keys.add(self.precursor_key)
        return keys

    def _publish(self, ctx: Any, output: float, state: np.ndarray) -> None:
        """Write *output*, and the precursors of *state* if asked for."""
        ctx[self._output_key] = output
        if self.precursor_key is not None:
            ctx[self.precursor_key] = state[1:].copy()

    @property
    def state(self) -> np.ndarray:
        """A copy of the committed state: power first, then the precursors."""
        return self._state.copy()

    @property
    def power(self) -> float:
        """The committed power."""
        return float(self._state[0])

    def _commit_critical(
        self, power: float, ctx: Mapping[str, Any] | None
    ) -> None:
        """Commit the critical equilibrium at *power*."""
        evaluated = self.parameters.evaluate(ctx or {})
        self._state = np.concatenate(
            [[float(power)], evaluated.critical_precursors(power)]
        )

    def _checked_state(self, state: Sequence[float]) -> np.ndarray:
        """*state* as a flat float copy, checked against the group count.

        Raises:
            ValueError: If the length does not match the group count.
        """
        values = np.asarray(state, dtype=float).ravel()
        expected = self.parameters.groups + 1
        if values.size != expected:
            raise ValueError(
                f"state has {values.size} entries but this model has "
                f"{self.parameters.groups} groups, so it needs {expected} "
                "(power plus one per group)"
            )
        return values.copy()

    def set_state(self, state: Sequence[float]) -> Self:
        """Replace the committed state, for a restart.

        Args:
            state: Power first, then one entry per precursor group.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If the length does not match the group count.
        """
        self._state = self._checked_state(state)
        return self


class PointKinetics(_PointKineticsState):
    """Reactor power from reactivity, by point kinetics.

    Advances the ``(1 + N)`` system by its matrix exponential, which is exact
    for the step's reactivity at any step size, below or above prompt
    critical.

    **Reactivity is absolute Δk/k, not dollars.** Multiply by ``beta_eff`` at
    the boundary if that is what you hold.

    Two-phase, as any stateful component: ``execute`` solves from the
    *committed* precursor inventory without touching it, so repeating a
    Gauss-Seidel sweep at the same reactivity gives the same power;
    ``finalize_step`` commits at the converged reactivity.

    The parameters' context keys land in ``requires``, **not**
    ``finalizes_from`` -- the opposite of
    :class:`~dt_tools.components.bateman.ChainBatemanComponent`, and
    deliberately.  Kinetics solves inside ``execute``, because power has to
    respond to reactivity within the step; so if Λ depends on a fuel
    temperature, kinetics genuinely needs that temperature before it can
    produce power. The cycle that creates is real, and the resolver already
    iterates it.

    Reactivity is held constant across a step, so feedback acts only between
    steps.  Through ρ = β_eff the growth rate climbs from delayed-neutron to
    prompt timescales -- for a TRIGA, 7.2/s at β_eff and 150/s at 2 β_eff --
    and the step must shrink to match: ``efold_limit`` caps the e-folds of
    power per step and raises :class:`UnresolvedStepError` beyond it.  The
    limit is checked once per step, in ``finalize_step``, so a transient
    overshoot part-way through an iteration does not abort a model that
    converges within it.  A power that overflows is no use to any sweep, so
    that raises wherever it happens.

    Example:
        >>> kinetics = PointKinetics(
        ...     KineticsParameters(U235_THERMAL_6GROUP, beta_eff=0.0070,
        ...                        generation_time=4.6e-5)
        ... ).initialise(power=1.0e5)
        >>> twin.add(kinetics)

    Args:
        parameters: The parameter set.
        name: Component name.
        reactivity_key: Context key holding reactivity, Δk/k.
        dt_key: Context key holding the step size, s.
        power_key: Context key the power is written to.
        precursor_key: Publish the precursor inventory under this key as
            well.  None keeps it private, which is usually right -- it is
            state, not an output.
        efold_limit: Largest ``growth_rate * dt`` a converged step may take.
            None removes the limit, for a reactivity that really is constant;
            an overflowing step raises regardless.  Compare ``step_limit``
            on :class:`~dt_tools.components.multigroup.MultigroupKinetics`:
            both cap e-folds per step, but this one is checked after an exact
            solve, for the feedback coupling, and that one before each
            implicit-Euler substep, for its singularity.

    Raises:
        ValueError: If *efold_limit* is not positive.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        parameters: KineticsParameters,
        *,
        name: str = "point_kinetics",
        reactivity_key: str = "rho_total",
        dt_key: str = "dt",
        power_key: str = "power",
        precursor_key: str | None = None,
        efold_limit: float | None = 1.0,
    ) -> None:
        if efold_limit is not None and efold_limit <= 0.0:
            raise ValueError(f"efold_limit must be > 0, got {efold_limit}")
        super().__init__(parameters, name, precursor_key)
        self.reactivity_key = reactivity_key
        self.dt_key = dt_key
        self.power_key = power_key
        self.efold_limit = None if efold_limit is None else float(efold_limit)
        self._last: tuple[tuple, tuple[np.ndarray, float]] | None = None

    # -- Component contract ------------------------------------------

    @property
    def _output_key(self) -> str:
        """The power."""
        return self.power_key

    @property
    def requires(self) -> set[str]:
        """Reactivity, the step size, and whatever the parameters read."""
        return {self.reactivity_key, self.dt_key} | set(
            self.parameters.depends_on
        )

    def execute(self, ctx: Any) -> None:
        """Advance one step from the committed state and publish the power.

        Repeatable: it reads the committed inventory and does not change it,
        so a repeated sweep at the same reactivity returns the same power.

        Raises:
            ValueError: If the step size is not positive.
            UnresolvedStepError: If the power overflows.
        """
        state, _ = self._advance(ctx)
        self._publish(ctx, float(state[0]), state)

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Commit the converged step, checking it against ``efold_limit``.

        Raises:
            ValueError: If the step size is not positive.
            UnresolvedStepError: If the converged step e-folds the power more
                than ``efold_limit`` times, or the power overflows.
        """
        state, growth = self._advance(ctx)
        if self.efold_limit is not None:
            dt = float(ctx[self.dt_key])
            if growth * dt > self.efold_limit:
                raise UnresolvedStepError(
                    float(ctx[self.reactivity_key]),
                    self.parameters.evaluate(ctx).beta_eff,
                    growth,
                    dt,
                    self.efold_limit,
                )
        self._state = state

    # -- Solving ------------------------------------------------------

    def _advance(self, ctx: Mapping[str, Any]) -> tuple[np.ndarray, float]:
        """One exact step from the committed state, and its growth rate.

        Raises:
            ValueError: If the step size is not positive.
            UnresolvedStepError: If the power overflows.
        """
        evaluated = self.parameters.evaluate(ctx)
        reactivity = float(ctx[self.reactivity_key])
        dt = float(ctx[self.dt_key])
        if dt <= 0.0:
            raise ValueError(
                f"{self._name}: {self.dt_key} must be > 0, got {dt}"
            )
        # The step is a pure function of these, so finalize_step can take
        # the converged sweep's answer rather than solve it again.
        key = (
            reactivity,
            dt,
            evaluated.beta_eff,
            evaluated.generation_time,
            evaluated.source,
            evaluated.fractions.tobytes(),
            evaluated.decay_constants.tobytes(),
            self._state.tobytes(),
        )
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        state, growth = evaluated.propagate(reactivity, self._state, dt)
        if not np.all(np.isfinite(state)):
            limit = self.efold_limit
            if limit is not None and growth * dt <= limit:
                limit = None
            raise UnresolvedStepError(
                reactivity, evaluated.beta_eff, growth, dt, limit
            )
        self._last = (key, (state, growth))
        return state, growth

    # -- State --------------------------------------------------------

    def initialise(
        self, power: float, ctx: Mapping[str, Any] | None = None
    ) -> "PointKinetics":
        """Commit the critical equilibrium at *power*.

        The precursors are put at the inventory that holds this power with
        zero reactivity, so a run that starts critical does not begin with a
        spurious transient while they fill up.

        Args:
            power: Steady power to sit at.
            ctx: State for evaluating any context-dependent parameters.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If *power* is negative.
        """
        if power < 0.0:
            raise ValueError(f"power must be >= 0, got {power}")
        self._commit_critical(power, ctx)
        return self

    def equilibrium(
        self, reactivity: float, ctx: Mapping[str, Any] | None = None
    ) -> "PointKinetics":
        """Commit the source-driven equilibrium at *reactivity*.

        Solves ``A y + s = 0``.  This is how a subcritical reactor sits: the
        source holds a finite power against a negative reactivity, at
        ``n = -S Λ / ρ``.  A critical or supercritical model has no such
        equilibrium, and :meth:`initialise` is the right call there.

        Args:
            reactivity: Δk/k, which must be negative.
            ctx: State for evaluating any context-dependent parameters.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If the reactivity is not negative, or there is no
                source to hold the power up.
        """
        evaluated = self.parameters.evaluate(ctx or {})
        if evaluated.source <= 0.0:
            raise ValueError(
                "a source-driven equilibrium needs a source; this parameter "
                "set has none, so use initialise(power) instead"
            )
        if reactivity >= 0.0:
            raise ValueError(
                f"a source-driven equilibrium exists only below critical, "
                f"got reactivity {reactivity}"
            )
        self._state = np.linalg.solve(
            evaluated.matrix(reactivity), -evaluated.source_vector()
        )
        return self

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"PointKinetics(name={self._name!r}, "
            f"groups={self.parameters.groups}, power={self.power:.6g})"
        )


#: Below this ``|x|``, :func:`_phi2` sums its series: the closed form loses
#: about ``eps / |x|`` relative there, to cancellation.
_PHI2_SERIES_BELOW = 1.0

#: Taylor coefficients of ``phi_2``, ``1 / (k + 2)!``, highest order first
#: for Horner's rule.  Twenty terms leave ``1/22! ~ 1e-21`` on ``|x| < 1``.
_PHI2_SERIES = 1.0 / np.array(
    [float(np.prod(np.arange(1, k + 3))) for k in range(19, -1, -1)]
)


def _phi1(x: np.ndarray) -> np.ndarray:
    """``(e^x - 1) / x``, accurate at small ``|x|``; *x* must be nonzero."""
    return np.expm1(x) / x


def _phi2(x: np.ndarray) -> np.ndarray:
    """``(e^x - 1 - x) / x^2``, accurate at small ``|x|``; *x* nonzero."""
    small = np.abs(x) < _PHI2_SERIES_BELOW
    series = np.polyval(_PHI2_SERIES, np.where(small, x, 0.0))
    safe = np.where(small, 1.0, x)
    closed = (np.expm1(safe) - safe) / (safe * safe)
    return np.where(small, series, closed)


#: What :class:`InversePointKinetics` assumes between two samples.
_BetweenSamples = Literal["linear_power", "constant_reactivity"]


def _import_brentq() -> Callable[..., float]:
    """scipy's ``brentq``, imported only by the mode that needs it.

    Raises:
        ImportError: If scipy is not installed, saying how to install it.
    """
    try:
        from scipy.optimize import brentq
    except ImportError as exc:
        raise ImportError(
            "between_samples='constant_reactivity' requires scipy. Install "
            'it with:  pip install "reactor-dt-tools[physics]"'
        ) from exc
    return brentq


def _bracket(
    residual: Callable[[float], float], seed: float, width: float
) -> tuple[float, float]:
    """Widen geometrically about *seed* until *residual* changes sign.

    *residual* increases with its argument, so each side widens on its own.
    Fourfold, so a seed that is badly off still costs few steps: eight
    widenings take a 1e-4 β_eff start past 6 β_eff.
    """
    low, step = seed - width, width
    while residual(low) > 0.0:
        step *= 4.0
        low = seed - step
    high, step = seed + width, width
    while residual(high) < 0.0:
        step *= 4.0
        high = seed + step
    return low, high


class InversePointKinetics(_PointKineticsState):
    """Reactivity from measured power, by inverse point kinetics.

    The inverse partner of :class:`PointKinetics`: the same parameters, the
    same state (power first, then the precursors) and the same two-phase
    contract, but it requires power and provides reactivity.  It gives the
    reactivity at every sample, during a transient as well as after it --
    unlike a stable period, which needs the slowest delayed mode (70 s at
    zero reactivity) to have died away first.

    **Reactivity is absolute Δk/k, not dollars.**  Divide by ``beta_eff``
    for dollars.

    ``between_samples`` names what is assumed about the reactor between two
    samples:

    * ``"linear_power"`` (the default): power is a straight line across the
      step.  The precursors are integrated exactly for it, at any step, and
      the reactivity is the *instantaneous* value at the end of the step,
      from the power equation with the step's slope as ``dn/dt``.  A step
      in the true reactivity that lands inside an interval puts a kink in
      the power that a straight line cannot follow, so the sample ending
      that interval is off; from the next sample on the error is a fraction
      of a percent of the step, and decays with the precursor groups.
    * ``"constant_reactivity"``: reactivity is constant across the step, as
      :class:`PointKinetics` assumes, and the result is the one reactivity
      whose exact forward step reaches the measured power.  It is written
      at the end of the step but belongs to the whole interval.  The exact
      inverse of :class:`PointKinetics`, in reactivity and in state.  Needs
      scipy, imported when the component is built.

    Reading the result:

    * There is no ``reactivity`` property.  The end-of-step reactivity needs
      the previous sample's power, which the committed state does not keep,
      so it could not be recomputed after :meth:`set_state`.  Read
      ``ctx[reactivity_key]``.
    * The first reactivity arrives with the second sample: the first one
      only sets the starting state, as a :class:`~dt_tools.core.twin.Twin`
      takes no step at its first sample either.
    * :meth:`initialize` puts the precursors in equilibrium with a constant
      past power, so the reactivity there is ``-S Λ / n0``: zero without a
      source, the source-driven equilibrium with one.

    Noise is not filtered; average the *reactivity* over a window rather
    than smoothing the power first.  For the default ``linear_power``:

    * Near critical, ``ρ ≈ β (1 - n̄/n) + Λ ṅ/n`` with ``n̄`` the
      precursor-weighted past power, so a relative power noise σ gives
      about σ β_eff of reactivity noise per sample.  The ``Λ ṅ/n`` term is
      spiky on noisy data but averages to ``Λ ln(n_end/n_start) / T`` over a
      window *T*, which is negligible.
    * That noise is linear in the power noise to first order, so averaging
      the reactivity equals smoothing the power over the same window, to a
      bias of about ``β σ²`` -- without a smoothing window to choose, or a
      lag on the transients the reactivity is meant to follow.
    * On NETL TRIGA 50 W holds (10 Hz, about 1.2 % fluctuation) that is
      0.011 β_eff per sample, and a 75 s mean with a 0.0005 β_eff spread
      and a -0.0001 β_eff bias: the same spread as smoothing the power
      first.

    Power must be finite and positive.  In a plain loop, re-initialize with
    :meth:`initialize` or :meth:`set_state` at the next good sample after a
    gap.  **In a twin, one bad sample ends the run**, so hold the last good
    power over the gap with :class:`~dt_tools.core.filters.HoldLastGood`::

        twin.add_filter(HoldLastGood("power", above=0.0, max_held=10))

    A held power looks like a constant one, so during a hold the
    reconstructed reactivity relaxes toward zero whatever the reactor is
    doing: treat it as unknown while the filter's ``power_held`` is above
    zero.  A smoothing filter is not a repair: a NaN passes straight through
    :class:`~dt_tools.core.filters.ScalarKalman`, and a dropout to zero it
    only drags down, which reads as a large negative reactivity for several
    samples.

    Example:
        Post-processing a recorded history needs no twin::

            ipk = InversePointKinetics(parameters).initialize(power[0])
            for dt, p in zip(np.diff(times), power[1:]):
                ctx = {"dt": dt, "power": p}
                ipk.execute(ctx)
                ipk.finalize_step(ctx)
                reactivity.append(ctx["rho_measured"])

    Args:
        parameters: The parameter set, evaluated from the context of each
            step and held across it.
        name: Component name.
        power_key: Context key holding the measured power.
        dt_key: Context key holding the step size, s.
        reactivity_key: Context key the reactivity is written to, Δk/k.
            ``rho_measured`` rather than ``rho_total``, which is a twin's
            modeled sum; this is reconstructed from the plant.
        precursor_key: Publish the precursor inventory under this key as
            well.  None keeps it private.
        between_samples: ``"linear_power"`` or ``"constant_reactivity"``.

    Raises:
        ValueError: If *between_samples* is neither.
        ImportError: If it is ``"constant_reactivity"`` and scipy is not
            installed.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        parameters: KineticsParameters,
        *,
        name: str = "inverse_point_kinetics",
        power_key: str = "power",
        dt_key: str = "dt",
        reactivity_key: str = "rho_measured",
        precursor_key: str | None = None,
        between_samples: _BetweenSamples = "linear_power",
    ) -> None:
        if between_samples not in get_args(_BetweenSamples):
            raise ValueError(
                f"{name}: between_samples must be one of "
                f"{list(get_args(_BetweenSamples))}, "
                f"got {between_samples!r}"
            )
        super().__init__(parameters, name, precursor_key)
        self.power_key = power_key
        self.dt_key = dt_key
        self.reactivity_key = reactivity_key
        self.between_samples = between_samples
        # The mode is chosen once, here, and scipy imported with it, so a
        # missing scipy fails at setup rather than mid-run.
        self._brentq: Callable[..., float] | None = None
        # The last linear-power step's exponential terms, and their key.
        self._exponentials: tuple[tuple, tuple[np.ndarray, ...]] | None = None
        self._step = self._linear_power_step
        if between_samples == "constant_reactivity":
            self._brentq = _import_brentq()
            self._step = self._constant_reactivity_step

    # -- Component contract ------------------------------------------

    @property
    def _output_key(self) -> str:
        """The reactivity."""
        return self.reactivity_key

    @property
    def requires(self) -> set[str]:
        """Power, the step size, and whatever the parameters read."""
        return {self.power_key, self.dt_key} | set(self.parameters.depends_on)

    def execute(self, ctx: Any) -> None:
        """Step to the measured power and publish the reactivity.

        Repeatable: it steps from the committed state and does not change
        it, so a repeated sweep gives the same reactivity.

        Raises:
            ValueError: If nothing has been committed yet, the power is not
                finite and positive, or the step size is not.
        """
        reactivity, state = self._advance(ctx)
        self._publish(ctx, reactivity, state)

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Commit the measured power and the precursors it implies.

        Raises:
            ValueError: If nothing has been committed yet, the power is not
                finite and positive, or the step size is not.
        """
        _, self._state = self._advance(ctx)

    # -- Solving ------------------------------------------------------

    def _advance(self, ctx: Mapping[str, Any]) -> tuple[float, np.ndarray]:
        """The step's reactivity, and the state at its end.

        Raises:
            ValueError: If nothing has been committed yet, the power is not
                finite and positive, or the step size is not positive.
        """
        # Only a never-set component has a zero committed power: initialize
        # and set_state refuse one.
        if self._state[0] <= 0.0:
            raise ValueError(
                f"{self._name}: there is no committed state to step from; "
                "call initialize() or set_state() first"
            )
        evaluated = self.parameters.evaluate(ctx)
        power = self._checked_power(ctx[self.power_key], self.power_key)
        dt = float(ctx[self.dt_key])
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(
                f"{self._name}: {self.dt_key} must be finite and > 0, "
                f"got {dt}"
            )
        return self._step(evaluated, power, dt)

    def _linear_power_step(
        self, evaluated: _Evaluated, power: float, dt: float
    ) -> tuple[float, np.ndarray]:
        """Power linear across the step; the reactivity at its end.

        The precursors are integrated exactly for that power, and the
        reactivity follows from the power equation, with the step's slope
        as ``dn/dt``.
        """
        start = self._state[0]
        decay, phi1, phi2 = self._exponential_terms(
            evaluated.decay_constants, dt
        )
        production = (
            evaluated.fractions * evaluated.beta_eff / evaluated.generation_time
        )
        precursors = self._state[1:] * decay + production * dt * (
            start * phi1 + (power - start) * phi2
        )
        slope = (power - start) / dt
        delayed = float(evaluated.decay_constants @ precursors)
        reactivity = evaluated.beta_eff + evaluated.generation_time * (
            slope - delayed - evaluated.source
        ) / power
        return float(reactivity), np.concatenate([[power], precursors])

    def _exponential_terms(
        self, decay_constants: np.ndarray, dt: float
    ) -> tuple[np.ndarray, ...]:
        """``e^x``, ``φ₁(x)`` and ``φ₂(x)`` at ``x = -λ dt``.

        Reused while *dt* and the decay constants are bit-equal to the last
        step's, in shape as well, as they are for evenly spaced data:
        ``φ₂``'s series is most of a step's cost.
        """
        key = (dt.hex(), decay_constants.shape, decay_constants.tobytes())
        if self._exponentials is None or self._exponentials[0] != key:
            x = -decay_constants * dt
            self._exponentials = (key, (np.exp(x), _phi1(x), _phi2(x)))
        return self._exponentials[1]

    def _constant_reactivity_step(
        self, evaluated: _Evaluated, power: float, dt: float
    ) -> tuple[float, np.ndarray]:
        """The one constant reactivity whose exact step reaches *power*.

        The forward power at the end of the step rises monotonically from 0
        to infinity with the reactivity, so the root is unique.  The bracket
        starts at the linear-power reactivity for the same step, and an
        overflowing forward step counts as too high.
        """
        seed, _ = self._linear_power_step(evaluated, power, dt)

        def residual(reactivity: float) -> float:
            """Forward power at the end of the step, less the measured."""
            state, _ = evaluated.propagate(reactivity, self._state, dt)
            if not np.all(np.isfinite(state)):
                return np.inf
            return float(state[0]) - power

        # 1e-4 β_eff: the linear-power seed is within about 2e-5 β_eff on
        # smooth 1 Hz data, so the first bracket usually holds. A step inside
        # the interval puts it further off, and _bracket widens.
        low, high = _bracket(residual, seed, 1e-4 * evaluated.beta_eff)
        reactivity = float(self._brentq(residual, low, high, xtol=1e-15))
        state, _ = evaluated.propagate(reactivity, self._state, dt)
        return reactivity, np.concatenate([[power], state[1:]])

    def _checked_power(self, power: Any, label: str) -> float:
        """*power* as a float, which must be finite and positive.

        Raises:
            ValueError: If it is not, naming *label*.
        """
        value = float(power)
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(
                f"{self._name}: {label} must be finite and > 0, got {value}"
            )
        return value

    # -- State --------------------------------------------------------

    def initialize(
        self, power: float, ctx: Mapping[str, Any] | None = None
    ) -> "InversePointKinetics":
        """Commit precursors in equilibrium with a constant past *power*.

        Args:
            power: The power held before the first sample.
            ctx: State for evaluating any context-dependent parameters.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If *power* is not finite and positive.
        """
        self._commit_critical(self._checked_power(power, "power"), ctx)
        return self

    def set_state(self, state: Sequence[float]) -> Self:
        """Replace the committed state, for a restart.

        Args:
            state: Power first, then one entry per precursor group.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If the length does not match the group count, or the
                power is not finite and positive.
        """
        values = self._checked_state(state)
        self._checked_power(values[0], "the state's power")
        self._state = values
        return self

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"InversePointKinetics(name={self._name!r}, "
            f"groups={self.parameters.groups}, "
            f"between_samples={self.between_samples!r}, "
            f"power={self.power:.6g})"
        )
