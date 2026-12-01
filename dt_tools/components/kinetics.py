"""Point kinetics with externally supplied parameters and any group count.

The point kinetics equations, for *N* precursor groups:

.. math::

    \\frac{dn}{dt} &= \\frac{\\rho - \\beta}{\\Lambda} n
                    + \\sum_i \\lambda_i C_i + S \\\\
    \\frac{dC_i}{dt} &= \\frac{\\beta_i}{\\Lambda} n - \\lambda_i C_i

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

===========================  =================================================
:class:`DelayedNeutronData`  Per-group fractions and decay constants.
:class:`KineticsParameters`  Those, plus β_eff, Λ and any neutron source.
:class:`PointKinetics`       The component.
===========================  =================================================

Requires numpy::

    pip install dt_tools[physics]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from dt_tools.components.parameters import ParameterLike, as_parameter
from dt_tools.core.checkpoint import Checkpointable
from dt_tools.core.component import Component

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        "pip install dt_tools[physics]"
    ) from exc


__all__ = [
    "U235_THERMAL_6GROUP",
    "DelayedNeutronData",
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
    e-folds more than ``step_limit`` times before feedback sees it.

    Attributes:
        reactivity: The reactivity of the step, Δk/k.
        beta_eff: The delayed fraction.
        growth_rate: The asymptotic growth rate at that reactivity, 1/s.
        dt: The step size, s.
        step_limit: The limit on ``growth_rate * dt``, or None if the step
            overflowed within it, or with no limit set.
    """

    def __init__(
        self,
        reactivity: float,
        beta_eff: float,
        growth_rate: float,
        dt: float,
        step_limit: float | None,
    ) -> None:
        self.reactivity = reactivity
        self.beta_eff = beta_eff
        self.growth_rate = growth_rate
        self.dt = dt
        self.step_limit = step_limit
        efolds = growth_rate * dt
        if step_limit is None:
            efolds_text = f"{efolds:.4g}"
            advice = "The power overflowed; take a smaller dt."
        else:
            efolds_text = _above(efolds, step_limit)
            advice = (
                f"That is past step_limit={step_limit:.3g}. Take dt <= "
                f"{_round_down(step_limit / growth_rate)} s, or "
                "step_limit=None if the reactivity really is constant across "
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
        the total delayed neutron *holdback* -- the steady-state precursor
        inventory per unit power -- unchanged.  Preserving that rather than
        the arithmetic mean is what makes a one-group model track the
        long-term behaviour of the multigroup one.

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


#: Six-group delayed neutron data for U-235 thermal fission, matching
#: ``rom_refactor/dt_config.py``.  Precursors, longest-lived first: Br-87,
#: I-137, Br-89, I-138, Br-90, Br-91.
#:
#: There is deliberately no eight-group set here.  The solver does not care
#: how many groups there are, so pass your own::
#:
#:     DelayedNeutronData(fractions, decay_constants, name="my 8-group set")
#:
#: rather than have this module carry constants it cannot source.
U235_THERMAL_6GROUP = DelayedNeutronData(
    fractions=[0.038, 0.213, 0.188, 0.407, 0.128, 0.026],
    decay_constants=[1.27e-2, 3.18e-2, 1.16e-1, 3.11e-1, 1.40e0, 3.87e0],
    name="U-235 thermal, 6 group",
)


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

    Raises:
        TypeError: If a parameter is not a number, sequence, callable or
            :class:`~dt_tools.components.parameters.Parameter`.
    """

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
        self.beta_eff = as_parameter(beta_eff)
        self.generation_time = as_parameter(generation_time)
        self.source = as_parameter(source)
        self.fractions = as_parameter(
            data.fractions if fractions is None else fractions
        )
        self.decay_constants = as_parameter(
            data.decay_constants if decay_constants is None else decay_constants
        )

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
        for parameter in (
            self.beta_eff,
            self.generation_time,
            self.source,
            self.fractions,
            self.decay_constants,
        ):
            keys = keys | parameter.depends_on
        return keys

    def evaluate(self, ctx: Mapping[str, Any]) -> "_Evaluated":
        """Evaluate every parameter against *ctx*.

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
        return _Evaluated(
            beta_eff=beta_eff,
            generation_time=generation_time,
            source=source,
            fractions=fractions / fractions.sum(),
            decay_constants=decay_constants,
        )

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
        """Steady-state precursor inventory at *power* and zero reactivity.

        From ``dC_i/dt = 0``, so ``C_i = beta_i * n / (lambda_i * Lambda)``.
        """
        return (
            self.fractions
            * self.beta_eff
            * power
            / (self.decay_constants * self.generation_time)
        )


class PointKinetics(Component):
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
    steps.  Through $1 the growth rate climbs from delayed-neutron to prompt
    timescales -- for a TRIGA, 7.5/s at $1 and 150/s at $2 -- and the step
    must shrink to match: ``step_limit`` caps the e-folds of power per step
    and raises :class:`UnresolvedStepError` beyond it.  The limit is checked
    once per step, in ``finalize_step``, so a transient overshoot part-way
    through an iteration does not abort a model that converges within it.  A
    power that overflows is no use to any sweep, so that raises wherever it
    happens.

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
        step_limit: Largest ``growth_rate * dt`` a converged step may take.
            None removes the limit, for a reactivity that really is constant;
            an overflowing step raises regardless.  Not the ``step_limit`` of
            :class:`~dt_tools.components.multigroup.MultigroupKinetics`: both
            cap e-folds per step, but that one guards implicit Euler's
            singularity before the solve, and this one guards the feedback
            coupling after an exact solve.

    Raises:
        ValueError: If *step_limit* is not positive.
    """

    state_attrs = ("_state",)

    def __init__(  # pylint: disable=too-many-arguments
        self,
        parameters: KineticsParameters,
        *,
        name: str = "point_kinetics",
        reactivity_key: str = "rho_total",
        dt_key: str = "dt",
        power_key: str = "power",
        precursor_key: str | None = None,
        step_limit: float | None = 1.0,
    ) -> None:
        if step_limit is not None and step_limit <= 0.0:
            raise ValueError(f"step_limit must be > 0, got {step_limit}")
        self.parameters = parameters
        self._name = str(name)
        self.reactivity_key = reactivity_key
        self.dt_key = dt_key
        self.power_key = power_key
        self.precursor_key = precursor_key
        self.step_limit = None if step_limit is None else float(step_limit)
        self._state = np.zeros(parameters.groups + 1)
        self._last: tuple[tuple, tuple[np.ndarray, float]] | None = None

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """Reactivity, the step size, and whatever the parameters read."""
        return {self.reactivity_key, self.dt_key} | set(
            self.parameters.depends_on
        )

    @property
    def provides(self) -> set[str]:
        """The power, and the precursors if asked for."""
        keys = {self.power_key}
        if self.precursor_key is not None:
            keys.add(self.precursor_key)
        return keys

    def execute(self, ctx: Any) -> None:
        """Advance one step from the committed state and publish the power.

        Repeatable: it reads the committed inventory and does not change it,
        so a repeated sweep at the same reactivity returns the same power.

        Raises:
            ValueError: If the step size is not positive.
            UnresolvedStepError: If the power overflows.
        """
        state, _ = self._advance(ctx)
        ctx[self.power_key] = float(state[0])
        if self.precursor_key is not None:
            ctx[self.precursor_key] = state[1:].copy()

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Commit the converged step, checking it against ``step_limit``.

        Raises:
            ValueError: If the step size is not positive.
            UnresolvedStepError: If the converged step e-folds the power more
                than ``step_limit`` times, or the power overflows.
        """
        state, growth = self._advance(ctx)
        if self.step_limit is not None:
            dt = float(ctx[self.dt_key])
            if growth * dt > self.step_limit:
                raise UnresolvedStepError(
                    float(ctx[self.reactivity_key]),
                    self.parameters.evaluate(ctx).beta_eff,
                    growth,
                    dt,
                    self.step_limit,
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
            limit = self.step_limit
            if limit is not None and growth * dt <= limit:
                limit = None
            raise UnresolvedStepError(
                reactivity, evaluated.beta_eff, growth, dt, limit
            )
        self._last = (key, (state, growth))
        return state, growth

    # -- State --------------------------------------------------------

    @property
    def state(self) -> np.ndarray:
        """A copy of the committed state: power first, then the precursors."""
        return self._state.copy()

    @property
    def power(self) -> float:
        """The committed power."""
        return float(self._state[0])

    def initialise(
        self, power: float, ctx: Mapping[str, Any] | None = None
    ) -> "PointKinetics":
        """Commit the critical steady state at *power*.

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
        evaluated = self.parameters.evaluate(ctx or {})
        self._state = np.concatenate(
            [[float(power)], evaluated.critical_precursors(power)]
        )
        return self

    def equilibrium(
        self, reactivity: float, ctx: Mapping[str, Any] | None = None
    ) -> "PointKinetics":
        """Commit the source-driven steady state at *reactivity*.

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

    def set_state(self, state: Sequence[float]) -> "PointKinetics":
        """Replace the committed state, for a restart.

        Args:
            state: Power first, then one entry per precursor group.

        Returns:
            Self, for chaining.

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
        self._state = values.copy()
        return self

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"PointKinetics(name={self._name!r}, "
            f"groups={self.parameters.groups}, power={self.power:.6g})"
        )
