"""The steady and time-dependent multigroup components."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from dt_tools.components.kinetics import (
    DelayedNeutronData,
    PromptCriticalError,
)
from dt_tools.components.multigroup.cross_sections import (
    MultigroupCrossSections,
)
from dt_tools.components.multigroup.errors import (
    StepTooLargeError,
    SubcriticalRequiredError,
)
from dt_tools.components.multigroup.operators import _growth_rate, _Operators
from dt_tools.components.multigroup.shapes import _broadcast, _vector
from dt_tools.components.parameters import (
    Parameter,
    ParameterLike,
    as_parameter,
)
from dt_tools.core.checkpoint import _Fixed
from dt_tools.core.component import Component

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


class MultigroupBalance(Component):
    """Steady multiplication factor and flux spectrum, from the group balance.

    Stateless: the steady balance is a function of the state and nothing
    else, so there is nothing to advance and no ``finalize_step``.  That also
    makes it safe anywhere in a coupled group -- repeating a sweep at the same
    state returns the same answer by construction.

    The flux it publishes is a *spectrum*, normalised to a total the caller
    chooses.  An eigenvalue problem fixes the shape and says nothing about
    the amplitude, so the level has to come from somewhere else -- a power
    normalisation, or :class:`MultigroupKinetics` if the amplitude is itself
    being solved for.

    Example:
        >>> balance = MultigroupBalance(two_group, reactivity_key="rho_core")
        >>> twin.add(balance)

    Args:
        cross_sections: The group constants.
        name: Component name.
        k_key: Context key the multiplication factor is written to.
        flux_key: Context key the flux spectrum is written to.
        reactivity_key: Also publish ``(k - 1) / k`` under this key, which is
            the Δk/k that
            :class:`~dt_tools.components.kinetics.PointKinetics` expects.
            None keeps it out of the context.
        power_key: Constrain the flux to the power held under this key.
            Power is a *constraint* on a steady solve -- the eigenvalue
            problem fixes only the spectrum, and imposing a power is what
            fixes its amplitude -- so this key goes in ``requires``.  Needs
            ``kappa_fission`` on the cross sections.  None leaves the
            amplitude to *normalisation*, which is right when the balance is
            being used for *k* and the spectrum alone.
        normalisation: Total the published flux is scaled to sum to.  May
            itself depend on the state.  Mutually exclusive with
            *power_key*.  None means not given: a total of one without
            *power_key*, and with it the attribute stays None.

    Raises:
        TypeError: If *normalisation* is not a number, sequence, callable or
            :class:`~dt_tools.components.parameters.Parameter`.
        ValueError: If both a power constraint and a flux normalisation are
            given, or if a power constraint is asked for without an energy
            release to convert it.
    """

    configuration_attrs = (
        "cross_sections", "k_key", "flux_key", "reactivity_key", "power_key",
        "normalisation",
    )

    def __init__(  # pylint: disable=too-many-arguments
        self,
        cross_sections: MultigroupCrossSections,
        *,
        name: str = "multigroup_balance",
        k_key: str = "k_eff",
        flux_key: str = "flux",
        reactivity_key: str | None = None,
        power_key: str | None = None,
        normalisation: ParameterLike | None = None,
    ) -> None:
        if power_key is not None:
            if normalisation is not None:
                raise ValueError(
                    "give either power_key or normalisation, not both: a "
                    "power constraint already fixes the amplitude"
                )
            if cross_sections.kappa_fission is None:
                raise ValueError(
                    "normalising to a power needs an energy release; pass "
                    "kappa_fission= to MultigroupCrossSections, or drop "
                    "power_key to normalise on total flux instead"
                )
        self.cross_sections = cross_sections
        self._name = str(name)
        self.k_key = k_key
        self.flux_key = flux_key
        self.reactivity_key = reactivity_key
        self.power_key = power_key
        self.normalisation = (
            None
            if power_key is not None
            else as_parameter(1.0 if normalisation is None else normalisation)
        )

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """The power constraint or what the normalisation reads, plus what
        the cross sections read."""
        keys = set(self.cross_sections.depends_on)
        if self.power_key is None:
            keys |= set(self._normalisation.depends_on)
        else:
            keys.add(self.power_key)
        return keys

    @property
    def provides(self) -> set[str]:
        """The eigenvalue, the spectrum, and the reactivity if asked for."""
        keys = {self.k_key, self.flux_key}
        if self.reactivity_key is not None:
            keys.add(self.reactivity_key)
        return keys

    @property
    def _normalisation(self) -> Parameter:
        """The normalisation, a total of one when none was given, as for a
        balance whose power constraint was dropped after construction."""
        if self.normalisation is None:
            return as_parameter(1.0)
        return self.normalisation

    def execute(self, ctx: Any) -> None:
        """Solve the balance and publish the eigenvalue and spectrum.

        Raises:
            ValueError: If the reactivity was asked for but the medium does
                not multiply, leaving ``(k - 1) / k`` undefined.
        """
        operators = self.cross_sections.evaluate(ctx)
        k_eff, shape = operators.solve()
        ctx[self.k_key] = k_eff
        if self.power_key is None:
            ctx[self.flux_key] = shape * float(self._normalisation(ctx))
        else:
            ctx[self.flux_key] = operators.scale_to_power(
                shape, float(ctx[self.power_key])
            )
        if self.reactivity_key is not None:
            if k_eff <= 0.0:
                raise ValueError(
                    f"{self._name}: k_eff={k_eff:.6g}, so reactivity "
                    "(k-1)/k is undefined; this medium does not multiply"
                )
            ctx[self.reactivity_key] = (k_eff - 1.0) / k_eff

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"MultigroupBalance(name={self._name!r}, "
            f"groups={self.cross_sections.groups})"
        )


# Sixteen attributes, and each is a distinct piece of configuration: two
# operators' worth of parameters, five context keys, and three numerical
# controls. Bundling them into holders purely to satisfy the count would
# add an abstraction nothing else uses.
class MultigroupKinetics(Component):  # pylint: disable=too-many-instance-attributes
    """Time-dependent multigroup flux with delayed precursors.

    Advances the ``(G + N)`` system by implicit Euler, optionally in
    substeps.  Implicit because the prompt modes are stiff: neutron speeds
    span four orders of magnitude between a fast and a thermal group, so the
    prompt lifetimes do too, and an explicit scheme would be pinned to the
    fastest of them.

    Two-phase, as any stateful component: ``execute`` solves from the
    *committed* state without touching it, so repeating a Gauss-Seidel sweep
    at the same state gives the same flux; ``finalize_step`` commits.

    The cross sections' context keys land in ``requires``, **not**
    ``finalizes_from``, for the same reason
    :class:`~dt_tools.components.kinetics.PointKinetics` does it: the flux
    has to respond within the step, so if a buckling depends on a rod
    position this genuinely needs that position first.

    Two guards, checked at different times and for different reasons:

    * Prompt criticality, once per step in ``finalize_step``.  It is a
      statement about the converged physics, so a transient overshoot
      part-way through an iteration should not abort a model that settles
      below the limit.
    * The step size, on *every* solve.  Past ``dt * omega = 1`` the answer is
      not merely inaccurate but meaningless, and feeding a meaningless flux
      into a coupled iteration is worse than failing, so this one does not
      wait for convergence.

    Example:
        >>> kinetics = MultigroupKinetics(
        ...     two_group, U235_THERMAL_6GROUP, beta_eff=0.0070
        ... ).initialise(total_flux=1.0e13)
        >>> twin.add(kinetics)

    Args:
        cross_sections: The group constants.  Must carry ``velocities``.
        data: Precursor group structure and default per-group values.
        beta_eff: Total delayed neutron fraction, Δk/k.
        fractions: Override for the relative per-group fractions.
        decay_constants: Override for the per-group decay constants, 1/s.
        delayed_spectrum: Emission spectrum, ``(G,)`` shared across precursor
            groups or ``(N, G)`` per group.  Defaults to the prompt fission
            spectrum, which is the usual approximation.
        source: External neutron source per group.  A scalar spreads to
            every group, so the default of zero means no source.
        name: Component name.
        dt_key: Context key holding the step size, s.
        flux_key: Context key the flux is written to.
        power_key: Context key the thermal power is written to.  Power is
            *part of the solution* here, not a constraint: the amplitude is
            what the transient solves for.  Needs ``kappa_fission`` on the
            cross sections; set to None for a set that has none.
        fission_source_key: Also publish ``nu_sig_f^T phi``, the neutron
            production rate, under this key.  That is neutrons rather than
            joules, and is the more useful driver for a poison chain.
        precursor_key: Publish the precursor inventory under this key as
            well.  None keeps it private, which is usually right -- it is
            state, not an output.
        substeps: Implicit-Euler substeps per call.
        guard_prompt_critical: Raise
            :class:`~dt_tools.components.kinetics.PromptCriticalError` when
            the converged ``k (1 - beta)`` reaches one.
        step_limit: Largest ``substep * omega`` allowed.  The default of one
            is the singularity itself, so this rejects only meaningless
            answers; tighten it if you want accuracy policed too.  Compare
            ``efold_limit`` on
            :class:`~dt_tools.components.kinetics.PointKinetics`: both cap
            e-folds per step, but this one is checked before each
            implicit-Euler substep, for its singularity, and that one after
            an exact solve, for the feedback coupling.

    Raises:
        ValueError: If *substeps* is less than one, *step_limit* is not
            positive, or the cross sections carry no neutron speeds, or a
            power was asked for without an energy release to convert it.
    """

    state_attrs = ("_state",)
    configuration_attrs = (
        "beta_eff", "fractions", "decay_constants", "delayed_spectrum",
        "source", "dt_key", "flux_key", "power_key", "fission_source_key",
        "precursor_key", "substeps", "guard_prompt_critical", "step_limit",
    )

    cross_sections = _Fixed("The group constants.")
    data = _Fixed("Precursor group structure and default per-group values.")

    def __init__(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        cross_sections: MultigroupCrossSections,
        data: DelayedNeutronData,
        *,
        beta_eff: ParameterLike,
        fractions: ParameterLike | None = None,
        decay_constants: ParameterLike | None = None,
        delayed_spectrum: ParameterLike | None = None,
        source: ParameterLike = 0.0,
        name: str = "multigroup_kinetics",
        dt_key: str = "dt",
        flux_key: str = "flux",
        power_key: str | None = "power",
        fission_source_key: str | None = None,
        precursor_key: str | None = None,
        substeps: int = 1,
        guard_prompt_critical: bool = True,
        step_limit: float = 1.0,
    ) -> None:
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")
        if step_limit <= 0.0:
            raise ValueError(f"step_limit must be > 0, got {step_limit}")
        if cross_sections.velocities is None:
            raise ValueError(
                "a time-dependent solve needs neutron speeds; pass "
                "velocities= to MultigroupCrossSections"
            )
        if power_key is not None and cross_sections.kappa_fission is None:
            raise ValueError(
                "reporting a power needs an energy release; pass "
                "kappa_fission= to MultigroupCrossSections, or power_key="
                "None to publish only the flux"
            )
        self._cross_sections = cross_sections
        self._data = data
        self.beta_eff = as_parameter(beta_eff)
        self.fractions = as_parameter(
            data.fractions if fractions is None else fractions
        )
        self.decay_constants = as_parameter(
            data.decay_constants if decay_constants is None else decay_constants
        )
        self.delayed_spectrum = (
            None if delayed_spectrum is None else as_parameter(delayed_spectrum)
        )
        self.source = as_parameter(source)
        self._name = str(name)
        self.dt_key = dt_key
        self.flux_key = flux_key
        self.power_key = power_key
        self.fission_source_key = fission_source_key
        self.precursor_key = precursor_key
        self.substeps = int(substeps)
        self.guard_prompt_critical = bool(guard_prompt_critical)
        self.step_limit = float(step_limit)
        self._state = np.zeros(cross_sections.groups + data.groups)

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """The step size, and whatever any parameter reads."""
        keys = {self.dt_key} | set(self.cross_sections.depends_on)
        for parameter in (
            self.beta_eff,
            self.fractions,
            self.decay_constants,
            self.source,
        ):
            keys |= set(parameter.depends_on)
        if self.delayed_spectrum is not None:
            keys |= set(self.delayed_spectrum.depends_on)
        return keys

    @property
    def provides(self) -> set[str]:
        """The flux and power, plus whichever diagnostics were asked for."""
        keys = {self.flux_key}
        if self.power_key is not None:
            keys.add(self.power_key)
        if self.fission_source_key is not None:
            keys.add(self.fission_source_key)
        if self.precursor_key is not None:
            keys.add(self.precursor_key)
        return keys

    def execute(self, ctx: Any) -> None:
        """Advance one step from the committed state and publish the flux.

        Repeatable: it reads the committed state and does not change it.
        """
        state = self._advance(ctx)
        groups = self.cross_sections.groups
        flux = state[:groups].copy()
        ctx[self.flux_key] = flux
        if self.power_key is not None or self.fission_source_key is not None:
            operators = self.cross_sections.evaluate(ctx)
            if self.power_key is not None:
                ctx[self.power_key] = operators.power(flux)
            if self.fission_source_key is not None:
                ctx[self.fission_source_key] = operators.fission_source(flux)
        if self.precursor_key is not None:
            ctx[self.precursor_key] = state[groups:].copy()

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Commit the converged step, checking for prompt criticality.

        Raises:
            PromptCriticalError: If the converged prompt multiplication has
                reached one and the guard is on.
        """
        if self.guard_prompt_critical:
            operators = self.cross_sections.evaluate(ctx)
            beta_eff, _, _, _ = self._delayed(ctx, operators)
            if operators.prompt_multiplication(beta_eff) >= 1.0:
                k_eff, _ = operators.solve()
                raise PromptCriticalError((k_eff - 1.0) / k_eff, beta_eff)
        self._state = self._advance(ctx)

    # -- Parameters ---------------------------------------------------

    def _delayed(
        self, ctx: Mapping[str, Any], operators: "_Operators"
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate and validate the delayed neutron parameters.

        Args:
            ctx: The model state.
            operators: Used for the default delayed spectrum, which is the
                prompt one.

        Returns:
            ``(beta_eff, fractions, decay_constants, delayed_spectrum)`` with
            the fractions renormalised and the spectrum ``(N, G)``.

        Raises:
            ValueError: If a value is unphysical or the wrong width.
        """
        groups = self.cross_sections.groups
        precursors = self.data.groups
        beta_eff = float(self.beta_eff(ctx))
        fractions = _vector("fractions", self.fractions(ctx), precursors)
        decay_constants = _vector(
            "decay_constants", self.decay_constants(ctx), precursors
        )
        if not 0.0 < beta_eff < 1.0:
            raise ValueError(
                f"beta_eff must be between 0 and 1, got {beta_eff}"
            )
        for label, values in (
            ("fractions", fractions),
            ("decay_constants", decay_constants),
        ):
            if np.any(values <= 0.0):
                raise ValueError(
                    f"every entry of {label} must be > 0, got "
                    f"{values.tolist()}"
                )

        if self.delayed_spectrum is None:
            spectrum = np.tile(operators.chi, (precursors, 1))
        else:
            raw = np.asarray(self.delayed_spectrum(ctx), dtype=float)
            if raw.shape == (groups,):
                spectrum = np.tile(raw, (precursors, 1))
            elif raw.shape == (precursors, groups):
                spectrum = raw
            else:
                raise ValueError(
                    f"delayed_spectrum must be {groups} values or "
                    f"{precursors} x {groups}, got shape {raw.shape}"
                )
            if np.any(spectrum < 0.0):
                raise ValueError(
                    f"every entry of delayed_spectrum must be >= 0, got "
                    f"{spectrum.tolist()}"
                )
            totals = spectrum.sum(axis=1)
            if np.any(totals <= 0.0):
                raise ValueError(
                    "every row of delayed_spectrum must put neutrons "
                    f"somewhere, got row sums {totals.tolist()}"
                )
            spectrum = spectrum / totals[:, None]

        # Renormalised on every evaluation, because a state-dependent
        # override has no other opportunity: beta_eff carries the magnitude,
        # so the fractions must only carry the distribution.
        return beta_eff, fractions / fractions.sum(), decay_constants, spectrum

    def _system(
        self, ctx: Mapping[str, Any]
    ) -> tuple["_Operators", np.ndarray, np.ndarray]:
        """The operators, the generator and the driving vector at *ctx*."""
        operators = self.cross_sections.evaluate(ctx)
        beta_eff, fractions, decay_constants, spectrum = self._delayed(
            ctx, operators
        )
        generator = operators.generator(
            beta_eff=beta_eff,
            fractions=fractions,
            decay_constants=decay_constants,
            delayed_spectrum=spectrum,
        )
        source = operators.source_vector(
            _broadcast("source", self.source(ctx), self.cross_sections.groups),
            self.data.groups,
        )
        return operators, generator, source

    # -- Solving ------------------------------------------------------

    def _advance(self, ctx: Mapping[str, Any]) -> np.ndarray:
        """One step of implicit Euler, in ``substeps`` pieces.

        Raises:
            ValueError: If the step size is not positive.
            StepTooLargeError: If a substep would reach the singularity.
        """
        _, generator, source = self._system(ctx)
        dt = float(ctx[self.dt_key])
        if dt <= 0.0:
            raise ValueError(
                f"{self._name}: {self.dt_key} must be > 0, got {dt}"
            )

        step = dt / self.substeps
        growth = _growth_rate(generator)
        if growth > 0.0 and step * growth >= self.step_limit:
            needed = int(math.floor(dt * growth / self.step_limit)) + 1
            raise StepTooLargeError(step, growth, needed)

        operator = np.eye(generator.shape[0]) - step * generator
        state = self._state
        for _ in range(self.substeps):
            state = np.linalg.solve(operator, state + step * source)
        return state

    # -- State --------------------------------------------------------

    @property
    def state(self) -> np.ndarray:
        """A copy of the committed state: the flux, then the precursors."""
        return self._state.copy()

    @property
    def flux(self) -> np.ndarray:
        """A copy of the committed flux spectrum."""
        return self._state[: self.cross_sections.groups].copy()

    @property
    def precursors(self) -> np.ndarray:
        """A copy of the committed precursor inventory."""
        return self._state[self.cross_sections.groups :].copy()

    def initialise(
        self, total_flux: float = 1.0, ctx: Mapping[str, Any] | None = None
    ) -> "MultigroupKinetics":
        """Commit the critical equilibrium at *total_flux*.

        The flux is put at the eigenvalue problem's spectrum, scaled to sum
        to *total_flux*, and the precursors at the inventory that balances
        it, so a run that starts critical does not begin with a spurious
        transient while they fill up.  That balance is exact only at
        ``k = 1``; away from critical there will be a real transient, which
        is the honest answer rather than a defect.

        Args:
            total_flux: What the committed flux should sum to.
            ctx: State for evaluating any context-dependent parameters.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If *total_flux* is negative.
        """
        if total_flux < 0.0:
            raise ValueError(f"total_flux must be >= 0, got {total_flux}")
        state = ctx or {}
        operators = self.cross_sections.evaluate(state)
        beta_eff, fractions, decay_constants, _ = self._delayed(
            state, operators
        )
        _, shape = operators.solve()
        flux = shape * float(total_flux)
        self._state = np.concatenate(
            [
                flux,
                operators.equilibrium_precursors(
                    flux,
                    beta_eff=beta_eff,
                    fractions=fractions,
                    decay_constants=decay_constants,
                ),
            ]
        )
        return self

    def equilibrium(
        self, ctx: Mapping[str, Any] | None = None
    ) -> "MultigroupKinetics":
        """Commit the source-driven equilibrium.

        Solves ``J u + s = 0``.  This is how a subcritical assembly with a
        startup source sits: the source holds a finite flux against a
        negative reactivity.

        Args:
            ctx: State for evaluating any context-dependent parameters.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If there is no source to hold the flux up.
            SubcriticalRequiredError: If the system is at or above critical.
        """
        state = ctx or {}
        operators, generator, source = self._system(state)
        if not np.any(source > 0.0):
            raise ValueError(
                "a source-driven equilibrium needs a source; this component "
                "has none, so use initialise(total_flux) instead"
            )
        k_eff, _ = operators.solve()
        if k_eff >= 1.0:
            raise SubcriticalRequiredError(k_eff)
        self._state = np.linalg.solve(generator, -source)
        return self

    def set_state(self, state: Sequence[float]) -> "MultigroupKinetics":
        """Replace the committed state, for a restart.

        Args:
            state: The flux, then one entry per precursor group.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If the length does not match the group counts.
        """
        values = np.asarray(state, dtype=float).ravel()
        expected = self.cross_sections.groups + self.data.groups
        if values.size != expected:
            raise ValueError(
                f"state has {values.size} entries but this model has "
                f"{self.cross_sections.groups} energy groups and "
                f"{self.data.groups} precursor groups, so it needs {expected}"
            )
        self._state = values.copy()
        return self

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"MultigroupKinetics(name={self._name!r}, "
            f"groups={self.cross_sections.groups}, "
            f"precursors={self.data.groups})"
        )
