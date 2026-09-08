"""Null transients, and transitions bounded by steady-state solutions.

A different kind of verification from ``test_verification.py``, which
compares against exact solutions.  Here the exact solutions are only used
at the *ends*: a model that is not being driven must not move, and a model
driven from one steady state to another must start at the first, finish at
the second, and never leave the interval between them.

That is checkable without a closed form for the transient itself, and it
catches what endpoint comparisons cannot -- an overshoot, a sign error in a
conductance, a hysteresis that leaves a round trip short of where it began.
"""

import sys

import numpy as np
import pytest

from dt_tools.components import (
    KineticsParameters,
    PointKinetics,
    U235_THERMAL_6GROUP,
)
from tests.reference import (
    BETA,
    DECAY,
    FRACTIONS,
    GENERATION,
    kinetics_matrix,
    source_equilibrium,
)


def source_kinetics(reactivity: float) -> PointKinetics:
    """A subcritical reactor held up by its source, at equilibrium."""
    from tests.reference import SOURCE

    return PointKinetics(
        KineticsParameters(
            U235_THERMAL_6GROUP, beta_eff=BETA, generation_time=GENERATION,
            source=SOURCE,
        ),
        guard_prompt_critical=False,
    ).equilibrium(reactivity)





class TestPointKineticsNullTransient:
    """A model that is not being driven must not move.

    The sharpest form of this is that it must not move *at any step size*.
    Implicit Euler solves ``(I - dt A) x_new = x + dt S``, and at a state
    where ``A x + S = 0`` that returns ``x`` identically, however large dt
    is -- so a null transient that decays away for large steps is a bug in
    the balance rather than discretisation error.

    In floating point it drifts anyway, by roundoff in the solve, and the
    bound on that is the conditioning of ``I - dt A``.  Since ``A`` carries
    ``1/Lambda ~ 2e4`` on its diagonal the condition number grows linearly
    in dt -- about 2.7e6 at dt = 1e4 -- so the tolerance is written against
    the conditioning instead of being picked.  Asserting a flat tolerance
    here would either fail at large dt or be vacuous at small.
    """

    #: Roundoff allowance, in units of eps * cond.  The observed drift over
    #: 200 steps runs an order of magnitude under this at every step size.
    SLACK = 100.0

    def roundoff_bound(self, reactivity: float, dt: float) -> float:
        """The relative drift attributable to the solve, at this step."""
        conditioning = np.linalg.cond(
            np.eye(len(FRACTIONS) + 1) - dt * kinetics_matrix(reactivity)
        )
        return self.SLACK * sys.float_info.epsilon * conditioning

    @pytest.mark.parametrize("dt", [1e-3, 1e-1, 1.0, 1e2, 1e4])
    def test_critical_equilibrium_holds_at_any_step(self, dt) -> None:
        """Zero reactivity, no source: fixed to the conditioning bound."""
        component = PointKinetics(
            KineticsParameters(U235_THERMAL_6GROUP, beta_eff=BETA,
                               generation_time=GENERATION),
        ).initialise(power=1.0e5)
        ctx = {"rho_total": 0.0, "dt": dt}
        for _ in range(200):
            component.execute(ctx)
            component.finalize_step(ctx)
        drift = abs(ctx["power"] / 1.0e5 - 1.0)
        assert drift < self.roundoff_bound(0.0, dt)

    @pytest.mark.parametrize("dt", [1e-3, 1e-1, 1.0, 1e2, 1e4])
    def test_source_equilibrium_holds_at_any_step(self, dt) -> None:
        """And the subcritical case, where the source does the holding."""
        reactivity = -2.0 * BETA
        component = source_kinetics(reactivity)
        expected = source_equilibrium(reactivity)
        ctx = {"rho_total": reactivity, "dt": dt}
        for _ in range(200):
            component.execute(ctx)
            component.finalize_step(ctx)
        drift = abs(ctx["power"] / expected - 1.0)
        assert drift < self.roundoff_bound(reactivity, dt)

    @pytest.mark.parametrize("dollars", [-0.5, -2.0, -9.45])
    def test_the_equilibrium_is_the_closed_form(self, dollars) -> None:
        """``equilibrium`` must land on -S Lambda / rho, not near it."""
        reactivity = dollars * BETA
        component = source_kinetics(reactivity)
        assert component.state[0] == pytest.approx(
            source_equilibrium(reactivity), rel=1e-12
        )

    def test_precursors_are_in_balance_at_the_equilibrium(self) -> None:
        """``C_i = beta_i n / (lambda_i Lambda)`` at the same state."""
        reactivity = -2.0 * BETA
        state = source_kinetics(reactivity).state
        expected = FRACTIONS * BETA * state[0] / (DECAY * GENERATION)
        assert state[1:] == pytest.approx(expected, rel=1e-12)


class TestPointKineticsBetweenSteadyStates:
    """A transition is bounded by the two states it runs between.

    Both ends have the closed form ``-S Lambda / rho``, so the transient
    needs no exact solution of its own to be checked: it must start at one,
    finish at the other, and never leave the interval between them.  That
    catches an overshoot or a sign error that a start-and-end comparison
    alone would miss.
    """

    @staticmethod
    def march(component, schedule, dt: float) -> list:
        """Integrate over a reactivity schedule, returning the power trace."""
        trace = []
        for reactivity in schedule:
            ctx = {"rho_total": reactivity, "dt": dt}
            component.execute(ctx)
            component.finalize_step(ctx)
            trace.append(ctx["power"])
        return trace

    @pytest.mark.parametrize("first,second", [(-1.0, -3.0), (-3.0, -1.0),
                                             (-0.5, -9.0)])
    def test_a_step_lands_on_the_other_equilibrium(self, first,
                                                   second) -> None:
        """From SS(rho1) to SS(rho2), bounded and monotone throughout."""
        start, end = first * BETA, second * BETA
        low, high = sorted(
            (source_equilibrium(start), source_equilibrium(end))
        )

        component = source_kinetics(start)
        trace = self.march(component, [end] * 40_000, 0.05)

        assert trace[-1] == pytest.approx(source_equilibrium(end), rel=1e-6)
        assert min(trace) >= low * (1.0 - 1e-9)
        assert max(trace) <= high * (1.0 + 1e-9)
        steps = np.diff(trace)
        assert np.all(steps >= -1e-9 * high) or np.all(
            steps <= 1e-9 * high
        ), "a monotone insertion must give a monotone power"

    def test_a_ramp_up_and_back_down_returns_to_where_it_started(
        self
    ) -> None:
        """No hysteresis: the round trip must close on SS(rho1) exactly.

        A linear ramp out, a hold, a linear ramp back and a second hold.
        The precursors lag both ramps, so the holds are what the state has
        to be given to catch up -- and having caught up it must be the same
        state it left, not merely close to it.
        """
        start, turn = -3.0 * BETA, -1.0 * BETA
        dt, ramp, hold = 0.05, 4_000, 40_000

        component = source_kinetics(start)
        up = list(np.linspace(start, turn, ramp))
        down = list(np.linspace(turn, start, ramp))
        schedule = up + [turn] * hold + down + [start] * hold
        trace = self.march(component, schedule, dt)

        low, high = source_equilibrium(start), source_equilibrium(turn)
        assert trace[ramp + hold - 1] == pytest.approx(high, rel=1e-6)
        assert trace[-1] == pytest.approx(low, rel=1e-6)
        assert min(trace) >= low * (1.0 - 1e-9)
        assert max(trace) <= high * (1.0 + 1e-9)


class TestFuelPinBetweenSteadyStates:
    """The transient solve, bounded by the steady solve at both ends.

    That the pin relaxes to its steady state, and stays there once it
    arrives, is already covered in ``test_thermal.py``.  What is not is the
    shape of the path between two steady states: it must stay inside them,
    and a round trip must close.
    """

    LOW, HIGH = 1.0e5, 4.0e5

    @staticmethod
    def pin():
        """A TRIGA element."""
        from dt_tools.components.thermal import triga_pin

        return triga_pin()

    @staticmethod
    def march(pin, profile, power: float, dt: float, steps: int):
        """Integrate at constant power, returning every profile."""
        trace = []
        for _ in range(steps):
            profile = pin.solve(power, profile, dt)
            trace.append(profile)
        return trace

    def test_the_heated_region_stays_between_the_steady_profiles(
        self
    ) -> None:
        """Cell by cell in the fuel, no overshoot anywhere on the mesh.

        A profile outside the envelope would mean a capacitance or a
        conductance with the wrong sign, which an endpoint comparison
        cannot catch because both endpoints would still be right.

        Only the heated region: the clad is not bounded this way, for the
        reason in
        :meth:`test_the_clad_dips_below_the_cold_profile_as_the_film_improves`.
        """
        pin = self.pin()
        cold, hot = pin.solve(self.LOW), pin.solve(self.HIGH)
        fuel = pin.heated
        trace = self.march(pin, cold.copy(), self.HIGH, 0.25, 400)

        for profile in trace:
            assert np.all(profile[fuel] >= cold[fuel] - 1e-9)
            assert np.all(profile[fuel] <= hot[fuel] + 1e-9)

    def test_every_heated_cell_heats_monotonically(self) -> None:
        """A monotone power step gives a monotone fuel profile."""
        pin = self.pin()
        trace = self.march(pin, pin.solve(self.LOW), self.HIGH, 0.25, 400)
        steps = np.diff(np.asarray(trace)[:, pin.heated], axis=0)
        assert np.all(steps >= -1e-9)

    def test_the_clad_dips_below_the_cold_profile_as_the_film_improves(
        self
    ) -> None:
        """The one place the envelope is genuinely violated, and why.

        ``triga_surface_htc`` is a function of *total core power*, so a
        power step improves the film coefficient at the instant it is
        applied -- 800 to 957 W/m^2/K here -- while the extra heat has not
        yet crossed the gap.  For a moment the clad is better cooled at the
        same heat flux, so it cools.

        Asserted rather than tolerated: it is real, it is confined to the
        unheated clad, and it is a fraction of a kelvin.  A regression that
        made the film coefficient constant would remove it.
        """
        pin = self.pin()
        cold = pin.solve(self.LOW)
        floor = cold.copy()
        profile = cold.copy()
        for _ in range(400):
            profile = pin.solve(self.HIGH, profile, 0.25)
            floor = np.minimum(floor, profile)

        excursion = floor - cold
        assert excursion[pin.heated].min() >= -1e-9
        assert -1.0 < excursion.min() < -0.1
        assert not pin.heated[int(excursion.argmin())]

    def test_a_round_trip_closes_on_the_original_steady_state(self) -> None:
        """Up to SS(high), back down to SS(low), and it must be SS(low).

        The stored energy that went in has to come back out.  Nothing about
        the path is prescribed, but the destination is, twice over.
        """
        pin = self.pin()
        cold, hot = pin.solve(self.LOW), pin.solve(self.HIGH)

        profile = self.march(pin, cold.copy(), self.HIGH, 0.5, 2_000)[-1]
        assert profile == pytest.approx(hot, rel=1e-6)

        profile = self.march(pin, profile, self.LOW, 0.5, 2_000)[-1]
        assert profile == pytest.approx(cold, rel=1e-6)


def one_group_set(nu_fission: float, absorption: float = 0.08,
                  scatter: float = 0.40, diffusion: float = 1.1,
                  buckling: float = 0.0035):
    """A one-group set, so ``k`` has the textbook closed form.

    ``k = nu_Sigma_f / (Sigma_a + D B^2)``: self-scatter cancels out of the
    balance, leaving absorption and leakage as the only losses.

    Args:
        nu_fission: Production cross section, 1/cm.
        absorption: Absorption cross section, 1/cm.
        scatter: Within-group scatter, which must not change ``k``.
        diffusion: Diffusion coefficient, cm.
        buckling: Geometric buckling, 1/cm^2.

    Returns:
        The cross-section set.
    """
    from dt_tools.components.multigroup import MultigroupCrossSections

    return MultigroupCrossSections(
        groups=1,
        total=[absorption + scatter],
        scatter=[[scatter]],
        nu_fission=[nu_fission],
        chi=[1.0],
        diffusion=[diffusion],
        buckling=buckling,
        velocities=[2.2e5],
    )


def one_group_k(nu_fission: float, absorption: float = 0.08,
                diffusion: float = 1.1, buckling: float = 0.0035) -> float:
    """``nu_Sigma_f / (Sigma_a + D B^2)``."""
    return nu_fission / (absorption + diffusion * buckling)


class TestMultigroupBalanceInvariance:
    """The balance is stateless, so its null transient is invariance.

    ``k`` is an eigenvalue: it is a property of the cross sections and the
    geometry, and nothing about how the flux is scaled can touch it.  The
    quantities it must *not* respond to are as much a part of the
    specification as the ones it must.
    """

    NU_FISSION = 0.0838  # k slightly above one, for a definite answer

    def solve(self, **kwargs) -> float:
        """``k`` from the set, through the component's own route."""
        from dt_tools.components.multigroup import MultigroupBalance

        component = MultigroupBalance(one_group_set(**kwargs))
        ctx: dict = {}
        component.execute(ctx)
        return ctx["k_eff"]

    def test_k_matches_the_closed_form(self) -> None:
        """The anchor: both ends of every sweep below rest on this."""
        assert self.solve(nu_fission=self.NU_FISSION) == pytest.approx(
            one_group_k(self.NU_FISSION), rel=1e-13
        )

    @pytest.mark.parametrize("scatter", [0.0, 0.4, 4.0, 40.0])
    def test_within_group_scatter_cannot_move_k(self, scatter) -> None:
        """It appears on both sides of the balance and must cancel exactly.

        A one-group set has nowhere for a scattered neutron to go but back
        into the same group, so self-scatter is a pure identity here.  Ten
        thousand-fold changes to it must not move ``k`` at all.
        """
        assert self.solve(
            nu_fission=self.NU_FISSION, scatter=scatter
        ) == pytest.approx(one_group_k(self.NU_FISSION), rel=1e-13)

    @pytest.mark.parametrize("normalisation", [1.0, 1e6, 1e-6])
    def test_k_is_independent_of_the_flux_normalisation(
        self, normalisation
    ) -> None:
        """The eigenvalue cannot depend on the amplitude of its eigenvector."""
        from dt_tools.components.multigroup import MultigroupBalance

        component = MultigroupBalance(
            one_group_set(nu_fission=self.NU_FISSION),
            normalisation=normalisation,
        )
        ctx: dict = {}
        component.execute(ctx)
        assert ctx["k_eff"] == pytest.approx(
            one_group_k(self.NU_FISSION), rel=1e-13
        )
        assert float(np.sum(ctx["flux"])) == pytest.approx(
            normalisation, rel=1e-12
        )


class TestMultigroupBalanceBetweenStates:
    """Sweeping a cross section between two states with known endpoints.

    Both ends have the closed form, so the sweep between them needs no
    solution of its own: ``k`` must be bracketed by the endpoint values and
    move monotonically, because every intermediate set is physically
    between the two.
    """

    def solve(self, **kwargs) -> float:
        """``k`` from the component."""
        return TestMultigroupBalanceInvariance().solve(**kwargs)

    def test_k_falls_monotonically_as_absorption_rises(self) -> None:
        """From SS(sig_a low) to SS(sig_a high), bracketed and monotone."""
        nu_fission = 0.0838
        low, high = 0.06, 0.12
        ends = (one_group_k(nu_fission, absorption=low),
                one_group_k(nu_fission, absorption=high))

        values = [
            self.solve(nu_fission=nu_fission, absorption=absorption)
            for absorption in np.linspace(low, high, 25)
        ]

        assert values[0] == pytest.approx(ends[0], rel=1e-13)
        assert values[-1] == pytest.approx(ends[1], rel=1e-13)
        assert min(values) >= min(ends) - 1e-13
        assert max(values) <= max(ends) + 1e-13
        assert np.all(np.diff(values) < 0.0)

    def test_k_rises_monotonically_with_production(self) -> None:
        """And the other direction, which is linear in nu_Sigma_f exactly."""
        low, high = 0.05, 0.12
        values = [
            self.solve(nu_fission=nu_fission)
            for nu_fission in np.linspace(low, high, 25)
        ]
        assert values[0] == pytest.approx(one_group_k(low), rel=1e-13)
        assert values[-1] == pytest.approx(one_group_k(high), rel=1e-13)
        assert np.all(np.diff(values) > 0.0)

    def test_leakage_only_ever_removes(self) -> None:
        """k(B^2) must be bounded above by k_inf, and fall with buckling."""
        nu_fission = 0.0838
        k_inf = nu_fission / 0.08
        values = [
            self.solve(nu_fission=nu_fission, buckling=buckling)
            for buckling in (0.0, 1e-3, 3.5e-3, 1e-2)
        ]
        assert values[0] == pytest.approx(k_inf, rel=1e-13)
        assert np.all(np.diff(values) < 0.0)
        assert max(values) <= k_inf + 1e-13


#: A one-group set whose absorption is driven from the context, so the same
#: component can be marched between two cross-section states.  Self-scatter,
#: diffusion, buckling and production are fixed; only ``sig_a`` moves.
MG_SCATTER, MG_DIFFUSION, MG_BUCKLING = 0.40, 1.1, 0.0035
MG_NU_FISSION, MG_SOURCE = 0.070, 1.0e10


def driven_one_group():
    """The set, with absorption taken from ``sig_a`` in the context."""
    from dt_tools.components.multigroup import MultigroupCrossSections
    from dt_tools.components.parameters import Function

    return MultigroupCrossSections(
        groups=1,
        total=Function(
            lambda ctx: np.array([ctx["sig_a"] + MG_SCATTER]), {"sig_a"}
        ),
        scatter=[[MG_SCATTER]],
        nu_fission=[MG_NU_FISSION],
        chi=[1.0],
        diffusion=[MG_DIFFUSION],
        buckling=MG_BUCKLING,
        velocities=[2.2e5],
    )


def driven_kinetics(absorption: float):
    """The transient component, committed at the equilibrium for *absorption*."""
    from dt_tools.components.multigroup import MultigroupKinetics

    return MultigroupKinetics(
        driven_one_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
        source=MG_SOURCE, power_key=None,
    ).equilibrium({"sig_a": absorption})


def fixed_source_flux(absorption: float) -> float:
    """``phi = S / (Sigma_a + D B^2 - nu_Sigma_f)``, the subcritical steady flux.

    The one-group fixed-source balance with self-scatter cancelled.  There
    is no eigenvalue here: below critical the source pins the amplitude, and
    the flux diverges as the denominator closes on zero.

    Args:
        absorption: Absorption cross section, 1/cm.

    Returns:
        The steady total flux, 1/cm^2-s.
    """
    return MG_SOURCE / (
        absorption + MG_DIFFUSION * MG_BUCKLING - MG_NU_FISSION
    )


class TestMultigroupKineticsNullTransient:
    """The transient group solve, at a state that is not being driven.

    The point-kinetics null transient drifts with ``cond(I - dt A)`` because
    ``1/Lambda`` sits on that matrix's diagonal.  This one does not: for a
    subcritical source-driven state the asymptotic rate is essentially zero,
    the step guard never binds, and the equilibrium holds to machine
    precision across eight decades of step size.
    """

    ABSORPTION = 0.10

    @pytest.mark.parametrize("dt", [1e-4, 1e-2, 1.0, 1e2, 1e4])
    def test_the_source_equilibrium_holds_at_any_step(self, dt) -> None:
        """Committed at equilibrium, marching must not move it."""
        from dt_tools import Twin

        kinetics = driven_kinetics(self.ABSORPTION)
        twin = Twin().add(kinetics)
        for _ in range(200):
            twin.step({"sig_a": self.ABSORPTION, "dt": dt})
        assert kinetics.flux[0] == pytest.approx(
            fixed_source_flux(self.ABSORPTION), rel=1e-14
        )

    def test_the_equilibrium_is_the_closed_form(self) -> None:
        """phi = S / (sig_a + D B^2 - nu_sig_f), not merely near it."""
        assert driven_kinetics(self.ABSORPTION).flux[0] == pytest.approx(
            fixed_source_flux(self.ABSORPTION), rel=1e-14
        )

    def test_precursors_hold_too(self) -> None:
        """The delayed inventory is state as much as the flux is."""
        from dt_tools import Twin

        kinetics = driven_kinetics(self.ABSORPTION)
        start = kinetics.precursors.copy()
        twin = Twin().add(kinetics)
        for _ in range(500):
            twin.step({"sig_a": self.ABSORPTION, "dt": 0.5})
        assert kinetics.precursors == pytest.approx(start, rel=1e-12)


class TestMultigroupKineticsBetweenSteadyStates:
    """The transient group solve, between two fixed-source steady states.

    The same methodology as point kinetics, one level down: the amplitude
    the transient solves for must land where the steady balance says, and
    the path must stay inside the two.  Both endpoints have the one-group
    closed form, so nothing here rests on another solver.

    Marched at dt = 1 s, which does not resolve the prompt modes and does
    not need to: the destination is a steady state, and the fixed point of
    implicit Euler is the fixed point of the equations it discretises.  The
    same transition at dt = 0.05 lands on the same flux to the same
    6.7e-16, twenty times slower.
    """

    LOW, HIGH = 0.10, 0.16   # absorption; k = 0.674 and 0.427
    #: Long enough for the delayed precursors to settle at either end.
    DT, HOLD = 1.0, 3_000

    @staticmethod
    def march(kinetics, schedule, dt: float) -> list:
        """Integrate over an absorption schedule, returning the flux trace."""
        from dt_tools import Twin

        twin = Twin().add(kinetics)
        trace = []
        for absorption in schedule:
            twin.step({"sig_a": absorption, "dt": dt})
            trace.append(float(kinetics.flux[0]))
        return trace

    def test_a_step_lands_on_the_other_steady_flux(self) -> None:
        """From SS(low) to SS(high), bounded and monotone throughout."""
        start, end = fixed_source_flux(self.LOW), fixed_source_flux(self.HIGH)
        trace = self.march(driven_kinetics(self.LOW),
                           [self.HIGH] * self.HOLD, self.DT)

        assert trace[-1] == pytest.approx(end, rel=1e-9)
        assert min(trace) >= end * (1.0 - 1e-9)
        assert max(trace) <= start * (1.0 + 1e-9)
        assert np.all(np.diff(trace) <= 1e-9 * start)

    def test_a_round_trip_closes_on_the_original_steady_flux(self) -> None:
        """Out and back, and the flux must be the one it left."""
        kinetics = driven_kinetics(self.LOW)
        self.march(kinetics, [self.HIGH] * self.HOLD, self.DT)
        self.march(kinetics, [self.LOW] * self.HOLD, self.DT)
        assert kinetics.flux[0] == pytest.approx(
            fixed_source_flux(self.LOW), rel=1e-9
        )

    def test_a_ramp_up_and_back_down_returns_to_where_it_started(
        self
    ) -> None:
        """A linear sweep of absorption, out and back, with holds to settle."""
        ramp, hold = 300, self.HOLD
        up = list(np.linspace(self.LOW, self.HIGH, ramp))
        schedule = (up + [self.HIGH] * hold + up[::-1]
                    + [self.LOW] * hold)
        trace = self.march(driven_kinetics(self.LOW), schedule, self.DT)

        low, high = (fixed_source_flux(self.HIGH),
                     fixed_source_flux(self.LOW))
        assert trace[ramp + hold - 1] == pytest.approx(low, rel=1e-9)
        assert trace[-1] == pytest.approx(high, rel=1e-9)
        assert min(trace) >= low * (1.0 - 1e-9)
        assert max(trace) <= high * (1.0 + 1e-9)

    def test_the_transient_arrives_from_a_cold_start(self) -> None:
        """Started empty, the source alone must fill it to the steady flux.

        The other direction from the tests above: not "does it stay", but
        "does it get there", from a state nowhere near the answer.
        """
        kinetics = driven_kinetics(self.LOW).set_state(
            np.zeros(1 + len(FRACTIONS))
        )
        trace = self.march(kinetics, [self.LOW] * 4_000, self.DT)
        assert trace[-1] == pytest.approx(
            fixed_source_flux(self.LOW), rel=1e-6
        )
        assert np.all(np.diff(trace) >= -1e-9 * trace[-1])
