"""Null transients, and transitions bounded by steady-state solutions.

A different kind of verification from ``test_verification.py``, which
compares against exact solutions.  Here the exact solutions are only used
at the *ends*: a model that is not being driven must not move, and a model
driven from one steady state to another must start at the first, finish at
the second, and never leave the interval between them.

That is checkable without a closed form for the transient itself, and it
catches what endpoint comparisons cannot -- an overshoot, a sign error in a
conductance, a hysteresis that leaves a round trip short of where it began.

Every comparison is recorded through the ``verify`` fixture, so the
verification report shows these numbers rather than recomputing them.
"""

import sys

import numpy as np
import pytest

from dt_tools.components import (
    KineticsParameters,
    PointKinetics,
    U235_THERMAL_6GROUP,
)
from dt_tools.components.multigroup import MultigroupBalance
from tests.reference.pin import reference_pin, surface_htc
from tests.reference import (
    BETA,
    Check,
    DECAY,
    FRACTIONS,
    GENERATION,
    MG_CRITICAL_NU_FISSION,
    MG_SOURCE,
    SOURCE,
    crossing_time,
    decay_rate,
    driven_kinetics,
    fixed_source_flux,
    kinetics_exact,
    kinetics_matrix,
    march_flux,
    march_kinetics,
    march_pin,
    one_group_k,
    one_group_set,
    precursor_balance,
    prompt_rate,
    relaxation_time,
    solve_k,
    source_equilibrium,
    source_kinetics,
    staged_march,
)
from tests.reference.multigroup import (
    MG2_SOURCE,
    crossing_of,
    driven_two_group_kinetics,
    fastest_time_constant,
    march_spectrum,
    multigroup_exact,
    multigroup_generator,
    multigroup_source,
    one_group_constants,
    one_group_state,
    two_group_constants,
    two_group_flux,
    two_group_k,
    two_group_k_from_code,
    two_group_spectrum,
    two_group_state,
)


def in_beta(reactivity: float) -> str:
    """The reactivity as a LaTeX label, in multiples of beta."""
    return rf"\({reactivity / BETA:g}\beta\)"


class TestPointKineticsNullTransient:
    """A model that is not being driven must not move.

    The sharpest form of this is that it must not move *at any step size*.
    Each step is the exact flow ``e^{A dt}``, and at a state where ``A x + S
    = 0`` that flow returns ``x`` for any dt -- so a null transient that
    moves for large steps is a bug in the balance, not step error.

    In floating point it drifts anyway, two ways.  Each step adds roundoff
    of order ``eps kappa(V)``, with ``V`` the eigenvectors of ``A``.  And at
    critical the zero eigenvalue is zero only to roundoff, which Bauer-Fike
    bounds by ``eps ||A|| kappa(V)``; that drift grows with elapsed time,
    to about 1e-9 after 200 steps of 1e4 s.  The tolerance is written
    against both instead of being picked.
    """

    #: Roundoff allowance, in units of the bound.  The observed drift runs
    #: at least an order of magnitude under it at every step size.
    SLACK = 10.0
    STEPS = 200

    def roundoff_bound(self, reactivity: float, dt: float) -> float:
        """The relative drift attributable to roundoff, after STEPS steps.

        The elapsed-time term is the critical case's zero eigenvalue; below
        critical every eigenvalue is negative and only the per-step term
        applies.
        """
        matrix = kinetics_matrix(reactivity)
        conditioning = np.linalg.cond(np.linalg.eig(matrix)[1])
        elapsed = self.STEPS * dt if reactivity == 0.0 else 0.0
        return (self.SLACK * sys.float_info.epsilon * conditioning
                * (self.STEPS + np.linalg.norm(matrix, 2) * elapsed))

    @pytest.mark.parametrize("dt", [1e-3, 1e-1, 1.0, 1e2, 1e4])
    def test_critical_equilibrium_holds_at_any_step(self, dt, verify) -> None:
        """Zero reactivity, no source: fixed to the conditioning bound."""
        component = PointKinetics(
            KineticsParameters(U235_THERMAL_6GROUP, beta_eff=BETA,
                               generation_time=GENERATION),
        ).initialise(power=1.0e5)
        power = march_kinetics(component, 0.0, dt, self.STEPS)[-1]
        verify(Check(
            key=f"pke/null/critical/dt={dt:g}",
            quantity=rf"drift, \(\rho = 0\), \(\Delta t = {dt:g}\,\)s",
            reference=0.0, computed=abs(power / 1.0e5 - 1.0),
            tolerance=self.roundoff_bound(0.0, dt), absolute=True,
            note=r"Bound is $10\,\varepsilon\,\kappa(V)\,(N + \|A\|\,N"
                 r"\Delta t)$ over $N$ steps, not a chosen number."
                 if dt == 1e4 else "",
        ))

    @pytest.mark.parametrize("dt", [1e-3, 1e-1, 1.0, 1e2, 1e4])
    def test_source_equilibrium_holds_at_any_step(self, dt, verify) -> None:
        """And the subcritical case, where the source does the holding."""
        reactivity = -2.0 * BETA
        component = source_kinetics(reactivity)
        expected = source_equilibrium(reactivity)
        power = march_kinetics(component, reactivity, dt, self.STEPS)[-1]
        verify(Check(
            key=f"pke/null/source/dt={dt:g}",
            quantity=rf"drift, \(\rho = -2\beta\), \(\Delta t = {dt:g}\,\)s",
            reference=0.0, computed=abs(power / expected - 1.0),
            tolerance=self.roundoff_bound(reactivity, dt), absolute=True,
        ))

    @pytest.mark.parametrize("dollar", [-0.5, -2.0, -9.45])
    def test_the_equilibrium_is_the_closed_form(self, dollar, verify) -> None:
        """``equilibrium`` must land on -S Lambda / rho, not near it."""
        reactivity = dollar * BETA
        component = source_kinetics(reactivity)
        verify(Check(
            key=f"pke/equilibrium/n/rho={dollar}$",
            quantity=rf"\(n_{{\mathrm{{eq}}}}\), {in_beta(reactivity)}",
            reference=source_equilibrium(reactivity),
            computed=float(component.state[0]), tolerance=1e-12,
        ))

    def test_precursors_are_in_balance_at_the_equilibrium(self, verify) -> None:
        """``C_i = beta_i n / (lambda_i Lambda)`` at the same state."""
        state = source_kinetics(-2.0 * BETA).state
        expected = precursor_balance(state[0])
        verify(Check(
            key="pke/equilibrium/precursors",
            quantity=r"\(\max_i |C_i/\hat{C}_i - 1|\)",
            reference=0.0,
            computed=float(np.abs(state[1:] / expected - 1.0).max()),
            tolerance=1e-12, absolute=True,
            note=r"$\hat{C}_i = \beta_i n/(\lambda_i \Lambda)$, the "
                 r"precursor balance at the same power.",
        ))


class TestPointKineticsBetweenSteadyStates:
    """A transition is bounded by the two states it runs between.

    Both ends have the closed form ``-S Lambda / rho``, so the transient
    needs no exact solution of its own to be checked: it must start at one,
    finish at the other, and never leave the interval between them.  That
    catches an overshoot or a sign error that a start-and-end comparison
    alone would miss.

    But the transient itself is exact as well, and that is the stronger
    statement: after the step the reactivity is constant, so the system is
    linear and ``x(t) = e^{At}(x_0 + A^{-1}s) - A^{-1}s`` is the whole
    path.  The envelope checks stay -- they are what would catch a sign
    error in a model that had no closed form -- and the pointwise
    comparison is laid on top of them.

    The *time* it takes is analytic too: the approach is a sum of the seven
    modes of ``A(rho2)``, and its final decay is the slowest of them.
    """

    DT, STEPS = 0.05, 40_000
    #: One time axis from 10 us to 2000 s, in three stages.  The prompt
    #: jump is milliseconds and the delayed approach hundreds of seconds,
    #: so no single step size shows both.
    STAGES = ((1e-5, 1_000), (1e-3, 1_000), (0.05, 40_000))
    #: Where the marched path is compared to the exact one, in seconds:
    #: inside the prompt jump, at the prompt time constant, and through
    #: the delayed approach.
    SAMPLES = (1e-4, 1.6e-3, 2e-2, 1.0, 100.0)

    @pytest.mark.parametrize("first,second", [(-1.0, -3.0), (-3.0, -1.0),
                                             (-0.5, -9.0)])
    def test_a_step_lands_on_the_other_equilibrium(self, first, second,
                                                   verify) -> None:
        """From SS(rho1) to SS(rho2), against the exact path throughout."""
        start, end = first * BETA, second * BETA
        low, high = sorted(
            (source_equilibrium(start), source_equilibrium(end))
        )
        target = source_equilibrium(end)
        case = f"{first}$:{second}$"

        component = source_kinetics(start)
        times, trace = staged_march(
            lambda dt, count: march_kinetics(component, end, dt, count),
            self.STAGES,
        )

        verify(Check(
            key=f"pke/transition/{case}/end",
            quantity=rf"\(n(\infty)\), {in_beta(start)} \(\to\) "
                     rf"{in_beta(end)}",
            reference=target, computed=float(trace[-1]), tolerance=1e-6,
        ))
        falling = target < trace[0]
        verify(Check(
            key=f"pke/transition/{case}/extreme",
            quantity=(rf"minimum over the path, {in_beta(end)}" if falling
                      else rf"maximum over the path, {in_beta(end)}"),
            reference=target,
            computed=float(trace.min() if falling else trace.max()),
            tolerance=1e-9,
            note="The extreme of the path is its destination, to one part "
                 "in a billion: nothing overshoots." if second < first
                 else "",
        ))
        verify(Check.holds(
            key=f"pke/transition/{case}/bounded",
            quantity=rf"path inside \([n_1, n_2]\), {in_beta(end)}",
            condition=bool(trace.min() >= low * (1.0 - 1e-9)
                           and trace.max() <= high * (1.0 + 1e-9)),
            note="Bounded by the two equilibria, so the path never leaves "
                 "the interval between them." if second < first else "",
        ))
        steps = np.diff(trace)
        verify(Check.holds(
            key=f"pke/transition/{case}/monotone",
            quantity=rf"monotone, {in_beta(start)} \(\to\) {in_beta(end)}",
            condition=bool(np.all(steps >= -1e-9 * high)
                           or np.all(steps <= 1e-9 * high)),
            note="A monotone insertion must give a monotone power.",
        ))

        tau = relaxation_time(kinetics_matrix(end))
        measured = decay_rate(times, trace, target, after=5.0 * tau,
                              band=(1.0, 1e-12))
        verify(Check(
            key=f"pke/transition/{case}/tail-rate",
            quantity=rf"tail decay rate (1/s), {in_beta(end)}",
            reference=1.0 / tau, computed=measured, tolerance=1e-2,
            note=rf"The final approach decays at the slowest eigenvalue of "
                 rf"$A(\rho_2)$, $\tau = {tau:.1f}\,$s, set by the "
                 rf"longest-lived precursor group." if second < first else "",
        ))
        self._exact_path(first, second, times, trace, verify)

    def _exact_path(self, first, second, times, trace, verify) -> None:
        """The path itself, against the exact solution at constant rho.

        Args:
            first: Reactivity before the step, in dollars.
            second: Reactivity after it, in dollars.
            times: Sample times of the staged march.
            trace: The marched power.
            verify: The recording fixture.
        """
        start, end = first * BETA, second * BETA
        case = f"{first}$:{second}$"
        generator = kinetics_matrix(end)
        forcing = np.zeros(1 + len(FRACTIONS))
        forcing[0] = SOURCE
        begin = source_equilibrium(start)
        initial = np.concatenate([[begin], precursor_balance(begin)])
        verify(Check(
            key=f"pke/transition/{case}/crossing",
            quantity=rf"time to cover \(1-1/e\) (s), {in_beta(end)}",
            reference=crossing_of(generator, forcing, initial),
            computed=crossing_time(times, trace), tolerance=5e-2,
            note="The analytic crossing is the root of "
                 r"$[n(t)-n_1]/(n_2-n_1) = 1-1/e$ on the exact solution, "
                 "found by bisection. It is milliseconds rather than the "
                 r"$\tau$ above: the faster modes carry the bulk of the "
                 "excursion. The bound is loose because the trace is "
                 "sampled once per step, so the crossing is located only "
                 "to within a step: 10 us against a crossing of 0.8 ms "
                 r"is 1.3\%." if second < first else "",
        ))

        # Each step is the exact flow, so the path is exact to roundoff at
        # every sample, through the prompt jump as much as the tail.
        for sample in self.SAMPLES:
            index = int(np.argmin(np.abs(times - sample)))
            moment = float(times[index])
            exact = kinetics_exact(end, initial, moment, source=SOURCE)[0]
            verify(Check(
                key=f"pke/transition/exact/{case}/t={sample:g}",
                quantity=rf"\(n({moment:.4g}\,\)s\()\), {in_beta(end)}",
                reference=float(exact), computed=float(trace[index]),
                tolerance=1e-9,
                note=r"Pointwise against $e^{At}(x_0+A^{-1}s) - "
                     r"A^{-1}s$ over five decades of elapsed time, "
                     r"including inside the prompt jump. Each step is "
                     r"exact, so the gap is roundoff."
                     if (second < first and sample == self.SAMPLES[0])
                     else "",
            ))

    def test_a_ramp_up_and_back_down_returns_to_where_it_started(
        self, verify
    ) -> None:
        """No hysteresis: the round trip must close on SS(rho1) exactly.

        A linear ramp out, a hold, a linear ramp back and a second hold.
        The precursors lag both ramps, so the holds are what the state has
        to be given to catch up -- and having caught up it must be the same
        state it left, not merely close to it.
        """
        start, turn = -3.0 * BETA, -1.0 * BETA
        ramp, hold = 4_000, 40_000
        schedule = np.concatenate([
            np.linspace(start, turn, ramp), np.full(hold, turn),
            np.linspace(turn, start, ramp), np.full(hold, start),
        ])
        trace = march_kinetics(source_kinetics(start), schedule, self.DT)

        low, high = source_equilibrium(start), source_equilibrium(turn)
        verify(Check(
            key="pke/ramp/outward",
            quantity=r"\(n\) after the outward hold",
            reference=high, computed=float(trace[ramp + hold - 1]),
            tolerance=1e-6,
        ))
        verify(Check(
            key="pke/ramp/return",
            quantity=r"\(n\) after the return hold",
            reference=low, computed=float(trace[-1]), tolerance=1e-6,
            note="The round trip closes: having caught up, the state is "
                 "the one it left, not merely near it.",
        ))
        verify(Check(
            key="pke/ramp/ceiling",
            quantity=r"maximum over the path",
            reference=high, computed=float(trace.max()), tolerance=1e-9,
        ))
        verify(Check(
            key="pke/ramp/floor",
            quantity=r"minimum over the path",
            reference=low, computed=float(trace.min()), tolerance=1e-9,
        ))


class TestFuelPinBetweenSteadyStates:
    """The transient solve, bounded by the steady solve at both ends.

    That the pin relaxes to its steady state, and stays there once it
    arrives, is already covered in ``test_thermal.py``.  What is not is the
    shape of the path between two steady states: it must stay inside them,
    and a round trip must close.
    """

    LOW, HIGH = 1.0e5, 4.0e5
    DT, STEPS = 0.25, 8_000

    def test_the_heated_region_stays_between_the_steady_profiles(
        self, verify
    ) -> None:
        """Cell by cell in the fuel, no overshoot anywhere on the mesh.

        A profile outside the envelope would mean a capacitance or a
        conductance with the wrong sign, which an endpoint comparison
        cannot catch because both endpoints would still be right.

        Only the heated region: the clad is not bounded this way, for the
        reason in
        :meth:`test_the_clad_dips_below_the_cold_profile_as_the_film_improves`.
        """
        pin = reference_pin()
        cold, hot = pin.solve(self.LOW), pin.solve(self.HIGH)
        fuel = pin.heated
        trace = march_pin(pin, cold, self.HIGH, self.DT, 400)

        verify(Check.holds(
            key="pin/transition/envelope",
            quantity=r"heated cells inside the two steady profiles",
            condition=bool(np.all(trace[:, fuel] >= cold[fuel] - 1e-9)
                           and np.all(trace[:, fuel] <= hot[fuel] + 1e-9)),
            note="Cell by cell over 400 steps, not merely on the average.",
        ))
        verify(Check.holds(
            key="pin/transition/monotone",
            quantity=r"every heated cell monotone",
            condition=bool(np.all(np.diff(trace[:, fuel], axis=0) >= -1e-9)),
        ))

    def test_the_clad_dips_below_the_cold_profile_as_the_film_improves(
        self, verify
    ) -> None:
        """The one place the envelope is genuinely violated, and why.

        ``surface_htc`` is a function of *total power*, so a power step
        improves the film coefficient at the instant it is applied -- 800
        to 1025 W/m^2/K here -- while the extra heat has not
        yet crossed the gap.  For a moment the clad is better cooled at the
        same heat flux, so it cools.

        Asserted rather than tolerated: it is real, it is confined to the
        unheated clad, and it is a fraction of a kelvin.  A regression that
        made the film coefficient constant would remove it.
        """
        pin = reference_pin()
        cold = pin.solve(self.LOW)
        trace = march_pin(pin, cold, self.HIGH, self.DT, 400)
        floor = np.minimum(trace.min(axis=0), cold)
        excursion = floor - cold
        # The rod at the center is unheated too, so "not heated" would
        # also accept a dip there.  reference_pin meshes every solid layer
        # with the same number of cells, and the clad is the outermost.
        assert pin.layer_names[-1] == "clad"
        in_clad = int(excursion.argmin()) >= pin.cells - pin.cells // len(
            pin.layer_names)

        verify(Check(
            key="pin/transition/fuel-excursion",
            quantity=r"min fuel excursion below \(T_{\mathrm{cold}}\) (K)",
            reference=0.0, computed=float(excursion[pin.heated].min()),
            tolerance=1e-9, absolute=True,
        ))
        verify(Check.reported(
            key="pin/transition/clad-excursion",
            quantity=r"min clad excursion below \(T_{\mathrm{cold}}\) (K)",
            computed=float(excursion.min()),
            note=rf"The clad is \emph{{not}} bounded, and this is physical: "
                 rf"$h(P)$ rises from {surface_htc(self.LOW):.0f} to "
                 rf"{surface_htc(self.HIGH):.0f}\,W/m$^2$/K the "
                 rf"instant the power is applied, while the extra heat has "
                 rf"not yet crossed the gap, so for a moment the clad is "
                 rf"better cooled at the same heat flux.",
        ))
        verify(Check.holds(
            key="pin/transition/clad-dip-bounded",
            quantity=r"clad dip in \((-1, -0.1)\,\)K, and in the clad",
            condition=bool(-1.0 < excursion.min() < -0.1
                           and in_clad),
        ))

    def test_a_round_trip_closes_on_the_original_steady_state(
        self, verify
    ) -> None:
        """Up to SS(high), back down to SS(low), and it must be SS(low).

        The stored energy that went in has to come back out.  Nothing about
        the path is prescribed, but the destination is, twice over.
        """
        pin = reference_pin()
        cold, hot = pin.solve(self.LOW), pin.solve(self.HIGH)

        trace = march_pin(pin, cold, self.HIGH, self.DT, self.STEPS)
        settled = trace[-1]
        back = march_pin(pin, settled, self.LOW, self.DT, self.STEPS)[-1]

        verify(Check(
            key="pin/transition/hot-average",
            quantity=r"\(\bar{T}_{\mathrm{fuel}}\) at the hot steady state (K)",
            reference=float(pin.average(hot, heated_only=True)),
            computed=float(pin.average(settled, heated_only=True)),
            tolerance=1e-6,
        ))
        verify(Check(
            key="pin/transition/round-trip",
            quantity=r"\(\bar{T}_{\mathrm{fuel}}\) after the round trip (K)",
            reference=float(pin.average(cold, heated_only=True)),
            computed=float(pin.average(back, heated_only=True)),
            tolerance=1e-6,
            note="The stored energy that went in comes back out: the round "
                 "trip closes on the original steady profile.",
        ))
        verify(Check(
            key="pin/transition/round-trip-profile",
            quantity=r"\(\max_j |T_j/T_j^{\mathrm{cold}} - 1|\), round trip",
            reference=0.0, computed=float(np.abs(back / cold - 1.0).max()),
            tolerance=1e-6, absolute=True,
        ))
        average = pin.average
        fuel_trace = np.array(
            [average(profile, heated_only=True) for profile in trace[:2_000]]
        )
        verify(Check.reported(
            key="pin/transition/crossing",
            quantity=r"time to cover \(1-1/e\) (s)",
            computed=crossing_time(
                np.arange(1, len(fuel_trace) + 1) * self.DT, fuel_trace
            ),
            note="Fuel volume-average. The pin's thermal time constant, not "
                 "a property of the neutronics.",
        ))


class TestMultigroupBalanceInvariance:
    """The balance is stateless, so its null transient is invariance.

    ``k`` is an eigenvalue: it is a property of the cross sections and the
    geometry, and nothing about how the flux is scaled can touch it.  The
    quantities it must *not* respond to are as much a part of the
    specification as the ones it must.
    """

    NU_FISSION = MG_CRITICAL_NU_FISSION

    @pytest.mark.parametrize("nu_fission", [0.05, 0.070, 0.0838, 0.12])
    def test_k_matches_the_closed_form(self, nu_fission, verify) -> None:
        """The anchor: both ends of every sweep below rest on this."""
        verify(Check(
            key=f"mgb/closed-form/k/nu={nu_fission}",
            quantity=rf"\(k\), \(\nu\Sigma_f = {nu_fission}\)",
            reference=one_group_k(nu_fission),
            computed=solve_k(nu_fission=nu_fission), tolerance=1e-13,
        ))

    def test_removing_leakage_gives_k_infinity(self, verify) -> None:
        """At B^2 = 0 the non-leakage factor is one and k = k_inf exactly."""
        verify(Check(
            key="mgb/closed-form/k-infinity",
            quantity=r"\(k_\infty\) at \(B^2 = 0\)",
            reference=self.NU_FISSION / 0.08,
            computed=solve_k(nu_fission=self.NU_FISSION, buckling=0.0),
            tolerance=1e-13,
            note=r"With leakage removed the non-leakage factor is one and "
                 r"$k = k_\infty$ exactly.",
        ))

    @pytest.mark.parametrize("scatter", [0.0, 0.4, 4.0, 40.0])
    def test_within_group_scatter_cannot_move_k(self, scatter, verify) -> None:
        """It appears on both sides of the balance and must cancel exactly.

        A one-group set has nowhere for a scattered neutron to go but back
        into the same group, so self-scatter is a pure identity here.  A
        hundred-fold change to it must not move ``k`` beyond roundoff.
        """
        verify(Check(
            key=f"mgb/invariance/scatter={scatter}",
            quantity=rf"\(k\), \(\Sigma_s = {scatter}\)",
            reference=one_group_k(self.NU_FISSION),
            computed=solve_k(nu_fission=self.NU_FISSION, scatter=scatter),
            tolerance=1e-13,
        ))

    @pytest.mark.parametrize("normalisation", [1.0, 1e6, 1e-6])
    def test_k_is_independent_of_the_flux_normalisation(
        self, normalisation, verify
    ) -> None:
        """The eigenvalue cannot depend on the amplitude of its eigenvector."""
        component = MultigroupBalance(
            one_group_set(nu_fission=self.NU_FISSION),
            normalisation=normalisation,
        )
        ctx: dict = {}
        component.execute(ctx)
        exponent = int(np.log10(normalisation))
        verify(Check(
            key=f"mgb/invariance/normalisation={normalisation:g}",
            quantity=rf"\(k\), \(\sum_g \phi_g = 10^{{{exponent}}}\)",
            reference=one_group_k(self.NU_FISSION),
            computed=float(ctx["k_eff"]), tolerance=1e-13,
            note="An eigenvalue cannot depend on the amplitude of its "
                 "eigenvector, nor -- in one group, where a scattered "
                 "neutron has nowhere to go but back into the same group "
                 "-- on the self-scatter cross section."
                 if normalisation == 1e-6 else "",
        ))
        verify(Check(
            key=f"mgb/invariance/flux-sum={normalisation:g}",
            quantity=rf"\(\sum_g \phi_g\) at \(10^{{{exponent}}}\)",
            reference=normalisation, computed=float(np.sum(ctx["flux"])),
            tolerance=1e-12,
        ))


class TestMultigroupBalanceBetweenStates:
    """Sweeping a cross section between two states with known endpoints.

    Both ends have the closed form, so the sweep between them needs no
    solution of its own: ``k`` must be bracketed by the endpoint values and
    move monotonically, because every intermediate set is physically
    between the two.
    """

    NU_FISSION = MG_CRITICAL_NU_FISSION

    def test_k_falls_monotonically_as_absorption_rises(self, verify) -> None:
        """From SS(sig_a low) to SS(sig_a high), bracketed and monotone."""
        low, high = 0.06, 0.12
        absorptions = np.linspace(low, high, 25)
        computed = np.array([
            solve_k(nu_fission=self.NU_FISSION, absorption=absorption)
            for absorption in absorptions
        ])
        analytic = np.array([
            one_group_k(self.NU_FISSION, absorption=absorption)
            for absorption in absorptions
        ])

        verify(Check(
            key="mgb/sweep/absorption/max-error",
            quantity=r"\(\max_j |k_j/\hat{k}_j - 1|\) over the "
                     r"\(\Sigma_a\) sweep",
            reference=0.0,
            computed=float(np.abs(computed / analytic - 1.0).max()),
            tolerance=1e-13, absolute=True,
            note="Twenty-five sets between the two endpoints, each against "
                 "its own closed form.",
        ))
        verify(Check.holds(
            key="mgb/sweep/absorption/monotone",
            quantity=r"monotone decreasing in \(\Sigma_a\)",
            condition=bool(np.all(np.diff(computed) < 0.0)),
            note="Every difference is negative, and the endpoints match the "
                 "closed form, so the sweep is bracketed by them.",
        ))
        verify(Check.holds(
            key="mgb/sweep/absorption/bracketed",
            quantity=r"bracketed by the endpoint values",
            condition=bool(computed.min() >= analytic.min() - 1e-13
                           and computed.max() <= analytic.max() + 1e-13),
        ))

    def test_k_rises_monotonically_with_production(self, verify) -> None:
        """And the other direction, which is linear in nu_Sigma_f exactly."""
        values = np.array([
            solve_k(nu_fission=nu_fission)
            for nu_fission in np.linspace(0.05, 0.12, 25)
        ])
        verify(Check.holds(
            key="mgb/sweep/production/monotone",
            quantity=r"monotone increasing in \(\nu\Sigma_f\)",
            condition=bool(np.all(np.diff(values) > 0.0)),
            note=r"Linear in $\nu\Sigma_f$ exactly, since it enters the "
                 r"closed form only as a factor.",
        ))

    def test_leakage_only_ever_removes(self, verify) -> None:
        """k(B^2) must be bounded above by k_inf, and fall with buckling."""
        k_inf = self.NU_FISSION / 0.08
        values = np.array([
            solve_k(nu_fission=self.NU_FISSION, buckling=buckling)
            for buckling in (0.0, 1e-3, 3.5e-3, 1e-2)
        ])
        verify(Check.holds(
            key="mgb/sweep/buckling/monotone",
            quantity=r"monotone decreasing in \(B^2\)",
            condition=bool(np.all(np.diff(values) < 0.0)),
        ))
        verify(Check.holds(
            key="mgb/sweep/buckling/bounded",
            quantity=r"bounded above by \(k_\infty\)",
            condition=bool(values.max() <= k_inf + 1e-13),
            note=r"Leakage only ever removes neutrons, so $k_\infty$ is the "
                 r"$B^2 \to 0$ limit and an upper bound.",
        ))


class TestMultigroupKineticsNullTransient:
    """The transient group solve, at a state that is not being driven.

    The point-kinetics null transient needs a bound written against
    ``kappa(V)`` and the elapsed time, ``10 eps kappa(V) (N + ||A|| N dt)``,
    because ``1/Lambda`` on the diagonal of ``A`` makes it stiff and its
    critical eigenvalue is zero only to roundoff.  This one does not: for a
    subcritical source-driven state the asymptotic rate is essentially zero,
    the step guard never binds, and the equilibrium holds to machine
    precision across eight decades of step size.
    """

    ABSORPTION = 0.10

    @pytest.mark.parametrize("dt", [1e-4, 1e-2, 1.0, 1e2, 1e4])
    def test_the_source_equilibrium_holds_at_any_step(self, dt,
                                                      verify) -> None:
        """Committed at equilibrium, marching must not move it."""
        kinetics = driven_kinetics(self.ABSORPTION)
        march_flux(kinetics, [self.ABSORPTION] * 200, dt)
        expected = fixed_source_flux(self.ABSORPTION)
        verify(Check(
            key=f"mgk/equilibrium/drift/dt={dt:g}",
            quantity=rf"drift, \(\Delta t = {dt:g}\,\)s",
            reference=0.0,
            computed=abs(float(kinetics.flux[0]) / expected - 1.0),
            tolerance=1e-14, absolute=True,
            note="Machine precision across eight decades of step size. The "
                 "point kinetics null transient needed a bound written "
                 "against $\\kappa(V)$ and the elapsed time; this one does "
                 "not, because for a subcritical source-driven state the "
                 "asymptotic rate is essentially zero and the matrix is not "
                 "stiff in the way $1/\\Lambda$ makes the point kinetics "
                 "matrix stiff." if dt == 1e4 else "",
        ))

    @pytest.mark.parametrize("absorption", [0.10, 0.13, 0.16])
    def test_the_equilibrium_is_the_closed_form(self, absorption,
                                                verify) -> None:
        """phi = S / (sig_a + D B^2 - nu_sig_f), not merely near it."""
        verify(Check(
            key=f"mgk/equilibrium/phi/sig_a={absorption}",
            quantity=rf"\(\phi_\infty\), \(\Sigma_a = {absorption}\)",
            reference=fixed_source_flux(absorption),
            computed=float(driven_kinetics(absorption).flux[0]),
            tolerance=1e-14,
        ))

    def test_precursors_hold_too(self, verify) -> None:
        """The delayed inventory is state as much as the flux is."""
        kinetics = driven_kinetics(self.ABSORPTION)
        start = kinetics.precursors.copy()
        march_flux(kinetics, [self.ABSORPTION] * 500, 0.5)
        verify(Check(
            key="mgk/equilibrium/precursors",
            quantity=r"\(\max_i |C_i/C_i(0) - 1|\) after 500 steps",
            reference=0.0,
            computed=float(np.abs(kinetics.precursors / start - 1.0).max()),
            tolerance=1e-12, absolute=True,
        ))

    @pytest.mark.parametrize("absorption", [0.10, 0.16])
    def test_the_reference_generator_holds_the_committed_state(
        self, absorption, verify
    ) -> None:
        """``A x + s = 0`` at the component's own equilibrium.

        The reference generator in ``tests/reference/multigroup.py`` is
        assembled from the group constants independently of the component:
        loss and production operators, the prompt spectrum reused as the
        delayed one, the velocity on the flux rows and on the source but
        not on the precursor rows.  This is the test that it was assembled
        the *same* way -- the committed equilibrium is a vector the
        component chose, and the reference generator must annihilate it.
        Everything below that compares against an exact solution rests on
        this row.
        """
        constants = one_group_constants(absorption)
        generator = multigroup_generator(constants)
        forcing = multigroup_source(constants, [MG_SOURCE])
        state = driven_kinetics(absorption).state
        residual = generator @ state + forcing
        verify(Check(
            key=f"mgk/equilibrium/generator/sig_a={absorption}",
            quantity=rf"\(\|Ax+s\|_\infty/\|s\|_\infty\), "
                     rf"\(\Sigma_a = {absorption}\)",
            reference=0.0,
            computed=float(np.abs(residual).max()
                           / np.abs(forcing).max()),
            tolerance=1e-12, absolute=True,
            note="The reference generator, built from the cross sections "
                 "alone, annihilates the equilibrium the component "
                 "committed to. Without this the exact transients below "
                 "would be comparing the code against a different model."
                 if absorption == 0.10 else "",
        ))


class TestMultigroupKineticsBetweenSteadyStates:
    """The transient group solve, between two fixed-source steady states.

    The same methodology as point kinetics, one level down: the amplitude
    the transient solves for must land where the steady balance says, and
    the path must stay inside the two.  Both endpoints have the one-group
    closed form, so nothing here rests on another solver.

    Marched at dt = 1 s, which does not resolve the prompt modes and does
    not need to: the destination is a steady state, and the fixed point of
    implicit Euler is the fixed point of the equations it discretizes.  The
    same transition at dt = 0.05 lands on the same flux to the same
    6.7e-16, twenty times slower.
    """

    LOW, HIGH = 0.10, 0.16   # absorption; k = 0.674 and 0.427
    #: Long enough for the delayed precursors to settle at either end.
    DT, HOLD = 1.0, 3_000
    #: The prompt stage is 2 ms at 1 us, which is 41 prompt time constants.
    STAGES = ((1e-6, 2_000), (1e-3, 2_000), (1.0, 3_000))
    #: Where the marched path is compared to the exact one, in seconds.
    SAMPLES = (1e-5, 5e-5, 5e-4, 1e-2, 1.0, 50.0, 500.0)

    def test_a_step_lands_on_the_other_steady_flux(self, verify) -> None:
        """From SS(low) to SS(high), bounded and monotone throughout."""
        start, end = fixed_source_flux(self.LOW), fixed_source_flux(self.HIGH)
        trace = march_flux(driven_kinetics(self.LOW),
                           [self.HIGH] * self.HOLD, self.DT)

        verify(Check(
            key="mgk/transition/end",
            quantity=r"\(\phi(\infty)\)",
            reference=end, computed=float(trace[-1]), tolerance=1e-9,
        ))
        verify(Check(
            key="mgk/transition/floor",
            quantity=r"minimum over the path",
            reference=end, computed=float(trace.min()), tolerance=1e-9,
            note="The minimum of the path is its destination: nothing "
                 "undershoots.",
        ))
        verify(Check.holds(
            key="mgk/transition/bounded",
            quantity=r"path inside \([\phi_2, \phi_1]\)",
            condition=bool(trace.min() >= end * (1.0 - 1e-9)
                           and trace.max() <= start * (1.0 + 1e-9)),
            note="Bounded by both steady states throughout.",
        ))
        verify(Check.holds(
            key="mgk/transition/monotone",
            quantity=r"monotone decreasing",
            condition=bool(np.all(np.diff(trace) <= 1e-9 * start)),
        ))

    def test_a_round_trip_closes_on_the_original_steady_flux(
        self, verify
    ) -> None:
        """Out and back, and the flux must be the one it left."""
        kinetics = driven_kinetics(self.LOW)
        march_flux(kinetics, [self.HIGH] * self.HOLD, self.DT)
        march_flux(kinetics, [self.LOW] * self.HOLD, self.DT)
        verify(Check(
            key="mgk/transition/round-trip",
            quantity=r"\(\phi\) after the round trip",
            reference=fixed_source_flux(self.LOW),
            computed=float(kinetics.flux[0]), tolerance=1e-9,
            note="Out and back closes on the flux it left.",
        ))

    def test_a_ramp_up_and_back_down_returns_to_where_it_started(
        self, verify
    ) -> None:
        """A linear sweep of absorption, out and back, with holds to settle."""
        ramp = 300
        up = list(np.linspace(self.LOW, self.HIGH, ramp))
        schedule = up + [self.HIGH] * self.HOLD + up[::-1] \
            + [self.LOW] * self.HOLD
        trace = march_flux(driven_kinetics(self.LOW), schedule, self.DT)

        low, high = (fixed_source_flux(self.HIGH),
                     fixed_source_flux(self.LOW))
        verify(Check(
            key="mgk/transition/ramp-out",
            quantity=r"\(\phi\) after the outward hold",
            reference=low, computed=float(trace[ramp + self.HOLD - 1]),
            tolerance=1e-9,
        ))
        verify(Check(
            key="mgk/transition/ramp-back",
            quantity=r"\(\phi\) after the return hold",
            reference=high, computed=float(trace[-1]), tolerance=1e-9,
            note="The precursors lag both ramps, so the holds are what the "
                 "state needs in order to catch up.",
        ))

    def test_the_transient_arrives_from_a_cold_start(self, verify) -> None:
        """Started empty, the source alone must fill it to the steady flux.

        The other direction from the tests above: not "does it stay", but
        "does it get there", from a state nowhere near the answer.
        """
        kinetics = driven_kinetics(self.LOW).set_state(
            np.zeros(1 + len(FRACTIONS))
        )
        trace = march_flux(kinetics, [self.LOW] * 4_000, self.DT)
        verify(Check(
            key="mgk/transition/cold-start",
            quantity=r"\(\phi\) from an empty start",
            reference=fixed_source_flux(self.LOW),
            computed=float(trace[-1]), tolerance=1e-6,
            note="Filled by the source alone, from zero flux and zero "
                 "precursors.",
        ))
        verify(Check.holds(
            key="mgk/transition/cold-start-monotone",
            quantity=r"monotone from the cold start",
            condition=bool(np.all(np.diff(trace) >= -1e-9 * trace[-1])),
        ))

    def test_the_prompt_stage_decays_at_the_prompt_rate(self, verify) -> None:
        """The fast stage of the step, against 1/[v(Sigma_r - (1-beta)nu Sigma_f)].

        Stepping absorption up collapses the flux in two stages: the prompt
        one, in which the delayed source is frozen and the flux relaxes at
        ``v (Sigma_a + D B^2 - (1-beta) nu Sigma_f)``, and the delayed one,
        which follows the longest-lived precursor group.  Self-scatter
        cancels from the prompt rate exactly as it cancels from the steady
        balance.

        The two are six decades apart, so the transient is marched in
        stages: 1 us for the prompt collapse, then 1 ms, then 1 s.
        """
        start = fixed_source_flux(self.LOW)
        end = fixed_source_flux(self.HIGH)
        kinetics = driven_kinetics(self.LOW)
        times, trace = staged_march(
            lambda dt, count: march_flux(kinetics, [self.HIGH] * count, dt),
            self.STAGES,
        )

        prompt = self.STAGES[0][1]
        plateau = float(trace[prompt - 1])
        tau = 1.0 / prompt_rate(self.HIGH)
        step = self.STAGES[0][0]
        # Implicit Euler reproduces a single mode with a rate of
        # ln(1 + dt/tau)/dt, which at dt = 0.02 tau is 1% slow; that is the
        # whole of the gap between the measured constant and the analytic
        # one, and the discrete form below is what pins it.
        discrete = step / np.log1p(step / tau)
        measured = 1.0 / decay_rate(times[:prompt], trace[:prompt], plateau,
                                    band=(0.5, 1e-2))

        verify(Check(
            key="mgk/transition/prompt-tau",
            quantity=r"prompt time constant (s)",
            reference=tau, computed=measured, tolerance=0.05,
            note=r"Analytic value $1/[v(\Sigma_a + DB^2 - (1-\beta)"
                 r"\nu\Sigma_f)]$; self-scatter cancels, as it does from "
                 r"the steady balance.",
        ))
        verify(Check(
            key="mgk/transition/prompt-tau-discrete",
            quantity=r"prompt time constant, discrete (s)",
            reference=float(discrete), computed=measured, tolerance=5e-3,
            note=rf"$\Delta t/\ln(1 + \Delta t/\tau)$ at "
                 rf"$\Delta t = 1\,\mu$s, which is what implicit Euler "
                 rf"reproduces: the measured constant is "
                 rf"{100.0 * (measured/tau - 1.0):+.1f}\% against the "
                 rf"continuum value "
                 rf"and that bias is the scheme's, not the model's.",
        ))
        verify(Check.reported(
            key="mgk/transition/prompt-fraction",
            quantity=r"prompt stage's share of the excursion",
            computed=float((plateau - start) / (end - start)),
            note=rf"The prompt stage carries almost all of it, in "
                 rf"$\sim{tau*1e6:.0f}\,\mu$s; the remainder takes the "
                 rf"minutes the precursors need.",
        ))

        residual = np.abs(trace - end)
        # After 300 s the faster precursor groups are gone; the lower end
        # of the band is what keeps the double-precision floor of the
        # residual out of the fit.
        tail = decay_rate(times, trace, end, after=300.0,
                          band=(1.0, 1e-6))
        lam = float(DECAY[0])
        verify(Check(
            key="mgk/transition/tail-rate",
            quantity=r"tail decay rate (1/s)",
            reference=lam, computed=tail, tolerance=2e-2,
            note=rf"Set by the longest-lived precursor group, "
                 rf"$\lambda_1 = {lam:g}\,$s$^{{-1}}$ "
                 rf"($1/\lambda_1 = {1.0/lam:.1f}\,$s), and not by anything "
                 rf"in the group structure of the flux.",
        ))
        verify(Check(
            key="mgk/transition/tail-rate-discrete",
            quantity=r"tail decay rate, discrete (1/s)",
            reference=float(np.log1p(lam * self.DT) / self.DT),
            computed=tail, tolerance=2e-3,
            note=r"$\ln(1 + \lambda_1 \Delta t)/\Delta t$ at "
                 r"$\Delta t = 1\,$s: the same first-order bias as the "
                 r"prompt stage, at the other end of the transient.",
        ))
        constants = one_group_constants(self.HIGH)
        generator = multigroup_generator(constants)
        forcing = multigroup_source(constants, [MG_SOURCE])
        verify(Check(
            key="mgk/transition/crossing",
            quantity=r"time to cover \(1-1/e\) (s)",
            reference=crossing_of(generator, forcing,
                                  one_group_state(self.LOW)),
            computed=crossing_time(times, trace), tolerance=5e-2,
            note=r"The analytic value is the root of "
                 r"$[\phi(t)-\phi_1]/(\phi_2-\phi_1) = 1-1/e$ on the "
                 r"exact solution, by bisection. For a single exponential "
                 r"the $1-1/e$ crossing \emph{is} the time constant; here "
                 r"it is the prompt one, because the prompt stage carries "
                 r"almost the whole excursion. The bound is loose because "
                 r"the level is crossed after only fifty steps of the "
                 r"first stage.",
        ))
        assert residual[-1] < 1e-9 * end

    def test_the_path_matches_the_exact_solution(self, verify) -> None:
        """The whole transient against ``e^{At}(x_0+A^{-1}s) - A^{-1}s``.

        After the step the cross sections are constant, so the
        ``(1 + 6)``-dimensional system is linear and its exact solution is
        the same eigendecomposition used for point kinetics, one level
        down.  The endpoint and envelope tests above need no closed form
        for the path; this one has it, and compares the marched flux to it
        at seven elapsed times from inside the prompt collapse to the end
        of the delayed approach.

        The start state is the closed form too --
        ``phi = S/(Sigma_a + DB^2 - nu Sigma_f)`` with
        ``C_i = beta_i beta nu Sigma_f phi/lambda_i`` -- so nothing here
        comes from the component being tested.
        """
        constants = one_group_constants(self.HIGH)
        generator = multigroup_generator(constants)
        forcing = multigroup_source(constants, [MG_SOURCE])
        initial = one_group_state(self.LOW)

        kinetics = driven_kinetics(self.LOW)
        times, trace = staged_march(
            lambda dt, count: march_flux(kinetics, [self.HIGH] * count, dt),
            self.STAGES,
        )

        # Implicit Euler is first order, so its error on a mode of time
        # constant tau is O(dt/tau). The fastest mode present is the
        # prompt one and the step that resolves it is the first stage's,
        # so that ratio -- 2% here -- is the bound.
        fastest = fastest_time_constant(generator)
        tolerance = self.STAGES[0][0] / fastest
        for sample in self.SAMPLES:
            index = int(np.argmin(np.abs(times - sample)))
            moment = float(times[index])
            exact = multigroup_exact(generator, forcing, initial, moment)[0]
            verify(Check(
                key=f"mgk/transition/exact/t={sample:g}",
                quantity=rf"\(\phi({moment:.4g}\,\)s\()\)",
                reference=float(exact), computed=float(trace[index]),
                tolerance=tolerance,
                note=rf"Pointwise against the exact solution of the "
                     rf"$(1+6)$ system over eight decades of elapsed "
                     rf"time. The bound is $\Delta t/\tau = "
                     rf"{tolerance:.2g}$ at $\Delta t = "
                     rf"{self.STAGES[0][0]:g}\,$s against the fastest "
                     rf"time constant of the generator, "
                     rf"$\tau = {fastest * 1e6:.1f}\,\mu$s, which is "
                     rf"the first-order error on that mode."
                     if sample == self.SAMPLES[0] else "",
            ))


class TestTwoGroupBalance:
    """Two groups, fast and thermal, with down-scatter and no up-scatter.

    That structure keeps the closed form: the thermal balance fixes the
    spectrum outright, ``phi_2/phi_1 = Sigma_1->2 / Sigma_r2``, and
    substituting it into the fast balance gives

        k = (nu_Sigma_f1 + nu_Sigma_f2 Sigma_1->2/Sigma_r2) / Sigma_r1 .

    Within-group scatter cancels in both groups, as it does in one, so the
    set carries 0.50 and 1.10 of it to make sure the cancellation is
    exercised rather than assumed.
    """

    ABSORPTIONS = (0.14, 0.20, 0.30, 0.45)

    @pytest.mark.parametrize("absorption", ABSORPTIONS)
    def test_k_matches_the_closed_form(self, absorption, verify) -> None:
        """The component's own eigenvalue solve, against the two-group k."""
        computed, _ = two_group_k_from_code(absorption)
        verify(Check(
            key=f"mg2/k/sig_a2={absorption}",
            quantity=rf"\(k\), \(\Sigma_{{a2}} = {absorption}\)",
            reference=two_group_k(absorption), computed=computed,
            tolerance=1e-13,
            note=r"$k$ from the rank-one closed form inside the component, "
                 r"against the two-group expression. The set is "
                 r"subcritical throughout, which is what the fixed-source "
                 r"tests below need." if absorption == 0.14 else "",
        ))

    @pytest.mark.parametrize("absorption", ABSORPTIONS)
    def test_the_spectrum_matches_the_closed_form(self, absorption,
                                                  verify) -> None:
        """phi_2/phi_1 = Sigma_1->2 / Sigma_r2, from the thermal balance."""
        _, ratio = two_group_k_from_code(absorption)
        verify(Check(
            key=f"mg2/k/spectrum/sig_a2={absorption}",
            quantity=rf"\(\phi_2/\phi_1\), \(\Sigma_{{a2}} = "
                     rf"{absorption}\)",
            reference=two_group_spectrum(absorption), computed=ratio,
            tolerance=1e-13,
            note=r"The eigenvalue fixes the shape and says nothing about "
                 r"the amplitude, so the spectrum is the other half of "
                 r"the closed form." if absorption == 0.14 else "",
        ))


class TestTwoGroupKineticsNullTransient:
    """The two-group transient solve at a state that is not being driven.

    The fixed-source equilibrium is the 2x2 linear solve
    ``(L - F) phi = S``, which with the source in the fast group alone
    comes out as ``phi_1 = S/[Sigma_r1 (1-k)]`` and
    ``phi_2 = S Sigma_1->2 / [Sigma_r1 Sigma_r2 (1-k)]``.
    """

    LOW = 0.14

    @pytest.mark.parametrize("absorption", [0.14, 0.30, 0.45])
    def test_the_equilibrium_is_the_closed_form(self, absorption,
                                                verify) -> None:
        """Both groups, against the 2x2 solve written out in closed form."""
        flux = driven_two_group_kinetics(absorption).flux
        expected = two_group_flux(absorption)
        for group in (0, 1):
            verify(Check(
                key=f"mgk2/equilibrium/phi{group + 1}/sig_a2={absorption}",
                quantity=rf"\(\phi_{group + 1}\), \(\Sigma_{{a2}} = "
                         rf"{absorption}\)",
                reference=float(expected[group]),
                computed=float(flux[group]), tolerance=1e-13,
                note=r"$\phi_1 = S\Sigma_{r2}/\det$, "
                     r"$\phi_2 = S\Sigma_{1\to2}/\det$ with "
                     r"$\det = \Sigma_{r1}\Sigma_{r2}(1-k)$, so both "
                     r"diverge as $k \to 1$ and neither involves an "
                     r"eigenvalue."
                     if absorption == 0.14 and group == 0 else "",
            ))

    @pytest.mark.parametrize("absorption", [0.14, 0.30])
    def test_the_reference_generator_holds_the_committed_state(
        self, absorption, verify
    ) -> None:
        """``A x + s = 0`` at the component's own two-group equilibrium.

        The same test as in one group, on the same builder at ``G = 2``:
        it is what says the generalized generator has the in-scatter, the
        two velocities and the fast-only source in the right places.
        """
        constants = two_group_constants(absorption)
        generator = multigroup_generator(constants)
        forcing = multigroup_source(constants, [MG2_SOURCE, 0.0])
        residual = generator @ driven_two_group_kinetics(absorption).state
        verify(Check(
            key=f"mgk2/equilibrium/generator/sig_a2={absorption}",
            quantity=rf"\(\|Ax+s\|_\infty/\|s\|_\infty\), "
                     rf"\(\Sigma_{{a2}} = {absorption}\)",
            reference=0.0,
            computed=float(np.abs(residual + forcing).max()
                           / np.abs(forcing).max()),
            tolerance=1e-12, absolute=True,
            note="The generalized builder at two groups, against the "
                 "state the component committed to."
                 if absorption == 0.14 else "",
        ))

    @pytest.mark.parametrize("dt", [1e-4, 1e-2, 1.0, 1e2, 1e4])
    def test_the_equilibrium_holds_at_any_step(self, dt, verify) -> None:
        """Committed at equilibrium, marching must not move either group.

        The fast group's speed is 45 times the thermal one, so the
        generator spans five decades in its own right -- and the
        equilibrium still holds at machine precision across eight decades
        of step size, because the fixed point of implicit Euler is the
        fixed point of the equations however large the step.
        """
        kinetics = driven_two_group_kinetics(self.LOW)
        march_spectrum(kinetics, [self.LOW] * 200, dt, "sig_a2")
        expected = two_group_state(self.LOW)
        verify(Check(
            key=f"mgk2/equilibrium/drift/dt={dt:g}",
            quantity=rf"drift, \(\Delta t = {dt:g}\,\)s",
            reference=0.0,
            computed=float(np.abs(kinetics.state / expected - 1.0).max()),
            tolerance=1e-12, absolute=True,
            note="Over flux and precursors together, across eight decades "
                 "of step size. The worst of them is the precursor "
                 "inventory at the smallest step, where 200 steps of "
                 "roundoff have accumulated." if dt == 1e4 else "",
        ))


class TestTwoGroupKineticsBetweenSteadyStates:
    """A step in thermal absorption, against the exact ``(2+6)`` transient.

    At constant cross sections the coupled system is linear, so the whole
    path is ``x(t) = e^{At}(x_0 + A^{-1}s) - A^{-1}s`` with ``A`` the
    generalized generator at ``G = 2``.  Both ends are the 2x2 closed
    form, the start state is built from it, and the exact solution covers
    everything between -- so the envelope checks are joined by a pointwise
    comparison over eight decades of elapsed time.
    """

    LOW, HIGH = 0.14, 0.30    # thermal absorption; k = 0.784 and 0.447
    #: Five stages, because the generator spans eight decades: the fast
    #: prompt mode is 3.2 us, the slow one 25 us, and the tail 81 s.
    STAGES = ((1e-8, 1_000), (1e-7, 3_000), (1e-5, 1_000), (1e-3, 1_000),
              (1.0, 3_000))
    #: Where the marched path is compared to the exact one, in seconds.
    SAMPLES = (1e-8, 3e-6, 3e-5, 1e-2, 1.0, 50.0, 500.0)
    #: Absolute floor for the monotonicity and envelope comparisons.
    SLACK = 1e-9

    @staticmethod
    def _staged():
        """March the step in stages, keeping both groups.

        Returns:
            ``(times, states)`` with ``states`` of shape ``(steps, 2)``.
        """
        kinetics = driven_two_group_kinetics(
            TestTwoGroupKineticsBetweenSteadyStates.LOW
        )
        blocks: list[np.ndarray] = []

        def step(dt, count):
            """One stage, recording the whole spectrum."""
            block = march_spectrum(
                kinetics,
                [TestTwoGroupKineticsBetweenSteadyStates.HIGH] * count,
                dt, "sig_a2",
            )
            blocks.append(block)
            return block[:, 0]

        times, _ = staged_march(
            step, TestTwoGroupKineticsBetweenSteadyStates.STAGES
        )
        return times, np.concatenate(blocks)

    def test_a_step_lands_on_the_other_steady_flux(self, verify) -> None:
        """Both groups land on the closed form, bounded and monotone."""
        _, states = self._staged()
        start, end = two_group_flux(self.LOW), two_group_flux(self.HIGH)
        for group in (0, 1):
            trace = states[:, group]
            verify(Check(
                key=f"mgk2/transition/end/g={group + 1}",
                quantity=rf"\(\phi_{group + 1}(\infty)\)",
                reference=float(end[group]), computed=float(trace[-1]),
                tolerance=1e-12,
            ))
            verify(Check.holds(
                key=f"mgk2/transition/bounded/g={group + 1}",
                quantity=rf"\(\phi_{group + 1}\) inside "
                         rf"\([\phi_2, \phi_1]\)",
                condition=bool(
                    trace.min() >= end[group] * (1.0 - self.SLACK)
                    and trace.max() <= start[group] * (1.0 + self.SLACK)
                ),
                note="Raising thermal absorption removes neutrons from "
                     "both groups, so both paths are bounded by their own "
                     "two equilibria." if group == 0 else "",
            ))
            verify(Check.holds(
                key=f"mgk2/transition/monotone/g={group + 1}",
                quantity=rf"\(\phi_{group + 1}\) monotone decreasing",
                condition=bool(np.all(
                    np.diff(trace) <= self.SLACK * start[group]
                )),
            ))

    def test_the_path_matches_the_exact_solution(self, verify) -> None:
        """Both groups, pointwise against the exact ``(2+6)`` solution."""
        times, states = self._staged()
        constants = two_group_constants(self.HIGH)
        generator = multigroup_generator(constants)
        forcing = multigroup_source(constants, [MG2_SOURCE, 0.0])
        initial = two_group_state(self.LOW)

        # First order, so the error on a mode of time constant tau is
        # O(dt/tau). The fastest mode is 3.2 us and the coarsest step
        # taken while it is still alive is the second stage's, so that
        # ratio -- 3% -- is the bound.
        fastest = fastest_time_constant(generator)
        tolerance = self.STAGES[1][0] / fastest
        for sample in self.SAMPLES:
            index = int(np.argmin(np.abs(times - sample)))
            moment = float(times[index])
            exact = multigroup_exact(generator, forcing, initial, moment)
            verify(Check(
                key=f"mgk2/transition/exact/t={sample:g}",
                quantity=rf"\(\max_g |\phi_g/\phi_g^{{\,\mathrm{{exact}}}}"
                         rf" - 1|\) at \({moment:.4g}\,\)s",
                reference=0.0,
                computed=float(
                    np.abs(states[index] / exact[:2] - 1.0).max()
                ),
                tolerance=tolerance, absolute=True,
                note=rf"Worst of the two groups, against "
                     rf"$e^{{At}}(x_0+A^{{-1}}s)-A^{{-1}}s$ on the "
                     rf"$(2+6)$ generator. The bound is "
                     rf"$\Delta t/\tau = {tolerance:.2g}$ at "
                     rf"$\Delta t = {self.STAGES[1][0]:g}\,$s against the "
                     rf"fastest time constant "
                     rf"$\tau = {fastest * 1e6:.2f}\,\mu$s."
                     if sample == self.SAMPLES[0] else "",
            ))

    def test_the_timescales_are_the_generators_eigenvalues(
        self, verify
    ) -> None:
        """The 1-1/e time and the tail rate, both from the exact solution."""
        times, states = self._staged()
        constants = two_group_constants(self.HIGH)
        generator = multigroup_generator(constants)
        forcing = multigroup_source(constants, [MG2_SOURCE, 0.0])
        trace = states[:, 0]
        end = float(two_group_flux(self.HIGH)[0])

        verify(Check(
            key="mgk2/transition/crossing",
            quantity=r"time to cover \(1-1/e\) (s)",
            reference=crossing_of(generator, forcing,
                                  two_group_state(self.LOW)),
            computed=crossing_time(times, trace), tolerance=1e-2,
            note=r"The root of $[\phi_1(t)-\phi_1^{(1)}]"
                 r"/(\phi_1^{(2)}-\phi_1^{(1)}) = 1-1/e$ on the exact "
                 r"solution. It lands between the two prompt time "
                 r"constants, because the prompt collapse carries almost "
                 r"the whole excursion here too.",
        ))

        tau = relaxation_time(generator)
        tail = decay_rate(times, trace, end, after=300.0, band=(1.0, 1e-6))
        verify(Check(
            key="mgk2/transition/tail-rate",
            quantity=r"tail decay rate (1/s)",
            reference=1.0 / tau, computed=tail, tolerance=1e-2,
            note=rf"$1/\tau$ from the slowest eigenvalue of the $(2+6)$ "
                 rf"generator, $\tau = {tau:.1f}\,$s. It is within "
                 rf"$2\times10^{{-4}}$ of $\lambda_1$: the tail is the "
                 rf"longest-lived precursor group and nothing in the "
                 rf"group structure of the flux.",
        ))
        verify(Check(
            key="mgk2/transition/tail-rate-discrete",
            quantity=r"tail decay rate, discrete (1/s)",
            reference=float(np.log1p(self.STAGES[-1][0] / tau)
                            / self.STAGES[-1][0]),
            computed=tail, tolerance=2e-3,
            note=r"$\ln(1 + \Delta t/\tau)/\Delta t$ at "
                 r"$\Delta t = 1\,$s, the rate implicit Euler reproduces "
                 r"at the step used. The tighter of the two, and it is "
                 r"what says the gap is the scheme's.",
        ))
