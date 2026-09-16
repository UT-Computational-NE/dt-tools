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
from dt_tools.components.thermal import triga_pin, triga_surface_htc
from tests.reference import (
    BETA,
    Check,
    DECAY,
    FRACTIONS,
    GENERATION,
    MG_CRITICAL_NU_FISSION,
    crossing_time,
    decay_rate,
    driven_kinetics,
    fixed_source_flux,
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


def dollars(reactivity: float) -> str:
    """The reactivity as a LaTeX label in dollars."""
    return rf"\({reactivity / BETA:g}\,\$\)"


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
    STEPS = 200

    def roundoff_bound(self, reactivity: float, dt: float) -> float:
        """The relative drift attributable to the solve, at this step."""
        conditioning = np.linalg.cond(
            np.eye(len(FRACTIONS) + 1) - dt * kinetics_matrix(reactivity)
        )
        return self.SLACK * sys.float_info.epsilon * conditioning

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
            note=r"Bound is $100\,\varepsilon\,\kappa(I - \Delta t A)$, "
                 r"not a chosen number." if dt == 1e4 else "",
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
            quantity=rf"drift, \(\rho = -2\,\$\), \(\Delta t = {dt:g}\,\)s",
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
            quantity=rf"\(n_{{\mathrm{{eq}}}}\), {dollars(reactivity)}",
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

    The *time* it takes is analytic too: the approach is a sum of the seven
    modes of ``A(rho2)``, and its final decay is the slowest of them.
    """

    DT, STEPS = 0.05, 40_000

    @pytest.mark.parametrize("first,second", [(-1.0, -3.0), (-3.0, -1.0),
                                             (-0.5, -9.0)])
    def test_a_step_lands_on_the_other_equilibrium(self, first, second,
                                                   verify) -> None:
        """From SS(rho1) to SS(rho2), bounded and monotone throughout."""
        start, end = first * BETA, second * BETA
        low, high = sorted(
            (source_equilibrium(start), source_equilibrium(end))
        )
        target = source_equilibrium(end)
        case = f"{first}$:{second}$"

        trace = march_kinetics(source_kinetics(start), end, self.DT,
                               self.STEPS)
        times = np.arange(1, self.STEPS + 1) * self.DT

        verify(Check(
            key=f"pke/transition/{case}/end",
            quantity=rf"\(n(\infty)\), {dollars(start)} \(\to\) "
                     rf"{dollars(end)}",
            reference=target, computed=float(trace[-1]), tolerance=1e-6,
        ))
        falling = target < trace[0]
        verify(Check(
            key=f"pke/transition/{case}/extreme",
            quantity=(rf"minimum over the path, {dollars(end)}" if falling
                      else rf"maximum over the path, {dollars(end)}"),
            reference=target,
            computed=float(trace.min() if falling else trace.max()),
            tolerance=1e-9,
            note="The extreme of the path is its destination, to one part "
                 "in a billion: nothing overshoots." if second < first
                 else "",
        ))
        verify(Check.holds(
            key=f"pke/transition/{case}/bounded",
            quantity=rf"path inside \([n_1, n_2]\), {dollars(end)}",
            condition=bool(trace.min() >= low * (1.0 - 1e-9)
                           and trace.max() <= high * (1.0 + 1e-9)),
            note="Bounded by the two equilibria, so the path never leaves "
                 "the interval between them." if second < first else "",
        ))
        steps = np.diff(trace)
        verify(Check.holds(
            key=f"pke/transition/{case}/monotone",
            quantity=rf"monotone, {dollars(start)} \(\to\) {dollars(end)}",
            condition=bool(np.all(steps >= -1e-9 * high)
                           or np.all(steps <= 1e-9 * high)),
            note="A monotone insertion must give a monotone power.",
        ))

        tau = relaxation_time(kinetics_matrix(end))
        measured = decay_rate(times, trace, target, after=5.0 * tau,
                              band=(1.0, 1e-12))
        verify(Check(
            key=f"pke/transition/{case}/tail-rate",
            quantity=rf"tail decay rate (1/s), {dollars(end)}",
            reference=1.0 / tau, computed=measured, tolerance=1e-2,
            note=rf"The final approach decays at the slowest eigenvalue of "
                 rf"$A(\rho_2)$, $\tau = {tau:.1f}\,$s, set by the "
                 rf"longest-lived precursor group." if second < first else "",
        ))
        verify(Check.reported(
            key=f"pke/transition/{case}/crossing",
            quantity=rf"time to cover \(1-1/e\) (s), {dollars(end)}",
            computed=crossing_time(times, trace),
            note="Reported, not asserted against the eigenvalue: most of "
                 "the excursion is carried by the faster modes, so the "
                 "bulk transition is quicker than the slowest time "
                 "constant." if second < first else "",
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
        pin = triga_pin()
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

        ``triga_surface_htc`` is a function of *total core power*, so a
        power step improves the film coefficient at the instant it is
        applied -- 800 to 957 W/m^2/K here -- while the extra heat has not
        yet crossed the gap.  For a moment the clad is better cooled at the
        same heat flux, so it cools.

        Asserted rather than tolerated: it is real, it is confined to the
        unheated clad, and it is a fraction of a kelvin.  A regression that
        made the film coefficient constant would remove it.
        """
        pin = triga_pin()
        cold = pin.solve(self.LOW)
        trace = march_pin(pin, cold, self.HIGH, self.DT, 400)
        floor = np.minimum(trace.min(axis=0), cold)
        excursion = floor - cold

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
                 rf"$h(P)$ rises from {triga_surface_htc(self.LOW):.0f} to "
                 rf"{triga_surface_htc(self.HIGH):.0f}\,W/m$^2$/K the "
                 rf"instant the power is applied, while the extra heat has "
                 rf"not yet crossed the gap, so for a moment the clad is "
                 rf"better cooled at the same heat flux.",
        ))
        verify(Check.holds(
            key="pin/transition/clad-dip-bounded",
            quantity=r"clad dip in \((-1, -0.1)\,\)K, and in the clad",
            condition=bool(-1.0 < excursion.min() < -0.1
                           and not pin.heated[int(excursion.argmin())]),
        ))

    def test_a_round_trip_closes_on_the_original_steady_state(
        self, verify
    ) -> None:
        """Up to SS(high), back down to SS(low), and it must be SS(low).

        The stored energy that went in has to come back out.  Nothing about
        the path is prescribed, but the destination is, twice over.
        """
        pin = triga_pin()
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
        into the same group, so self-scatter is a pure identity here.  Ten
        thousand-fold changes to it must not move ``k`` at all.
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

    The point-kinetics null transient drifts with ``cond(I - dt A)`` because
    ``1/Lambda`` sits on that matrix's diagonal.  This one does not: for a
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
                 "point kinetics null transient needed a tolerance "
                 "proportional to $\\kappa(I-\\Delta t A)$; this one does "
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
    #: The prompt stage is 2 ms at 1 us, which is 41 prompt time constants.
    STAGES = ((1e-6, 2_000), (1e-3, 2_000), (1.0, 3_000))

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
        verify(Check.reported(
            key="mgk/transition/crossing",
            quantity=r"time to cover \(1-1/e\) (s)",
            computed=crossing_time(times, trace),
            note=r"For a single exponential the $1-1/e$ crossing "
                 r"\emph{is} the time constant; here it is the prompt one, "
                 r"because the prompt stage carries almost the whole "
                 r"excursion.",
        ))
        assert residual[-1] < 1e-9 * end
