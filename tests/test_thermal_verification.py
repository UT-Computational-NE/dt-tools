"""Radial conduction, transient side: lumped limit, Richardson, composite.

``test_verification.py`` already covers the solid cylinder's steady state
exactly, and ``test_transitions.py`` covers the real TRIGA transient by an
envelope -- bounded by two steady states, with no closed form of its own.
Neither is a closed-form check of a *transient*.  This module adds three:

* the lumped-capacitance limit, the one case where the transient itself has
  a closed form (:class:`TestLumpedCapacitanceLimit`);
* a Richardson-extrapolated reference for the real four-layer TRIGA
  transient, which has no closed form but does have a smooth first-order
  scheme, so extrapolation from two step sizes estimates the exact
  transient to ``O(dt^2)`` (:class:`TestRichardsonReferenceForTheTrigaPin`);
* the steady closed form for a heated fuel region, a gap, and an unheated
  clad annulus -- exercising the whole series of resistances at once
  (:class:`TestCompositeTwoRegionSteadyState`).

Every comparison is recorded through the ``verify`` fixture, exactly as in
``test_verification.py`` and ``test_transitions.py``.
"""

from __future__ import annotations

import numpy as np

from dt_tools.components.thermal import triga_pin
from tests.reference import Check, error_ratios, observed_order
from tests.reference.thermal import (
    composite_pin,
    composite_power,
    composite_profile,
    lumped_cooling,
    lumped_heating,
    lumped_pin,
    lumped_steady,
    lumped_tau,
)


def worst_ratio(errors, target: float = 2.0) -> float:
    """The error ratio furthest from *target*, over one refinement study."""
    ratios = error_ratios(errors)
    return max(ratios, key=lambda ratio: abs(ratio - target))


class TestLumpedCapacitanceLimit:
    """The one thermal transient with a closed form: ``h R / k -> 0``.

    A solid cylinder whose conductivity makes the internal Biot number
    ``h R / k ~ 1e-4`` has (to that order) no internal gradient at all, so
    its volume average obeys a single lumped-capacitance ODE.  Stepped from
    a uniform temperature to the coolant temperature with no heat,

        T(t) = T_inf + (T0 - T_inf) exp(-t / tau),
        tau = rho c_p V / (h A) = rho c_p R / (2h) ;

    stepped from the coolant temperature to a new heated steady state,

        T(t) = T_ss - (T_ss - T0) exp(-t / tau) .

    ``FuelPin`` never knows it is being run in this limit -- it always
    solves the full radial problem -- so matching these closed forms is a
    check that the mesh, at a tiny Biot number, reproduces the limit it is
    supposed to.  What is left over is the scheme's own bias: implicit
    Euler is first order in time, so it is measured as such.
    """

    #: Times to compare pointwise, spanning a tenth of tau to four tau.
    TIMES = (5.0, 10.0, 20.0, 40.0, 80.0)
    DT = 0.02

    def _traces(self):
        """March the cooling and heating cases once, to ``TIMES[-1]``."""
        pin = lumped_pin()
        steps = int(round(self.TIMES[-1] / self.DT))
        wanted = {int(round(t / self.DT)) for t in self.TIMES}

        t0 = 600.0
        cooling_profile = np.full(pin.cells, t0)
        cooling = {}
        for index in range(1, steps + 1):
            cooling_profile = pin.solve(0.0, cooling_profile, self.DT)
            if index in wanted:
                cooling[index * self.DT] = pin.average(cooling_profile)

        power = 5.0e4
        heating_profile = np.full(pin.cells, pin.coolant_temperature)
        heating = {}
        for index in range(1, steps + 1):
            heating_profile = pin.solve(power, heating_profile, self.DT)
            if index in wanted:
                heating[index * self.DT] = pin.average(heating_profile)

        return t0, power, cooling, heating

    def test_cooling_to_the_coolant_matches_the_lumped_closed_form(
        self, verify
    ) -> None:
        """A step to no heat, against ``T_inf + (T0 - T_inf) exp(-t/tau)``."""
        t0, _, cooling, _ = self._traces()
        for t in self.TIMES:
            verify(Check(
                key=f"thermal/lumped/cooling/t={t:g}",
                quantity=rf"\(\bar{{T}}({t:g}\,\mathrm{{s}})\), cooling (K)",
                reference=float(lumped_cooling(t, t0)),
                computed=cooling[t], tolerance=1e-3,
                note=r"Volume-average temperature, at a Biot number of "
                     r"$10^{-4}$: the mesh is fully resolved, but the "
                     r"physics it reproduces is lumped."
                     if t == self.TIMES[0] else "",
            ))

    def test_heating_from_the_coolant_matches_the_lumped_closed_form(
        self, verify
    ) -> None:
        """A heat step from the coolant, against ``T_ss - (T_ss-T0)e^{-t/tau}``."""
        _, power, _, heating = self._traces()
        t_ss = lumped_steady(power)
        for t in self.TIMES:
            verify(Check(
                key=f"thermal/lumped/heating/t={t:g}",
                quantity=rf"\(\bar{{T}}({t:g}\,\mathrm{{s}})\), heating (K)",
                reference=float(lumped_heating(t, 300.0, t_ss)),
                computed=heating[t], tolerance=1e-3,
            ))

    def test_converges_at_first_order_in_the_step(self, verify) -> None:
        """Halving dt must halve the error against the closed form itself.

        No reference march is needed here, unlike the TRIGA case: the
        lumped closed form is exact, so the error at every step size is
        measured directly against it.
        """
        pin = lumped_pin()
        power = 5.0e4
        t_ss = lumped_steady(power)
        t_check = lumped_tau()
        exact = float(lumped_heating(t_check, 300.0, t_ss))

        dts = (0.2, 0.1, 0.05, 0.025)
        errors = []
        for dt in dts:
            profile = np.full(pin.cells, pin.coolant_temperature)
            for _ in range(int(round(t_check / dt))):
                profile = pin.solve(power, profile, dt)
            errors.append(abs(pin.average(profile) / exact - 1.0))

        for dt, error in zip(dts, errors):
            verify(Check.reported(
                key=f"thermal/order_time/error/dt={dt:g}",
                quantity=rf"relative error at \(\Delta t = {dt:g}\,\)s",
                computed=error,
            ))
        verify(Check(
            key="thermal/order_time/ratio",
            quantity=r"worst error ratio per halving",
            reference=2.0, computed=worst_ratio(errors), tolerance=0.1,
        ))
        verify(Check(
            key="thermal/order_time/slope",
            quantity=r"observed temporal order",
            reference=1.0, computed=observed_order(dts, errors), tolerance=0.1,
            note="Implicit Euler, measured against the lumped closed form "
                 rf"at \(t = \tau = {t_check:g}\,\)s.",
        ))


class TestRichardsonReferenceForTheTrigaPin:
    """A Richardson-extrapolated reference where no closed form exists.

    The real four-layer TRIGA element -- Zr rod, UZrH fuel, helium gap,
    steel clad, all with temperature-dependent properties -- has no
    closed-form transient.  ``test_transitions.py`` therefore only bounds
    it between two steady states.  For a first-order scheme, Richardson
    extrapolation from two step sizes,

        T_R = 2 T(dt/2) - T(dt) ,

    cancels the leading ``O(dt)`` error term and estimates the exact
    transient to ``O(dt^2)``.  ``triga_surface_htc`` makes the film
    coefficient a function of total core power, so the problem is
    nonlinear in the state -- but Richardson extrapolation only assumes a
    smooth first-order local truncation error, which a Newton-converged
    step of a smooth nonlinear scheme still has, so it applies here too.

    The same power step as :class:`~tests.test_transitions.
    TestFuelPinBetweenSteadyStates` -- 100 kW to 400 kW -- marched at three
    step sizes over a window just past the 1-1/e crossing (about 35 s).
    """

    LOW, HIGH = 1.0e5, 4.0e5
    DT, WINDOW = 0.5, 40.0

    def _traces(self):
        """The fuel volume-average trace at dt, dt/2 and dt/4."""
        pin = triga_pin()
        cold = pin.solve(self.LOW)

        def march(dt):
            profile = cold.copy()
            steps = int(round(self.WINDOW / dt))
            trace = np.empty(steps)
            for index in range(steps):
                profile = pin.solve(self.HIGH, profile, dt)
                trace[index] = pin.average(profile, heated_only=True)
            return trace

        return pin, march(self.DT), march(self.DT / 2.0), march(self.DT / 4.0)

    def test_the_two_extrapolations_agree_far_better_than_the_raw_traces(
        self, verify
    ) -> None:
        """T_R(dt,dt/2) against T_R(dt/2,dt/4): both O(dt^2), so far closer
        to each other than the raw traces at dt and dt/2 are.

        Raw traces one refinement apart differ by ``O(dt)``; the two
        extrapolations, each accurate to ``O(dt^2)``, differ only by the
        next-order term and so must agree by roughly another factor of
        ``dt`` on top of the usual factor of four from halving twice --
        several times ten for the step sizes used here.
        """
        _, coarse, mid, fine = self._traces()
        mid_at_coarse = mid[1::2]
        fine_at_mid = fine[1::2]

        richardson_1 = 2.0 * mid_at_coarse - coarse
        richardson_2 = 2.0 * fine_at_mid - mid
        richardson_2_at_coarse = richardson_2[1::2]

        raw_diff = float(np.abs(coarse - mid_at_coarse).max())
        richardson_diff = float(
            np.abs(richardson_1 - richardson_2_at_coarse).max()
        )
        ratio = raw_diff / richardson_diff

        verify(Check.reported(
            key="thermal/richardson/raw-diff",
            quantity=r"max \(|T(\Delta t) - T(\Delta t/2)|\) (K)",
            computed=raw_diff,
        ))
        verify(Check.reported(
            key="thermal/richardson/extrapolated-diff",
            quantity=r"max \(|T_R(\Delta t,\Delta t/2) - "
                     r"T_R(\Delta t/2,\Delta t/4)|\) (K)",
            computed=richardson_diff,
        ))
        verify(Check.holds(
            key="thermal/richardson/agreement",
            quantity=r"extrapolations agree \(>20\times\) better than the "
                     r"raw traces",
            condition=ratio > 20.0,
            note=rf"Observed factor {ratio:.0f}: the raw traces one "
                 rf"refinement apart differ at \(O(\Delta t)\), the "
                 rf"extrapolations only at \(O(\Delta t^2)\), so halving "
                 rf"\(\Delta t\) twice more should buy roughly another "
                 rf"factor of \(\Delta t/\tau\) beyond the usual factor of "
                 rf"four.",
        ))

    def test_the_finest_raw_trace_deviates_by_the_expected_first_order_amount(
        self, verify
    ) -> None:
        """T(dt/4) against T_R(dt/2, dt/4): the gap is the dt/4 solution's
        own first-order error, predictable from the coarser refinement.

        The Richardson estimate is accurate to ``O(dt^2)``, so comparing
        the raw ``dt/4`` trace to it isolates the ``dt/4`` solution's own
        first-order error.  That error's constant is measured independently
        from the raw ``dt`` and ``dt/2`` traces -- ``C = 2|T(dt)-T(dt/2)|
        / dt``, since two traces one halving apart differ by ``C dt/2`` --
        and the predicted error at ``dt/4``, ``C dt/4``, is what the
        tolerance below is built from rather than picked.
        """
        pin, coarse, mid, fine = self._traces()
        mid_at_coarse = mid[1::2]
        fine_at_mid = fine[1::2]
        richardson_2 = 2.0 * fine_at_mid - mid

        raw_diff = float(np.abs(coarse - mid_at_coarse).max())
        constant = 2.0 * raw_diff / self.DT
        predicted = constant * (self.DT / 4.0)

        scale = abs(
            pin.average(pin.solve(self.HIGH), heated_only=True)
            - pin.average(pin.solve(self.LOW), heated_only=True)
        )
        deviation = float(np.abs(fine_at_mid - richardson_2).max())

        verify(Check(
            key="thermal/richardson/deviation",
            quantity=r"max \(|T(\Delta t/4) - T_R(\Delta t/2,\Delta t/4)|"
                     r"\,/\,\Delta T_{\mathrm{fuel}}\)",
            reference=predicted / scale, computed=deviation / scale,
            tolerance=0.25,
            note=rf"Predicted from the first-order constant fitted to the "
                 rf"coarser pair, \(C = {constant:.4f}\,\)K/s, against "
                 rf"\(\Delta T_{{\mathrm{{fuel}}}} = {scale:.1f}\,\)K -- a "
                 rf"path comparison the envelope test cannot make, since it "
                 rf"has no reference transient to compare against at all.",
        ))

    def test_the_order_from_three_traces_is_one(self, verify) -> None:
        """Errors against the best available reference: the finest
        extrapolation itself, since no closed form exists to use instead."""
        _, coarse, mid, fine = self._traces()
        mid_at_coarse = mid[1::2]
        fine_at_coarse = fine[3::4]
        fine_at_mid = fine[1::2]
        reference = (2.0 * fine_at_mid - mid)[1::2]

        dts = (self.DT, self.DT / 2.0, self.DT / 4.0)
        errors = [
            float(np.abs(coarse - reference).max()),
            float(np.abs(mid_at_coarse - reference).max()),
            float(np.abs(fine_at_coarse - reference).max()),
        ]

        for dt, error in zip(dts, errors):
            verify(Check.reported(
                key=f"thermal/richardson/order/error/dt={dt:g}",
                quantity=rf"max error at \(\Delta t = {dt:g}\,\)s (K)",
                computed=error,
            ))
        verify(Check(
            key="thermal/richardson/order/ratio",
            quantity=r"worst error ratio per halving",
            reference=2.0, computed=worst_ratio(errors), tolerance=0.1,
        ))
        verify(Check(
            key="thermal/richardson/order/slope",
            quantity=r"observed temporal order",
            reference=1.0, computed=observed_order(dts, errors), tolerance=0.1,
            note="Against the Richardson estimate from the two finest "
                 "traces, itself accurate to a much higher order, standing "
                 "in for the exact solution this geometry has none of.",
        ))


class TestCompositeTwoRegionSteadyState:
    """The whole series resistance -- fuel, gap, clad, film -- closed form.

    For a heated fuel cylinder of radius ``R_f`` and constant conductivity
    ``k_f``, a gap conductance ``h_gap``, an unheated clad annulus of
    constant conductivity ``k_c`` out to ``R_o``, and a convective surface:

        T_o = T_inf + q R_f^2 / (2 h R_o)                        (film)
        T(r) = T_o + q R_f^2/(2k_c) ln(R_o/r),  R_g <= r <= R_o   (clad)
        T_i = T(R_g) + q'' / h_gap,  q'' = q R_f / 2              (gap)
        T(r) = T_i + q (R_f^2 - r^2) / (4 k_f),  0 <= r <= R_f    (fuel)

    ``test_thermal.py`` checks pieces of this in isolation --
    ``test_unheated_annulus_is_logarithmic`` and
    ``test_gap_adds_the_expected_temperature_drop``.  This assembles the
    whole stack into one profile and checks it cell by cell, which is also
    what says the clad excursion in
    :meth:`~tests.test_transitions.TestFuelPinBetweenSteadyStates.
    test_the_clad_dips_below_the_cold_profile_as_the_film_improves` is a
    dip below a *correctly solved* steady state and not an artefact of a
    wrong one.
    """

    COUNTS = (10, 20, 40, 80, 160)

    def test_matches_the_composite_closed_form_at_second_order(
        self, verify
    ) -> None:
        """Doubling the mesh must quarter the error, cell by cell."""
        widths, errors = [], []
        for cells in self.COUNTS:
            pin = composite_pin(cells, cells)
            profile = pin.solve(composite_power())
            centres = (pin.r_in + pin.r_out) / 2.0
            widths.append(0.009 / cells)
            errors.append(
                float(np.abs(profile - composite_profile(centres)).max())
            )

        for cells, error in zip(self.COUNTS, errors):
            verify(Check.reported(
                key=f"thermal/composite/error/cells={cells}",
                quantity=rf"max error, {cells} cells per region (K)",
                computed=error,
            ))
        verify(Check(
            key="thermal/composite/ratio",
            quantity=r"worst error ratio per doubling",
            reference=4.0,
            computed=max(error_ratios(errors), key=lambda r: abs(r - 4.0)),
            tolerance=0.05,
        ))
        verify(Check(
            key="thermal/composite/slope",
            quantity=r"observed spatial order",
            reference=2.0, computed=observed_order(widths, errors),
            tolerance=0.1,
            note="Second order across a material change and a gap, both "
                 "sitting exactly on a cell face, provided the gap face "
                 "conductance carries its own half-cell resistances -- "
                 "leaving them out would drop this to first order.",
        ))

    def test_the_steady_state_conserves_energy(self, verify) -> None:
        """The heat crossing the clad surface must equal what the fuel made."""
        pin = composite_pin()
        power = composite_power()
        profile = pin.solve(power)
        verify(Check(
            key="thermal/composite/energy-balance",
            quantity=r"surface heat flow vs. fuel power (W)",
            reference=power, computed=pin.surface_heat_flow(profile, power),
            tolerance=1e-8,
        ))
