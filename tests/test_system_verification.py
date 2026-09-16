"""Verification through the Twin, not only through a direct component call.

Everything in ``test_verification.py`` either calls a component's own
solve or drives a bare fixed-point recursion by hand.  The closed-loop
feedback steady state there is the one exception -- and even Anderson and
``Progress`` are checked standalone, on ``anderson.next`` calls or on a
synthetic residual sequence, never through a twin actually iterating a
coupled group.

This file closes that gap: every check here runs a
:class:`~dt_tools.core.twin.Twin`, so what is being verified includes the
graph resolution and the coupled-group iteration, not only the physics or
the numerics underneath them.

All recorded under the existing ``system/`` chapter prefix, so they appear
in the "Closed loop (system level)" section of the report.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dt_tools.core.accelerate import ANDERSON
from dt_tools.core.resolve import ConvergenceError
from tests.reference import Check
from tests.reference.affine import GAIN_A, GAIN_B, loop_fixed_point
from tests.reference.kinetics import BETA
from tests.reference.marching import decay_rate
from tests.reference.system import (
    THERMAL_POWER_REF,
    THERMAL_REFERENCE_TEMP,
    gauss_seidel_predicted_sweeps,
    multirate_two_leg_twin,
    thermal_loop_twin,
    thermal_steady_power,
    two_leg_twin,
)
# A plain module import, not ``from ... import TestRateDeadlinesAreExact...``:
# pytest collects test classes from a module's own globals, so importing the
# class by name here would make it run a second time, as part of this file.
from tests import test_verification


class TestAndersonInsideATwin:
    """Anderson acceleration as the twin actually runs it, not called bare.

    The two-leg loop's coupled group exchanges two keys, ``x`` and ``y``
    (:attr:`~dt_tools.core.resolve.CoupledGroup.internal_keys` is both,
    since each is produced and consumed inside the cycle) -- but after any
    Gauss-Seidel sweep ``y`` is an *exact* affine function of the ``x`` that
    sweep just produced, ``y = b x + d``.  So although the twin watches a
    pair, the residual direction from one sweep to the next always lies
    along the same line: the pair is a rank-one problem in a
    two-dimensional coat, and a history of depth 1 is enough to span it.

    Counting sweeps the way the twin actually takes them (the first is
    always a plain Gauss-Seidel seed, since nothing exists yet to compare
    against): sweep 1 seeds; sweep 2 is the first comparable Gauss-Seidel
    sweep, giving one residual; sweep 3 is still plain Picard, since
    Anderson needs *two* residuals before it has a secant to fit; between
    sweeps 3 and 4 the fit is exact, so sweep 4 already lands within
    roundoff of ``x*``; sweep 5 sees a residual small enough to be judged
    converged. That is ``depth + 4`` sweeps for ``depth = 1`` -- the two
    extra against the ``depth + 2`` of a bare ``Anderson.next`` loop are the
    seed and the final confirming sweep, which the twin always spends and
    the bare loop in ``TestAndersonOnALinearFixedPoint`` does not.  Measured
    directly: the count is exactly 5 for every depth from 1 to 4, and for
    every one of the three ``(a, b)`` pairs
    ``TestCoupledGroupFindsTheExactFixedPoint`` uses -- depth beyond the
    intrinsic rank does not help, but the bound still holds.
    """

    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_terminates_within_depth_plus_four_sweeps(
        self, depth, verify
    ) -> None:
        """Finite termination, counted in the twin's own sweeps."""
        twin, upper, _lower = two_leg_twin(
            atol=1e-14, rtol=1e-13, max_iterations=200,
            acceleration=ANDERSON, acceleration_depth=depth,
        )
        twin.set_initial_data({"y": 37.0})
        ctx = twin.step({})
        star = loop_fixed_point()
        sweeps = upper.calls

        verify(Check.holds(
            key=f"system/anderson_loop/bound/depth={depth}",
            quantity=rf"sweeps \(\le\) depth + 4, depth \(= {depth}\)",
            condition=sweeps <= depth + 4,
            note="Finite termination inside the twin: the rank-one "
                 "coupling means the bound does not tighten with depth, "
                 "it is exact at depth 1 already." if depth == 1 else "",
        ))
        verify(Check(
            key=f"system/anderson_loop/fixed_point/depth={depth}",
            quantity=rf"\(x^{{*}}\) via Anderson-in-twin, depth \(= {depth}\)",
            reference=star, computed=float(ctx["x"]), tolerance=1e-9,
            absolute=True,
        ))

    def test_far_fewer_sweeps_than_plain_gauss_seidel_needs(
        self, verify
    ) -> None:
        """5 sweeps against the ``log(tol)/log(|ab|)`` Gauss-Seidel needs.

        Both loops are held to the same relative stopping tolerance, so the
        comparison is apples to apples: Gauss-Seidel's own contraction rate
        (``a b`` per sweep, asserted exactly in
        ``test_verification.py``) predicts how many sweeps it needs to
        reach that tolerance from an order-one start, and Anderson-in-twin
        is measured against that formula rather than against a second run
        of plain Gauss-Seidel.
        """
        twin, upper, _lower = two_leg_twin(
            atol=1e-14, rtol=1e-13, max_iterations=50,
            acceleration=ANDERSON, acceleration_depth=1,
        )
        twin.set_initial_data({"y": 37.0})
        twin.step({})
        anderson_sweeps = upper.calls

        predicted = gauss_seidel_predicted_sweeps(1e-13, GAIN_A * GAIN_B)
        verify(Check.reported(
            key="system/anderson_loop/gauss_seidel_predicted",
            quantity=r"Gauss--Seidel sweeps predicted, "
                     r"\(\log(\mathrm{tol})/\log(|ab|)\)",
            computed=predicted,
            note="Compared against Anderson-in-twin's measured count "
                 "below, not asserted itself: it is a formula, not a "
                 "run of the code.",
        ))
        verify(Check.holds(
            key="system/anderson_loop/gauss_seidel_ratio",
            quantity=r"Anderson-in-twin sweeps \(< \tfrac{1}{3}\) the "
                     r"Gauss--Seidel prediction",
            condition=anderson_sweeps * 3 < predicted,
            note=rf"{anderson_sweeps} sweeps against a predicted "
                 rf"{predicted:.1f} for plain Gauss--Seidel.",
        ))


class TestProgressInsideATwin:
    """``Progress`` fed by an actual coupled-group iteration, not a script.

    ``TestProgressOnAGeometricResidual`` hands the estimator a sequence it
    manufactured by hand. Here the twin's own plain Gauss-Seidel sweeps
    supply it instead, and the two things checked are the same identity
    applied to a real run: the observed rate must be ``a b`` (the
    contraction the loop actually has), and the projected sweep count to
    convergence must match how many more sweeps the loop actually needs.
    """

    @staticmethod
    def _progress_at(max_iterations: int):
        """Run the plain loop to a deliberately short cap and keep the error."""
        twin, _upper, _lower = two_leg_twin(
            atol=1e-14, rtol=1e-13, max_iterations=max_iterations,
        )
        twin.set_initial_data({"y": 37.0})
        with pytest.raises(ConvergenceError) as excinfo:
            twin.step({})
        return excinfo.value.progress

    def test_the_observed_rate_is_the_gain_product(self, verify) -> None:
        """``Progress.rate`` on the twin's own sweeps, against ``a b``.

        Capped well short of convergence (20 sweeps, against roughly 25
        needed at this tolerance) so that the rate is measured on the
        loop's ordinary sweeps rather than on the handful right at the
        fixed point, where rounding noise dominates the ratio.
        """
        progress = self._progress_at(20)
        verify(Check(
            key="system/anderson_loop/progress_rate",
            quantity=r"\texttt{Progress.rate} on the twin's Gauss--Seidel "
                     r"sweeps",
            reference=GAIN_A * GAIN_B, computed=float(progress.rate),
            tolerance=1e-5,
        ))

    def test_remaining_predicts_the_actual_extra_sweeps(self, verify) -> None:
        """``ceil(remaining())`` matches how many more sweeps convergence needs.

        Cap the loop at 20 sweeps (short of convergence), read
        ``progress.remaining()`` -- the projected number of further sweeps
        at the observed rate -- and then actually look for the smallest
        cap that lets the same loop converge.  The two must agree: that is
        what "the estimate is consistent with the geometric tail" means
        for a real run, as opposed to the exact algebra checked on a
        synthetic ``e_k = e_0 r^k`` sequence.
        """
        progress = self._progress_at(20)
        predicted_extra = math.ceil(progress.remaining())

        actual_extra = None
        for extra in range(0, 20):
            twin, _upper, _lower = two_leg_twin(
                atol=1e-14, rtol=1e-13, max_iterations=20 + extra,
            )
            twin.set_initial_data({"y": 37.0})
            try:
                twin.step({})
            except ConvergenceError:
                continue
            actual_extra = extra
            break
        assert actual_extra is not None, "did not converge within 40 sweeps"

        verify(Check(
            key="system/anderson_loop/progress_remaining",
            quantity=r"\(\lceil\texttt{remaining()}\rceil\) vs. actual "
                     r"extra sweeps to converge",
            reference=float(actual_extra), computed=float(predicted_extra),
            tolerance=0.0, absolute=True,
        ))


class TestMultirateFixedPoint:
    """One leg on a slower cadence still reaches the single-rate fixed point.

    The lower leg (``y = b x + d``) runs only every *interval* seconds of
    model time; the upper leg runs every step.  With the inputs held fixed
    throughout the march, the closed-loop steady state does not depend on
    which component ran on which step -- a component that is not due simply
    holds the value it last published (``dt_tools.core.rates``) -- so the
    state must settle on the same ``x* = (c + a d)/(1 - a b)`` as the
    always-on loop.  What multi-rate execution can still get wrong is
    *when* the slow leg runs at all, which is checked against the exact
    ``k_n = 1 + ceil(n T/dt)`` firing schedule already verified in
    ``TestRateDeadlinesAreExactArithmetic``, reusing its helper rather than
    recomputing the formula.
    """

    def test_settles_on_the_single_rate_fixed_point(self, verify) -> None:
        """Final state matches ``x*`` despite the split cadence."""
        interval, dt, steps = 1.0, 0.1, 30
        twin, _upper, _lower = multirate_two_leg_twin(
            interval, atol=1e-14, rtol=1e-13, max_iterations=200,
        )
        twin.set_initial_data({"y": 37.0})
        ctx = None
        for _ in range(steps):
            ctx = twin.step({"dt": dt})

        star = loop_fixed_point()
        verify(Check(
            key="system/multirate/fixed_point",
            quantity=r"\(x^{*}\), lower leg on a 10x slower cadence",
            reference=star, computed=float(ctx["x"]), tolerance=1e-9,
            absolute=True,
            note=r"$T = 1.0\,$s on a $\Delta t = 0.1\,$s step: the slow "
                 r"leg fires a tenth as often as the fast one, at fixed "
                 r"inputs throughout, so nothing distinguishes the two "
                 r"loops' steady states -- only how they got there.",
        ))

    def test_the_slow_leg_fires_on_the_exact_cadence(self, verify) -> None:
        """The lower leg runs only on steps ``k_n = 1 + ceil(nT/dt)``."""
        interval, dt, steps = 1.0, 0.1, 30
        twin, _upper, lower = multirate_two_leg_twin(
            interval, atol=1e-14, rtol=1e-13, max_iterations=200,
        )
        twin.set_initial_data({"y": 37.0})
        fired = []
        for step in range(1, steps + 1):
            before = lower.calls
            twin.step({"dt": dt})
            if lower.calls > before:
                fired.append(step)

        expected = (
            test_verification.TestRateDeadlinesAreExactArithmetic.run_steps(
                interval, dt, steps
            )
        )
        verify(Check.holds(
            key="system/multirate/firing_steps",
            quantity=r"lower leg's firing steps \(= 1 + \lceil nT/\Delta "
                     r"t\rceil\)",
            condition=fired == expected,
            note=f"Steps {expected}, out of {steps} taken at "
                 f"$T={interval}$, $\\Delta t={dt}$.",
        ))


class TestThermalFeedbackLoopSteadyState:
    """Kinetics closed through an actual fuel pin, not a linear stand-in.

    ``TestClosedLoopSteadyStateIsAnalytic`` closes the loop directly on
    power, so the feedback is exactly linear by construction.  Here the
    feedback acts on ``fuel_temp``, which is the fuel pin's own nonlinear
    steady conduction solve (temperature-dependent conductivity and a
    power-dependent film coefficient) -- so the steady power is the root of

        alpha * (T_fuel(P) - T_ref) = -rho_ext

    which has no closed form in ``P`` and is instead found by bisection on
    the pin's own ``solve`` (:func:`tests.reference.system.thermal_steady_power`),
    independent of the twin entirely.
    """

    @pytest.mark.parametrize("dollars", [0.05, -0.03])
    def test_settles_on_the_pins_own_steady_solve(self, dollars, verify) -> None:
        """The twin's settled power matches the bisected root."""
        rho_ext = dollars * BETA
        expected = thermal_steady_power(rho_ext)
        # Reachable: a root was actually found in the search bracket, and
        # it is a physically sensible power (Rule 6 -- a benchmark that
        # predicts a state the model cannot reach is not a benchmark).
        assert expected > 0.0

        twin = thermal_loop_twin()
        twin.set_initial_data(
            {"rho_fb": 0.0, "fuel_temp": THERMAL_REFERENCE_TEMP}
        )
        ctx, previous, settled = None, None, False
        for _ in range(2000):
            ctx = twin.step({"rho_ext": rho_ext, "dt": 10.0})
            power = ctx["power"]
            if previous is not None and abs(power - previous) < 1e-9 * power:
                settled = True
                break
            previous = power
        assert settled, "the thermal loop never stopped moving"

        verify(Check(
            key=f"system/thermal_loop/steady/power/rho={dollars}$",
            quantity=rf"\(P_\infty\) (W) via the pin's own solve, "
                     rf"\(\rho_{{\mathrm{{ext}}}} = {dollars}\,\$\)",
            reference=expected, computed=float(ctx["power"]), tolerance=1e-6,
            note=r"Found independently by bisection on \texttt{pin.solve}, "
                 r"never running the twin -- the kinetics parameters do "
                 r"not appear in the root at all."
                 if dollars == 0.05 else "",
        ))
        verify(Check(
            key=f"system/thermal_loop/steady/critical/rho={dollars}$",
            quantity=rf"\(\rho_{{\mathrm{{total}}}}\) (\$) at the fixed "
                     rf"point, \({dollars}\,\$\)",
            reference=0.0, computed=float(ctx["rho_total"] / BETA),
            tolerance=1e-6, absolute=True,
        ))


class TestThermalFeedbackLoopSmallSignal:
    """A small reactivity step, and what linearity requires of the response.

    Full linearisation of the coupled kinetics/thermal generator is not
    attempted here; instead the minimum the task calls for when it is not:
    the response to a small +delta and a small -delta external reactivity,
    from the same steady state, must be antisymmetric to second order, and
    the two must settle at the same rate.  Both follow from expanding the
    coupled steady-state map to first order in delta and are false for a
    generic nonlinear one, so this is a genuine check of linear behaviour
    at small signal, not an identity.
    """

    @staticmethod
    def _trace(rho_ext: float, dt: float = 5.0, steps: int = 300):
        """March the thermal loop at constant *rho_ext*, from P_ref/T_ref."""
        twin = thermal_loop_twin()
        twin.set_initial_data(
            {"rho_fb": 0.0, "fuel_temp": THERMAL_REFERENCE_TEMP}
        )
        times = np.empty(steps)
        powers = np.empty(steps)
        clock = 0.0
        for index in range(steps):
            ctx = twin.step({"rho_ext": rho_ext, "dt": dt})
            clock += dt
            times[index] = clock
            powers[index] = ctx["power"]
        return times, powers

    def test_the_response_is_antisymmetric_to_second_order(
        self, verify
    ) -> None:
        """``(P+(t) - P_ref) + (P-(t) - P_ref)`` is a small fraction of either."""
        delta = 0.005 * BETA
        _, plus = self._trace(delta)
        _, minus = self._trace(-delta)

        deviation_plus = plus[-1] - THERMAL_POWER_REF
        deviation_minus = minus[-1] - THERMAL_POWER_REF
        asymmetry = (deviation_plus + deviation_minus) / deviation_plus

        verify(Check(
            key="system/thermal_loop/linear/antisymmetry",
            quantity=r"\((P_+ + P_- - 2P_{\mathrm{ref}})/(P_+ - "
                     r"P_{\mathrm{ref}})\) at settling",
            reference=0.0, computed=float(asymmetry), tolerance=0.02,
            absolute=True,
            note=r"Zero for an exactly linear loop; the residual is the "
                 r"second-order term in $\delta = 0.005\,\$$.",
        ))

    def test_the_settling_rate_matches_for_plus_and_minus(
        self, verify
    ) -> None:
        """The fitted decay rate of ``P(t)`` is the same for +delta and -delta."""
        delta = 0.005 * BETA
        times_plus, plus = self._trace(delta)
        times_minus, minus = self._trace(-delta)

        target_plus = thermal_steady_power(delta)
        target_minus = thermal_steady_power(-delta)
        rate_plus = decay_rate(times_plus, plus, target_plus,
                               band=(1.0, 1e-6))
        rate_minus = decay_rate(times_minus, minus, target_minus,
                                band=(1.0, 1e-6))

        verify(Check(
            key="system/thermal_loop/linear/rate_match",
            quantity=r"settling rate, \(+\delta\) vs. \(-\delta\)",
            reference=rate_minus, computed=rate_plus, tolerance=0.02,
            note=rf"$\delta = 0.005\,\$$: rate {rate_plus:.4g}/s for "
                 rf"$+\delta$ against {rate_minus:.4g}/s for $-\delta$.",
        ))
