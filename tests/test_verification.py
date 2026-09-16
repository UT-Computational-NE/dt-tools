"""Verification against closed forms, one benchmark per component.

Separate from the unit tests, which check behaviour.  Every test here states
an exact solution and measures the distance to it, and where a
discretisation stands between the two it measures the *order* of
convergence rather than a single tolerance -- a scheme can pass a loose
tolerance while being wrong, but it cannot fake its convergence rate.

The closed forms are written out in each docstring so the benchmark can be
checked by reading rather than by trusting the code.  Every comparison is
recorded through the ``verify`` fixture, which asserts the tolerance and
keeps the record the verification report is built from.
"""

import numpy as np
import pytest

from dt_tools import Component, Twin
from dt_tools.components import (
    KineticsParameters,
    PointKinetics,
    ReactivityFeedback,
    ReactivitySum,
    U235_THERMAL_6GROUP,
)
from dt_tools.core.accelerate import Anderson
from dt_tools.core.converge import Progress
from dt_tools.io import MemoryReporter
from tests.reference import (
    BETA,
    Check,
    DECAY,
    GAIN_A,
    GAIN_B,
    GENERATION,
    PAIR_START,
    PIN_COOLANT,
    PIN_POWER,
    PIN_RADIUS,
    SHIFT_C,
    SHIFT_D,
    X_DECAY,
    apply,
    bateman_daughter,
    cell_centres,
    critical_state,
    error_ratios,
    exact_solid,
    fixed_point,
    inhour,
    kinetics_exact,
    log_slope,
    march_chain,
    march_kinetics,
    observed_order,
    pair_component,
    picard_errors,
    point_kinetics,
    pure_decay,
    saturating_component,
    saturation,
    solid_pin,
    spectral_radius,
    surface_rise,
    sweep_errors,
)


def run_kinetics(reactivity: float, power: float, dt: float, steps: int,
                 source: float = 0.0) -> float:
    """Integrate the component at a fixed step and return the final power."""
    component = point_kinetics(source).initialise(power=power)
    return float(march_kinetics(component, reactivity, dt, steps)[-1])


def scientific(value: float, digits: int = 0) -> str:
    """A number as LaTeX scientific notation, for a table label."""
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def worst_ratio(errors) -> float:
    """The error ratio furthest from two, over one refinement study."""
    ratios = error_ratios(errors)
    return max(ratios, key=lambda ratio: abs(ratio - 2.0))


class TestPointKineticsAgainstTheExactTransient:
    """The whole transient, not just its asymptotic period.

    The inhour equation only pins the eventual exponential.  A matrix
    exponential pins every instant, including the prompt jump and the
    approach to the asymptote, which is where an integrator goes wrong.
    """

    def test_initial_state_is_the_analytic_equilibrium(self, verify) -> None:
        """``initialise`` must place the precursors where dC/dt = 0."""
        component = PointKinetics(
            KineticsParameters(U235_THERMAL_6GROUP, beta_eff=BETA,
                               generation_time=GENERATION),
        ).initialise(power=100.0)
        expected = critical_state(100.0)
        verify(Check(
            key="pke/exact/initialise",
            quantity=r"\(\max_j |x_j/\hat{x}_j - 1|\) at \texttt{initialise}",
            reference=0.0,
            computed=float(np.abs(component.state / expected - 1.0).max()),
            tolerance=1e-12, absolute=True,
            note=r"$\hat{x}$ is $(n, \beta_i n/(\lambda_i \Lambda))$, the "
                 r"critical state.",
        ))

    def test_zero_reactivity_holds_the_exact_solution(self, verify) -> None:
        """At rho = 0 the equilibrium is a fixed point of the exact flow."""
        start = critical_state(100.0)
        moved = kinetics_exact(0.0, start, 100.0)
        verify(Check(
            key="pke/exact/reference-fixed-point",
            quantity=r"\(\max_j |e^{At}x_j / x_j - 1|\), \(t = 100\,\)s",
            reference=0.0, computed=float(np.abs(moved / start - 1.0).max()),
            tolerance=1e-12, absolute=True,
            note="The closed form itself, checked before it is used as a "
                 "reference: at $\\rho = 0$ the critical state must be a "
                 "fixed point of $e^{At}$.",
        ))

    @pytest.mark.parametrize("dollars", [-0.5, -0.1, 0.1, 0.5])
    def test_converges_at_first_order_in_the_step(self, dollars,
                                                  verify) -> None:
        """Halving dt must halve the error: implicit Euler is first order.

        Both forms of the statement are asserted: the pairwise error ratio,
        which is what a single refinement gives, and the least-squares slope
        over the whole study, which is the order itself and cannot be
        satisfied by two points that happen to line up.
        """
        reactivity = dollars * BETA
        exact = kinetics_exact(reactivity, critical_state(100.0), 10.0)[0]

        dts = [0.05, 0.025, 0.0125, 0.00625]
        errors = []
        for dt in dts:
            got = run_kinetics(reactivity, 100.0, dt, int(round(10.0 / dt)))
            errors.append(abs(got - exact) / exact)

        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine == pytest.approx(2.0, rel=0.1)

        if dollars == 0.1:
            for dt, error in zip(dts, errors):
                verify(Check.reported(
                    key=f"pke/order/error/dt={dt:g}",
                    quantity=rf"error at \(\Delta t = {dt:g}\,\)s, "
                             rf"\(0.1\,\$\)",
                    computed=error,
                ))
        verify(Check(
            key=f"pke/order/ratio/rho={dollars}$",
            quantity=rf"worst error ratio per halving, \({dollars}\,\$\)",
            reference=2.0, computed=worst_ratio(errors), tolerance=0.1,
        ))
        verify(Check(
            key=f"pke/order/slope/rho={dollars}$",
            quantity=rf"observed order, \({dollars}\,\$\)",
            reference=1.0, computed=observed_order(dts, errors),
            tolerance=0.1,
            note="Design order one, from the least-squares slope over four "
                 "step sizes." if dollars == 0.5 else "",
        ))

    @pytest.mark.parametrize("seconds", [0.1, 1.0, 10.0, 100.0])
    def test_a_fine_step_reproduces_the_transient_throughout(
        self, seconds, verify
    ) -> None:
        """Not just at the end: every decade of the transient."""
        reactivity = 0.25 * BETA
        exact = kinetics_exact(reactivity, critical_state(100.0), seconds)[0]
        got = run_kinetics(reactivity, 100.0, 1e-3,
                           int(round(seconds / 1e-3)))
        verify(Check(
            key=f"pke/exact/n/t={seconds:g}",
            quantity=rf"\(n({seconds:g}\,\mathrm{{s}})\), \(0.25\,\$\)",
            reference=exact, computed=got, tolerance=2e-3,
            note="Four decades of elapsed time at one step size, so the "
                 "prompt jump, the precursor turnover and the asymptotic "
                 "growth are each covered." if seconds == 100.0 else "",
        ))

    def test_source_driven_subcritical_matches_the_exact_flow(
        self, verify
    ) -> None:
        """A source makes it inhomogeneous; the closed form still holds."""
        reactivity = -5.0 * BETA
        exact = kinetics_exact(reactivity, critical_state(1.0), 50.0,
                               source=0.15)[0]
        got = run_kinetics(reactivity, 1.0, 1e-3, 50_000, source=0.15)
        verify(Check(
            key="pke/exact/source-driven/t=50",
            quantity=r"\(n(50\,\mathrm{s})\), \(-5\,\$\) with a source",
            reference=exact, computed=got, tolerance=2e-3,
            note=r"The inhomogeneous case: $x(t) = e^{At}(x_0 + A^{-1}s) "
                 r"- A^{-1}s$, started from a critical state that is not an "
                 r"equilibrium of this generator at all.",
        ))


class TestPointKineticsAsymptoticRate:
    """The inhour equation, which fixes the eventual exponential.

    At constant reactivity the power eventually grows or decays as a single
    exponential ``exp(omega t)``, where omega is the dominant root of

        rho = omega Lambda + sum_i beta_i omega / (omega + lambda_i)

    equivalently the largest real eigenvalue of ``A(rho)``.  The measured
    rate is a regression on ``log n`` over the last quarter of the march,
    once the short-lived groups have turned over.
    """

    #: Reactivity, window and step.  The window is set by how long the
    #: asymptote takes to establish, which is several precursor lifetimes
    #: for a negative insertion and a few seconds for a large positive one;
    #: the step is then chosen so that implicit Euler's own bias on the
    #: rate, omega dt / 2, stays under the tolerance.
    CASES = ((-0.5, 10.0 / DECAY[0], 0.05), (0.1, 400.0, 0.05),
             (0.5, 100.0, 0.01))

    @pytest.mark.parametrize("dollars,total,dt", CASES)
    def test_the_power_grows_at_the_inhour_rate(self, dollars, total, dt,
                                                verify) -> None:
        """omega from the trace against the dominant eigenvalue of A."""
        reactivity = dollars * BETA
        omega = inhour(reactivity)
        steps = int(round(total / dt))
        trace = march_kinetics(point_kinetics().initialise(power=100.0),
                               reactivity, dt, steps)
        times = np.arange(1, steps + 1) * dt
        window = times > 0.75 * total
        measured = log_slope(times[window], trace[window])

        verify(Check(
            key=f"pke/inhour/omega/rho={dollars}$",
            quantity=rf"\(\omega\) (1/s), \({dollars}\,\$\)",
            reference=omega, computed=measured, tolerance=3e-3,
            note=rf"Fitted over the last quarter of a "
                 rf"{total:.0f}\,s march at "
                 rf"$\Delta t = {dt}\,$s. What is left of the gap is the "
                 rf"scheme's first-order bias on the rate, "
                 rf"$\omega\Delta t/2$." if dollars == 0.5 else "",
        ))

        rate = np.gradient(np.log(trace), times)
        close = np.flatnonzero(np.abs(rate / omega - 1.0) < 0.01)
        verify(Check.reported(
            key=f"pke/inhour/settle/rho={dollars}$",
            quantity=rf"time to \(\omega\) within 1\% (s), "
                     rf"\({dollars}\,\$\)",
            computed=float(times[close[0]]) if close.size else float("nan"),
            note=rf"Asymptotic period $1/|\omega| = "
                 rf"{1.0 / abs(omega):.1f}\,$s. A negative insertion cannot "
                 rf"decay faster than $\lambda_1 = {DECAY[0]:.4f}\,$"
                 rf"s$^{{-1}}$, so its asymptote takes several precursor "
                 rf"lifetimes to establish -- far longer than the "
                 rf"prompt-dominated positive cases."
                 if dollars < 0 else "",
        ))


class TestFuelPinAgainstTheAnalyticCylinder:
    """The uniformly heated solid cylinder, which is closed-form.

    For constant ``k``, uniform ``q'''`` and a convective surface,

        T(r) = T_inf + q''' R / 2h + q''' (R^2 - r^2) / 4k

    and the finite-volume scheme is second order in the cell width, so
    doubling the mesh must quarter the error.  The surface drop
    ``q''' R / 2h`` is compared at the wall itself, which ``wall_temperature``
    recovers from the heat flow -- so the comparison carries no half-cell
    offset and holds at any mesh.
    """

    COUNTS = (10, 20, 40, 80, 160)

    def test_converges_at_second_order_in_the_cell_width(self,
                                                         verify) -> None:
        """Doubling the mesh must quarter the error, and the slope must be two."""
        widths, errors = [], []
        for cells in self.COUNTS:
            pin = solid_pin(cells)
            profile = pin.solve(PIN_POWER)
            widths.append(PIN_RADIUS / cells)
            errors.append(
                float(np.abs(profile - exact_solid(cell_centres(pin))).max())
            )

        for cells, error in zip(self.COUNTS, errors):
            verify(Check.reported(
                key=f"pin/steady/error/cells={cells}",
                quantity=rf"max error, {cells} cells (K)",
                computed=error,
            ))
        verify(Check(
            key="pin/steady/ratio",
            quantity=r"worst error ratio per doubling",
            reference=4.0,
            computed=max(error_ratios(errors),
                         key=lambda ratio: abs(ratio - 4.0)),
            tolerance=0.05,
            note="Second order in the cell width, so a doubled mesh must "
                 "quarter the error.",
        ))
        verify(Check(
            key="pin/steady/slope",
            quantity=r"observed spatial order",
            reference=2.0, computed=observed_order(widths, errors),
            tolerance=0.1,
            note="Least-squares slope in the cell width over five meshes, "
                 "against a design order of two.",
        ))

    def test_the_surface_drop_is_exact_at_any_mesh(self, verify) -> None:
        """``T_wall - T_inf = q''' R / 2h``, recovered from the heat flow."""
        for cells in (10, 160):
            pin = solid_pin(cells)
            wall = pin.wall_temperature(pin.solve(PIN_POWER), PIN_POWER)
            verify(Check(
                key=f"pin/steady/surface-drop/cells={cells}",
                quantity=rf"\(T_w - T_\infty = q'''R/2h\) (K), {cells} cells",
                reference=surface_rise(),
                computed=float(wall - PIN_COOLANT),
                tolerance=1e-9,
                note="Taken at the wall rather than at the outermost cell "
                     "centre, so no half-cell offset enters, and the "
                     "comparison holds on a ten-cell mesh as well as on a "
                     "fine one." if cells == 160 else "",
            ))

    def test_the_centreline_matches_the_closed_form(self, verify) -> None:
        """The other end of the profile, on a fine mesh."""
        pin = solid_pin(400)
        profile = pin.solve(PIN_POWER)
        centre = cell_centres(pin)[0]
        verify(Check(
            key="pin/steady/centreline",
            quantity=r"\(T(r_0)\) on a 400-cell mesh (K)",
            reference=float(exact_solid(centre)), computed=float(profile[0]),
            tolerance=1e-6,
            note="At the first cell centre, where the closed form is "
                 "evaluated too.",
        ))


class TestDecayChainsAgainstBateman:
    """Three closed forms for an inventory under ``dN/dt = A N + F phi``.

    A single nuclide with no flux decays as ``N = N_0 exp(-lambda t)``.  A
    two-nuclide chain has the classical Bateman solution

        N_b(t) = N_a(0) la/(lb - la) (exp(-la t) - exp(-lb t))

    And a nuclide fed by fission and removed by decay and capture saturates
    at ``N_inf = gamma Sigma_f phi / (lambda + sigma phi)``.

    The order in time is measured on the Bateman daughter, which is the most
    demanding of the three because its inventory is a difference of two
    exponentials.
    """

    SPAN = 300.0
    DTS = (0.25, 0.125, 0.0625, 0.03125)

    def test_the_pair_matches_the_bateman_solution(self, verify) -> None:
        """Parent and daughter at 300 s, against the closed forms."""
        dt = 0.01
        component = pair_component()
        march_chain(component, 0.0, dt, int(round(self.SPAN / dt)))

        verify(Check(
            key="chain/bateman/daughter",
            quantity=r"\(N_b(300\,\mathrm{s})\), Bateman",
            reference=bateman_daughter(self.SPAN),
            computed=float(component.inventory_of("b")), tolerance=1e-5,
        ))
        verify(Check(
            key="chain/bateman/parent",
            quantity=r"\(N_a(300\,\mathrm{s})\), pure decay",
            reference=pure_decay(self.SPAN),
            computed=float(component.inventory_of("a")), tolerance=5e-4,
            note=r"Half-lives of 60 and 200 seconds, from "
                 rf"$N_a(0) = 10^{{{int(np.log10(PAIR_START))}}}$ with the "
                 r"daughter empty. The parent is the looser of the two "
                 r"because a pure exponential accumulates the scheme's "
                 r"first-order bias over the whole span, "
                 r"$\lambda^2 t \Delta t / 2 \approx 2\times10^{-4}$ here.",
        ))

    def test_the_daughter_converges_at_first_order(self, verify) -> None:
        """Halving the step must halve the error, and the slope must be one."""
        exact = bateman_daughter(self.SPAN)
        errors = []
        for dt in self.DTS:
            component = pair_component()
            march_chain(component, 0.0, dt, int(round(self.SPAN / dt)))
            errors.append(abs(component.inventory_of("b") / exact - 1.0))

        for dt, error in zip(self.DTS, errors):
            verify(Check.reported(
                key=f"chain/order/error/dt={dt:g}",
                quantity=rf"error in \(N_b\) at \(\Delta t = {dt:g}\,\)s",
                computed=error,
            ))
        verify(Check(
            key="chain/order/ratio",
            quantity=r"worst error ratio per halving",
            reference=2.0, computed=worst_ratio(errors), tolerance=0.1,
        ))
        verify(Check(
            key="chain/order/slope",
            quantity=r"observed temporal order",
            reference=1.0, computed=observed_order(self.DTS, errors),
            tolerance=0.1,
        ))

    def test_saturation_under_constant_flux(self, verify) -> None:
        """``N = N_inf (1 - exp(-(lambda + sigma phi) t))`` over an hour."""
        flux, span, dt = 2.0e13, 3600.0, 1.0
        component = saturating_component()
        march_chain(component, flux, dt, int(span / dt))
        verify(Check(
            key="chain/saturation/inventory",
            quantity=r"\(N_x(3600\,\mathrm{s})\), saturation",
            reference=saturation(flux, span),
            computed=float(component.inventory_of("x")), tolerance=1e-3,
            note=r"At $\phi = 2\times10^{13}$ the capture removal "
                 r"$\sigma\phi$ is two and a half times the decay constant "
                 rf"$\lambda = {scientific(X_DECAY, 1)}\,$s$^{{-1}}$, so the "
                 r"equilibrium is set by the flux rather than by the "
                 r"half-life.",
        ))


class TestClosedLoopSteadyStateIsAnalytic:
    """Kinetics closed by a linear feedback has an exact fixed point.

    With ``rho_total = rho_ext + alpha (P - P_ref)`` the reactor is steady
    only where ``rho_total = 0``, so

        P = P_ref - rho_ext / alpha

    independent of the kinetics parameters entirely -- the feedback picks
    the power, and the kinetics only decides how long it takes to get
    there.  That independence is what makes it a verification rather than a
    regression: the answer is known before the model is run.
    """

    @staticmethod
    def build(alpha: float, reference: float) -> Twin:
        """A twin whose only loop is power against its own feedback."""
        twin = Twin()
        twin.add(PointKinetics(
            KineticsParameters(U235_THERMAL_6GROUP, beta_eff=BETA,
                               generation_time=GENERATION),
            guard_prompt_critical=False,
        ).initialise(power=reference))
        twin.add(ReactivityFeedback(
            value_key="power", coefficient=alpha, reference=reference,
            reactivity_key="rho_fb", name="feedback",
        ))
        twin.add(ReactivitySum(["rho_ext", "rho_fb"]))
        return twin

    @pytest.mark.parametrize("dollars", [0.1, 0.25, -0.01])
    def test_settles_where_the_feedback_cancels_the_insertion(
        self, dollars, verify
    ) -> None:
        """P = P_ref - rho_ext / alpha, to one part in a million.

        Taken at dt = 5 s, which is far too coarse to resolve the approach
        and costs nothing at all here: the fixed point of implicit Euler is
        the fixed point of the equations it discretises, exactly.  A step
        that resolved the transient would only take longer to arrive at the
        same place -- 1000 s at dt = 0.05 is still 0.3% out.

        Run to a settled power rather than a fixed number of steps: the
        restoring force near the fixed point is ``alpha * P``, so a case
        that lands at a lower power takes proportionally longer, and a
        step count that suits one insertion does not suit another.
        """
        alpha, reference, external = -1e-9, 1.0e5, dollars * BETA
        expected = reference - external / alpha
        # The closed form only describes a reactor that can get there: a
        # negative insertion large enough to drive the predicted power
        # below zero has no steady state at all, and the reactor shuts
        # down instead of settling.
        assert expected > 0.0

        twin = self.build(alpha, reference)
        twin.set_initial_data({"rho_fb": 0.0})
        ctx, previous, settled = None, None, False
        for _ in range(50_000):
            ctx = twin.step({"rho_ext": external, "dt": 5.0})
            power = ctx["power"]
            if previous is not None and abs(power - previous) < 1e-9 * power:
                settled = True
                break
            previous = power

        assert settled, "the loop never stopped moving"
        verify(Check(
            key=f"system/feedback/power/rho={dollars}$",
            quantity=rf"\(P_\infty\) (W), \(\rho_{{\mathrm{{ext}}}} = "
                     rf"{dollars}\,\$\)",
            reference=expected, computed=float(ctx["power"]),
            tolerance=1e-6,
            note=r"$P_{\mathrm{ref}} - \rho_{\mathrm{ext}}/\alpha$ at "
                 r"$\alpha = -10^{-9}\,$/W, which involves neither "
                 r"$\Lambda$ nor $\beta_i$: the feedback picks the power "
                 r"and the kinetics only decide how long it takes."
                 if dollars == 0.1 else "",
        ))
        # Steady means critical: a micro-dollar is well inside the
        # tolerance the power was declared settled at.
        verify(Check(
            key=f"system/feedback/critical/rho={dollars}$",
            quantity=rf"\(\rho_{{\mathrm{{total}}}}\) (\$) at the fixed "
                     rf"point, \({dollars}\,\$\)",
            reference=0.0, computed=float(ctx["rho_total"] / BETA),
            tolerance=1e-6, absolute=True,
        ))


class TestAndersonOnALinearFixedPoint:
    """A linear fixed point is where acceleration can be checked exactly.

    For ``g(x) = M x + b`` the fixed point is ``x* = (I - M)^-1 b``, plain
    iteration contracts by the spectral radius of *M*, and Anderson with
    depth at least the dimension is a secant method on an affine residual
    -- so it must land on ``x*`` to machine precision in at most
    ``n + 1`` iterations, however slowly Picard would have crawled.
    """

    def test_the_iteration_is_a_contraction(self, verify) -> None:
        """The premise of the rest: rho(M) < 1, so x* is attracting."""
        verify(Check.holds(
            key="numerics/contraction",
            quantity=r"\(\rho(M) < 1\)",
            condition=spectral_radius() < 1.0,
            note="The premise of everything below. A matrix of small "
                 "entries need not be a contraction: the one with rows "
                 "$(0.9, 0.2)$ and $(0.1, 0.85)$ has $\\rho = 1.0186$, and "
                 "plain iteration on it diverges while a comparison of the "
                 "observed rate against $\\rho(M)$ still agrees, because "
                 "that identity holds for divergence too.",
        ))
        verify(Check.reported(
            key="numerics/spectral-radius",
            quantity=r"\(\rho(M)\)",
            computed=spectral_radius(),
        ))

    def test_picard_contracts_at_the_spectral_radius(self, verify) -> None:
        """The baseline the acceleration has to beat, and its exact rate."""
        errors = picard_errors(60)
        observed = (errors[-1] / errors[-11]) ** 0.1
        verify(Check(
            key="numerics/picard/rate",
            quantity=r"Picard rate against \(\rho(M)\)",
            reference=spectral_radius(), computed=observed, tolerance=1e-3,
            note="Measured over the last ten of sixty iterations, where the "
                 "subdominant mode has gone.",
        ))

    def test_anderson_terminates_finitely_on_an_affine_problem(
        self, verify
    ) -> None:
        """Machine precision within depth + 2 steps, where Picard is at O(10).

        Finite termination is the property being verified: on an affine
        residual the extrapolation is exact once the history spans the
        space, so this cannot be passed by merely converging fast.
        """
        anderson = Anderson(depth=2)
        point = [0.0, 0.0]
        for _ in range(4):
            point = anderson.next(point, list(apply(point)))
        accelerated = float(np.linalg.norm(np.asarray(point) - fixed_point()))

        picard = np.zeros(2)
        for _ in range(4):
            picard = apply(picard)
        plain = float(np.linalg.norm(picard - fixed_point()))

        verify(Check(
            key="numerics/anderson/iterate-4",
            quantity=r"Anderson error at iterate 4",
            reference=0.0, computed=accelerated, tolerance=1e-9,
            absolute=True,
            note=f"Finite termination: at the same iterate plain iteration "
                 f"is still at {plain:.2f}.",
        ))
        # Not "Picard is bad" but "Anderson is exact": at the same iterate
        # plain iteration is still six orders of magnitude away.
        verify(Check.holds(
            key="numerics/anderson/gap",
            quantity=r"Anderson ahead of Picard by \(>10^{6}\)",
            condition=plain > 1e6 * accelerated,
        ))

    @pytest.mark.parametrize("ridge", [1e-8, 1e-10, 1e-12])
    def test_the_ridge_biases_the_extrapolation_in_proportion(
        self, ridge, verify
    ) -> None:
        """The regularisation is what stops termination being exact.

        At the step where the history first spans the space the error is
        proportional to *ridge* -- a decade of regularisation buys a decade
        of bias -- with a constant of about 82 for this problem, holding
        over four decades until roundoff floors it near 1e-14.  Worth
        pinning: it is the one place the default trades accuracy for
        conditioning.
        """
        anderson = Anderson(depth=2, ridge=ridge)
        point = [0.0, 0.0]
        for _ in range(3):
            point = anderson.next(point, list(apply(point)))
        error = float(np.linalg.norm(np.asarray(point) - fixed_point()))
        verify(Check(
            key=f"numerics/anderson/ridge={ridge:g}",
            quantity=rf"error at termination, ridge \({scientific(ridge)}\)",
            reference=82.5 * ridge, computed=error, tolerance=0.05,
            note="A decade of regularisation buys a decade of bias, with a "
                 "constant of about 82 for this problem."
                 if ridge == 1e-12 else "",
        ))

    def test_without_the_ridge_termination_is_exact(self, verify) -> None:
        """Set it to zero and the third iterate is at machine precision."""
        anderson = Anderson(depth=2, ridge=0.0)
        point = [0.0, 0.0]
        for _ in range(3):
            point = anderson.next(point, list(apply(point)))
        verify(Check(
            key="numerics/anderson/no-ridge",
            quantity=r"error at termination, ridge \(0\)",
            reference=0.0,
            computed=float(np.linalg.norm(np.asarray(point)
                                          - fixed_point())),
            tolerance=1e-13, absolute=True,
        ))

    def test_depth_zero_is_plain_iteration(self) -> None:
        """With no history to extrapolate from it must return g(x) itself."""
        anderson = Anderson(depth=0)
        assert anderson.next([1.0, 2.0], [3.0, 4.0]) == [3.0, 4.0]


class TestProgressOnAGeometricResidual:
    """A geometric sequence is the case the estimator is derived for.

    Feeding ``e_k = e_0 r^k`` must recover the rate exactly, and the
    remaining distance is then the sum of the tail,

        e_k r + e_k r^2 + ... = e_k r / (1 - r)

    which is what :attr:`Progress.estimate` reports.
    """

    @pytest.mark.parametrize("ratio", [0.1, 0.5, 0.9])
    def test_rate_and_estimate_match_the_series(self, ratio, verify) -> None:
        """Both, to machine precision, on an exactly geometric residual."""
        progress = Progress()
        error = 1.0
        for _ in range(8):
            progress.observe(error)
            error *= ratio

        verify(Check(
            key=f"numerics/progress/rate/r={ratio}",
            quantity=rf"\texttt{{Progress.rate}} at \(r = {ratio}\)",
            reference=ratio, computed=float(progress.rate), tolerance=1e-12,
        ))
        verify(Check(
            key=f"numerics/progress/estimate/r={ratio}",
            quantity=rf"\texttt{{estimate}} vs \(e_k r/(1-r)\), "
                     rf"\(r = {ratio}\)",
            reference=progress.error * ratio / (1.0 - ratio),
            computed=float(progress.estimate), tolerance=1e-12,
        ))
        assert progress.error == pytest.approx(error / ratio)

    def test_a_non_contracting_series_has_no_finite_estimate(
        self, verify
    ) -> None:
        """At r >= 1 the tail diverges and there is nothing to estimate."""
        progress = Progress()
        for error in (1.0, 1.1, 1.21, 1.331):
            progress.observe(error)
        verify(Check.holds(
            key="numerics/progress/divergent",
            quantity=r"\texttt{estimate} is \(\infty\) at \(r \ge 1\)",
            condition=progress.estimate == np.inf,
            note=r"The geometric tail only sums for $r < 1$, and the "
                 r"estimator says so rather than returning a number.",
        ))


class Leg(Component):
    """``out = gain * inp + shift``, one side of a two-component loop."""

    def __init__(self, name, inp, out, gain, shift) -> None:
        self._name, self.inp, self.out = name, inp, out
        self.gain, self.shift = float(gain), float(shift)

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set:
        """The key it reads."""
        return {self.inp}

    @property
    def provides(self) -> set:
        """The key it writes."""
        return {self.out}

    def execute(self, ctx) -> None:
        """Apply the affine map."""
        ctx[self.out] = self.gain * ctx[self.inp] + self.shift


class TestCoupledGroupFindsTheExactFixedPoint:
    """Two affine legs make a loop whose solution can be written down.

    With ``x = a y + c`` and ``y = b x + d`` the only consistent pair is

        x* = (c + a d) / (1 - a b),      y* = b x* + d

    and Gauss-Seidel contracts towards it by exactly ``a b`` per sweep.
    Both the answer and the rate are checkable, which separates "converged"
    from "converged to the right place".
    """

    @staticmethod
    def build(gain_a: float, gain_b: float, shift_c: float,
              shift_d: float) -> Twin:
        """The loop, as a twin."""
        # Tightened from the defaults (1e-9 / 1e-8): the benchmark is the
        # closed form, so the solver's own stopping tolerance should not be
        # what the comparison measures.
        twin = Twin(atol=1e-14, rtol=1e-13)
        twin.add(Leg("upper", "y", "x", gain_a, shift_c))
        twin.add(Leg("lower", "x", "y", gain_b, shift_d))
        return twin

    @pytest.mark.parametrize(
        "gain_a,gain_b", [(0.5, 0.5), (0.9, -0.4), (-0.7, 0.3)]
    )
    def test_converges_to_the_written_down_solution(
        self, gain_a, gain_b, verify
    ) -> None:
        """x* = (c + a d) / (1 - a b), to the solver's own tolerance."""
        expected = (SHIFT_C + gain_a * SHIFT_D) / (1.0 - gain_a * gain_b)

        twin = self.build(gain_a, gain_b, SHIFT_C, SHIFT_D)
        twin.set_initial_data({"y": 0.0})
        ctx = twin.step({})

        verify(Check(
            key=f"numerics/loop/x/a={gain_a},b={gain_b}",
            quantity=rf"\(x^{{*}}\), \(a = {gain_a}\), \(b = {gain_b}\)",
            reference=expected, computed=float(ctx["x"]), tolerance=1e-12,
            note=r"Solved by the coupled group itself, to its own stopping "
                 r"tolerance of $10^{-13}$ relative -- tightened from the "
                 r"default so that what is measured is the answer and not "
                 r"the solver's patience." if gain_a == 0.5 else "",
        ))
        verify(Check(
            key=f"numerics/loop/y/a={gain_a},b={gain_b}",
            quantity=rf"\(y^{{*}}\), \(a = {gain_a}\), \(b = {gain_b}\)",
            reference=gain_b * expected + SHIFT_D,
            computed=float(ctx["y"]), tolerance=1e-12,
        ))

    def test_the_sweep_contracts_at_the_product_of_the_gains(
        self, verify
    ) -> None:
        """Each sweep multiplies the distance to x* by exactly ``a b``."""
        errors = sweep_errors(12)
        ratios = [fine / coarse for coarse, fine in zip(errors, errors[1:])]
        worst = max(ratios, key=lambda ratio: abs(ratio - GAIN_A * GAIN_B))
        verify(Check(
            key="numerics/gauss-seidel/contraction",
            quantity=r"contraction per sweep",
            reference=GAIN_A * GAIN_B, computed=worst, tolerance=1e-9,
            note=r"Exactly $ab$, over twelve sweeps of the loop at "
                 rf"$a = {GAIN_A}$, $b = {GAIN_B}$, which distinguishes "
                 r"converging to the right place from merely converging.",
        ))
        verify(Check.reported(
            key="numerics/gauss-seidel/residual",
            quantity=r"distance to \(x^{*}\) after twelve sweeps",
            computed=errors[-1],
            note=r"Reported, not asserted: twelve sweeps of a contraction "
                 r"of $ab = 0.3$ leave $10^{-7}$, which is a statement "
                 r"about the rate rather than about the answer. The "
                 r"answer is the row above, solved by the coupled group to "
                 r"its own tolerance.",
        ))


class TestControlSearchAgainstKnownRoots:
    """Solving backwards, on functions whose inverse is known.

    A search is only as good as the root it lands on, and a gauge with an
    analytic inverse gives the answer to compare against without trusting
    another solver.
    """

    @staticmethod
    def search(gauge, target, bounds=(0.0, 10.0)):
        """A model-free search over *gauge*."""
        from dt_tools.components import ControlSearch

        found = ControlSearch(
            "solve", knob_key="knob", target=target, bounds=bounds,
            evaluate=lambda knob, state: gauge(knob), depends_on=(),
            tolerance=1e-12,
        )
        found.solve_now({})
        return found.knob

    def test_square_root(self, verify) -> None:
        """knob**2 = 2 has the root sqrt(2)."""
        verify(Check(
            key="numerics/control/sqrt2",
            quantity=r"root of \(k^2 = 2\)",
            reference=float(np.sqrt(2.0)),
            computed=float(self.search(lambda k: k * k, 2.0)),
            tolerance=1e-9, absolute=True,
        ))

    def test_a_cubic_with_an_irrational_root(self, verify) -> None:
        """knob**3 - 2 knob = 5 has one real root, near 2.0946."""
        root = self.search(lambda k: k**3 - 2.0 * k, 5.0, bounds=(1.0, 5.0))
        verify(Check(
            key="numerics/control/cubic",
            quantity=r"\(k^3 - 2k\) at the root found",
            reference=5.0, computed=float(root**3 - 2.0 * root),
            tolerance=1e-9, absolute=True,
            note="The root itself is irrational, so the residual is what is "
                 "compared.",
        ))

    def test_a_monotone_decreasing_gauge(self, verify) -> None:
        """Direction must not matter: exp(-knob) = 0.5 gives ln 2."""
        verify(Check(
            key="numerics/control/ln2",
            quantity=r"root of \(e^{-k} = 1/2\)",
            reference=float(np.log(2.0)),
            computed=float(self.search(lambda k: np.exp(-k), 0.5)),
            tolerance=1e-9, absolute=True,
            note="A decreasing gauge, which the bracketing has to handle "
                 "without being told.",
        ))


class TestMappedEnsembleAgainstPerMemberSaturation:
    """A distribution of chains, each against its own closed form.

    One nuclide fed by fission and removed by decay and capture saturates:

        N(t) = N_eq (1 - exp(-(lambda + sigma phi) t)),
        N_eq = gamma Sigma_f phi / (lambda + sigma phi)

    which is nonlinear in the flux -- ``N_eq`` saturates while the source
    keeps rising -- so an ensemble driven by the mean flux gives a
    different answer from an ensemble driven member by member.  That is
    what makes it a scatter test rather than a chain test: getting the
    distribution wrong cannot be hidden by the total.
    """

    FLUXES = (1e11, 5e12, 2e13, 8e13)

    def build(self):
        """The ensemble, scattered on the flux."""
        from dt_tools.core.adapters import Mapped

        return Mapped(lambda index: saturating_component("a"),
                      len(self.FLUXES), scatter={"flux": "fluxes"},
                      prefix="cell_")

    def test_every_member_matches_its_own_closed_form(self, verify) -> None:
        """Member by member, not just in aggregate."""
        seconds, dt = 3600.0, 1.0
        twin = Twin().add(self.build())
        ctx = None
        for _ in range(int(seconds / dt)):
            ctx = twin.step({"fluxes": self.FLUXES, "dt": dt})

        got = np.asarray(ctx["cell_n_a"], dtype=float)
        for index, flux in enumerate(self.FLUXES):
            verify(Check(
                key=f"chain/ensemble/member={index}",
                quantity=rf"\(N_a(1\,\mathrm{{h}})\) at "
                         rf"\(\phi = {scientific(flux)}\)",
                reference=saturation(flux, seconds),
                computed=float(got[index]), tolerance=1e-3,
                note="Four members, each at its own flux, each against its "
                     "own closed form." if index == 0 else "",
            ))

    def test_the_mean_flux_would_give_a_different_answer(self,
                                                         verify) -> None:
        """The check has teeth: saturation makes the ensemble non-linear."""
        seconds = 3600.0
        per_member = sum(saturation(flux, seconds) for flux in self.FLUXES)
        at_the_mean = len(self.FLUXES) * saturation(
            float(np.mean(self.FLUXES)), seconds
        )
        verify(Check.holds(
            key="chain/ensemble/mean-differs",
            quantity=r"total differs from the mean-flux total",
            condition=abs(at_the_mean / per_member - 1.0) > 0.01,
            note=rf"By {100.0 * (at_the_mean / per_member - 1.0):+.0f}\%: "
                 rf"the "
                 rf"equilibrium saturates in the flux while the fission "
                 rf"source does not, so a member-by-member ensemble cannot "
                 rf"be replaced by its mean.",
        ))


class TestRateDeadlinesAreExactArithmetic:
    """A cadence is integer arithmetic, so it has no tolerance at all.

    Deadlines advance from the previous *deadline*, not from the step that
    happened to satisfy it, so with a first run at step 1 the n-th run is

        k_n = 1 + ceil(n T / dt)

    exactly.  Measuring from the run instead would round every period up to
    a whole step and the cadence would drift for good; measuring from the
    deadline means an interval that does not divide the step still keeps
    its average.
    """

    @staticmethod
    def run_steps(interval: float, dt: float, steps: int) -> list:
        """Which steps a rate fires on."""
        from dt_tools.core.rates import Rate

        rate = Rate(interval=interval)
        last, fired = None, []
        for step in range(1, steps + 1):
            clock = step * dt
            if rate.due(step, clock, last):
                fired.append(step)
                last = rate.ran(step, clock, last)
        return fired

    @pytest.mark.parametrize(
        "interval,dt", [(1.0, 0.05), (0.5, 0.1), (0.3, 0.2), (360.0, 0.05)]
    )
    def test_the_firing_steps_match_the_ceiling_formula(
        self, interval, dt, verify
    ) -> None:
        """k_n = 1 + ceil(n T / dt), for every n, exactly."""
        steps = int(round(20 * interval / dt)) + 1
        fired = self.run_steps(interval, dt, steps)
        expected = []
        index = 0
        while True:
            step = 1 + int(np.ceil(index * interval / dt - 1e-9))
            if step > steps:
                break
            expected.append(step)
            index += 1
        verify(Check.holds(
            key=f"numerics/cadence/steps/T={interval},dt={dt}",
            quantity=rf"firing steps \(= 1 + \lceil nT/\Delta t\rceil\), "
                     rf"\(T = {interval}\), \(\Delta t = {dt}\)",
            condition=fired == expected,
            note=f"All {len(expected)} of them, exactly: a cadence is "
                 f"integer arithmetic and has no tolerance."
                 if interval == 1.0 else "",
        ))

    def test_an_unaligned_interval_keeps_its_mean_exactly(self,
                                                          verify) -> None:
        """0.3 s on a 0.2 s step: no whole number of steps, no drift.

        Individual gaps alternate 1 and 2 steps; the mean must be the
        interval itself, not the 0.4 s a run-to-run measurement would give.
        """
        interval, dt = 0.3, 0.2
        fired = self.run_steps(interval, dt, 3001)
        span = (fired[-1] - fired[0]) * dt
        verify(Check(
            key="numerics/cadence/mean",
            quantity=r"mean interval over 3000 steps (s), \(T = 0.3\), "
                     r"\(\Delta t = 0.2\)",
            reference=interval, computed=span / (len(fired) - 1),
            tolerance=1e-12,
            note="Individual gaps alternate one and two steps; measuring "
                 "from the run rather than from the deadline would give "
                 "0.4 s and drift for good.",
        ))


class TestSampledReporterCount:
    """How many rows a sampled archive holds, in closed form.

    A reporter on an interval keeps one row per firing of the same rate, so
    over *N* steps the count is the length of that sequence -- plus the
    final row, which is kept because the last step of a run is the one a
    reader looks at first.
    """

    @pytest.mark.parametrize("interval,dt,steps", [(1.0, 0.1, 100),
                                                   (30.0, 0.05, 2400),
                                                   (0.3, 0.2, 300)])
    def test_row_count_matches_the_cadence(self, interval, dt, steps,
                                           verify) -> None:
        """One row per firing, and one for the end."""
        from dt_tools.io import Sampled

        held = MemoryReporter()
        sampled = Sampled(held, interval=interval)
        for step in range(1, steps + 1):
            sampled.report({"dt": dt, "step": step})
        sampled.close()

        fired = TestRateDeadlinesAreExactArithmetic.run_steps(
            interval, dt, steps
        )
        expected = len(fired) + (0 if fired[-1] == steps else 1)
        verify(Check(
            key=f"numerics/cadence/rows/T={interval},dt={dt}",
            quantity=rf"archived rows, \(T = {interval}\), "
                     rf"\(\Delta t = {dt}\), {steps} steps",
            reference=float(expected), computed=float(len(held)),
            tolerance=0.0, absolute=True,
        ))
