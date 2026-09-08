"""Verification against closed forms, one benchmark per component.

Separate from the unit tests, which check behaviour.  Every test here states
an exact solution and measures the distance to it, and where a
discretisation stands between the two it measures the *order* of
convergence rather than a single tolerance -- a scheme can pass a loose
tolerance while being wrong, but it cannot fake its convergence rate.

The closed forms are written out in each docstring so the benchmark can be
checked by reading rather than by trusting the code.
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

try:  # Lands with the multi-rate and sampled-reporter work.
    from dt_tools.core.rates import Rate
    from dt_tools.io import Sampled

    CADENCE = True
except ImportError:  # pragma: no cover - depends on what is merged
    CADENCE = False

needs_cadence = pytest.mark.skipif(
    not CADENCE, reason="component cadences are not merged yet"
)

BETA = 0.0070
GENERATION = 46e-6
FRACTIONS = np.asarray(U235_THERMAL_6GROUP.fractions, dtype=float)
DECAY = np.asarray(U235_THERMAL_6GROUP.decay_constants, dtype=float)


def kinetics_matrix(reactivity: float) -> np.ndarray:
    """The point kinetics generator ``A`` in ``dx/dt = A x + S``.

    Row 0 is the neutron balance, ``((rho - beta)/Lambda) n + sum_i
    lambda_i C_i``; row *i+1* is the precursor balance ``(beta_i/Lambda) n -
    lambda_i C_i``.

    Args:
        reactivity: Delta-k/k, absolute.

    Returns:
        A ``(7, 7)`` array.
    """
    groups = len(FRACTIONS)
    matrix = np.zeros((groups + 1, groups + 1))
    matrix[0, 0] = (reactivity - BETA) / GENERATION
    matrix[0, 1:] = DECAY
    matrix[1:, 0] = FRACTIONS * BETA / GENERATION
    matrix[1:, 1:] = -np.diag(DECAY)
    return matrix


def kinetics_exact(reactivity: float, start: np.ndarray, seconds: float,
                   source: float = 0.0) -> np.ndarray:
    """The exact solution of the point kinetics equations at constant rho.

    With ``A`` constant the system is linear, so

        x(t) = exp(A t) (x0 + A^-1 S) - A^-1 S

    and ``exp(A t)`` follows from the eigendecomposition.  This is the
    analytic solution, evaluated to machine precision -- not another
    integrator.

    Args:
        reactivity: Delta-k/k, held constant.
        start: Initial state, power then precursors.
        seconds: How far to propagate.
        source: Neutron source, in the power's units.

    Returns:
        The state at *seconds*.
    """
    matrix = kinetics_matrix(reactivity)
    forcing = np.zeros(len(start))
    forcing[0] = source
    offset = np.linalg.solve(matrix, forcing)
    values, vectors = np.linalg.eig(matrix)
    weights = np.linalg.solve(vectors, start + offset)
    return np.real(vectors @ (np.exp(values * seconds) * weights)) - offset


def critical_state(power: float) -> np.ndarray:
    """Power and precursors in balance at zero reactivity.

    ``dC_i/dt = 0`` gives ``C_i = beta_i n / (lambda_i Lambda)``.

    Args:
        power: Neutron population.

    Returns:
        The state vector.
    """
    return np.concatenate(
        [[power], FRACTIONS * BETA * power / (DECAY * GENERATION)]
    )


def run_kinetics(reactivity: float, power: float, dt: float, steps: int,
                 source: float = 0.0) -> float:
    """Integrate the component at a fixed step and return the final power."""
    component = PointKinetics(
        KineticsParameters(
            U235_THERMAL_6GROUP, beta_eff=BETA, generation_time=GENERATION,
            source=source,
        ),
        guard_prompt_critical=False,
    ).initialise(power=power)
    ctx = {"rho_total": reactivity, "dt": dt}
    for _ in range(steps):
        component.execute(ctx)
        component.finalize_step(ctx)
    return float(ctx["power"])


class TestPointKineticsAgainstTheExactTransient:
    """The whole transient, not just its asymptotic period.

    The inhour equation only pins the eventual exponential.  A matrix
    exponential pins every instant, including the prompt jump and the
    approach to the asymptote, which is where an integrator goes wrong.
    """

    def test_initial_state_is_the_analytic_equilibrium(self) -> None:
        """``initialise`` must place the precursors where dC/dt = 0."""
        component = PointKinetics(
            KineticsParameters(U235_THERMAL_6GROUP, beta_eff=BETA,
                               generation_time=GENERATION),
        ).initialise(power=100.0)
        assert component.state == pytest.approx(critical_state(100.0))

    def test_zero_reactivity_holds_the_exact_solution(self) -> None:
        """At rho = 0 the equilibrium is a fixed point of the exact flow."""
        start = critical_state(100.0)
        assert kinetics_exact(0.0, start, 100.0) == pytest.approx(start)

    @pytest.mark.parametrize("dollars", [-0.5, -0.1, 0.1, 0.5])
    def test_converges_at_first_order_in_the_step(self, dollars) -> None:
        """Halving dt must halve the error: implicit Euler is first order."""
        reactivity = dollars * BETA
        exact = kinetics_exact(reactivity, critical_state(100.0), 10.0)[0]

        errors = []
        for dt in (0.05, 0.025, 0.0125, 0.00625):
            got = run_kinetics(reactivity, 100.0, dt, int(round(10.0 / dt)))
            errors.append(abs(got - exact) / exact)

        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine == pytest.approx(2.0, rel=0.1)

    def test_a_fine_step_reproduces_the_transient_throughout(self) -> None:
        """Not just at the end: every decade of the transient."""
        reactivity = 0.25 * BETA
        for seconds in (0.1, 1.0, 10.0, 100.0):
            exact = kinetics_exact(reactivity, critical_state(100.0),
                                   seconds)[0]
            got = run_kinetics(reactivity, 100.0, 1e-3,
                               int(round(seconds / 1e-3)))
            assert got == pytest.approx(exact, rel=2e-3)

    def test_source_driven_subcritical_matches_the_exact_flow(self) -> None:
        """A source makes it inhomogeneous; the closed form still holds."""
        reactivity = -5.0 * BETA
        exact = kinetics_exact(reactivity, critical_state(1.0), 50.0,
                               source=0.15)[0]
        got = run_kinetics(reactivity, 1.0, 1e-3, 50_000, source=0.15)
        assert got == pytest.approx(exact, rel=2e-3)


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
        self, dollars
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
        assert ctx["power"] == pytest.approx(expected, rel=1e-6)
        # Steady means critical: a micro-dollar is well inside the
        # tolerance the power was declared settled at.
        assert ctx["rho_total"] / BETA == pytest.approx(0.0, abs=1e-6)


class TestAndersonOnALinearFixedPoint:
    """A linear fixed point is where acceleration can be checked exactly.

    For ``g(x) = M x + b`` the fixed point is ``x* = (I - M)^-1 b``, plain
    iteration contracts by the spectral radius of *M*, and Anderson with
    depth at least the dimension is a secant method on an affine residual
    -- so it must land on ``x*`` to machine precision in at most
    ``n + 1`` iterations, however slowly Picard would have crawled.
    """

    MATRIX = np.array([[0.9, 0.2], [0.1, 0.85]])
    OFFSET = np.array([1.0, -0.5])

    @property
    def fixed_point(self) -> np.ndarray:
        """``(I - M)^-1 b``."""
        return np.linalg.solve(np.eye(2) - self.MATRIX, self.OFFSET)

    def apply(self, x) -> np.ndarray:
        """One application of ``g``."""
        return self.MATRIX @ np.asarray(x, dtype=float) + self.OFFSET

    def test_picard_contracts_at_the_spectral_radius(self) -> None:
        """The baseline the acceleration has to beat, and its exact rate."""
        radius = max(abs(np.linalg.eigvals(self.MATRIX)))
        x = np.zeros(2)
        errors = []
        for _ in range(60):
            x = self.apply(x)
            errors.append(np.linalg.norm(x - self.fixed_point))
        observed = (errors[-1] / errors[-11]) ** 0.1
        assert observed == pytest.approx(radius, rel=1e-3)

    def test_anderson_terminates_finitely_on_an_affine_problem(self) -> None:
        """Machine precision within depth + 2 steps, where Picard is at O(10).

        Finite termination is the property being verified: on an affine
        residual the extrapolation is exact once the history spans the
        space, so this cannot be passed by merely converging fast.
        """
        anderson = Anderson(depth=2)
        x = [0.0, 0.0]
        for _ in range(4):
            x = anderson.next(x, list(self.apply(x)))
        assert np.asarray(x) == pytest.approx(self.fixed_point, abs=1e-9)

        picard = np.zeros(2)
        for _ in range(4):
            picard = self.apply(picard)
        assert np.linalg.norm(picard - self.fixed_point) > 1.0

    @pytest.mark.parametrize("ridge", [1e-10, 1e-12, 1e-14])
    def test_the_ridge_biases_the_extrapolation_in_proportion(
        self, ridge
    ) -> None:
        """The regularisation is what stops termination being exact.

        At the step where the history first spans the space the error is
        proportional to *ridge* -- a decade of regularisation buys a decade
        of bias -- and only roundoff floors it.  Worth pinning: it is the
        one place the default trades accuracy for conditioning.
        """
        anderson = Anderson(depth=2, ridge=ridge)
        x = [0.0, 0.0]
        for _ in range(3):
            x = anderson.next(x, list(self.apply(x)))
        error = np.linalg.norm(np.asarray(x) - self.fixed_point)
        assert error == pytest.approx(1.7e6 * ridge, rel=0.2)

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
    def test_rate_and_estimate_match_the_series(self, ratio) -> None:
        """Both, to machine precision, on an exactly geometric residual."""
        progress = Progress()
        error = 1.0
        for _ in range(8):
            progress.observe(error)
            error *= ratio

        assert progress.rate == pytest.approx(ratio)
        assert progress.error == pytest.approx(error / ratio)
        assert progress.estimate == pytest.approx(
            progress.error * ratio / (1.0 - ratio)
        )

    def test_a_non_contracting_series_has_no_finite_estimate(self) -> None:
        """At r >= 1 the tail diverges and there is nothing to estimate."""
        progress = Progress()
        for error in (1.0, 1.1, 1.21, 1.331):
            progress.observe(error)
        assert progress.estimate == np.inf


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
        self, gain_a, gain_b
    ) -> None:
        """x* = (c + a d) / (1 - a b), to the solver's own tolerance."""
        shift_c, shift_d = 2.0, -1.0
        expected = (shift_c + gain_a * shift_d) / (1.0 - gain_a * gain_b)

        twin = self.build(gain_a, gain_b, shift_c, shift_d)
        twin.set_initial_data({"y": 0.0})
        ctx = twin.step({})

        assert ctx["x"] == pytest.approx(expected, rel=1e-12)
        assert ctx["y"] == pytest.approx(gain_b * expected + shift_d,
                                         rel=1e-12)

    def test_the_sweep_contracts_at_the_product_of_the_gains(self) -> None:
        """Each sweep multiplies the distance to x* by exactly ``a b``."""
        gain_a, gain_b, shift_c, shift_d = 0.6, 0.5, 2.0, -1.0
        expected = (shift_c + gain_a * shift_d) / (1.0 - gain_a * gain_b)

        x, errors = 0.0, []
        for _ in range(12):
            y = gain_b * x + shift_d
            x = gain_a * y + shift_c
            errors.append(abs(x - expected))

        for coarse, fine in zip(errors, errors[1:]):
            assert fine / coarse == pytest.approx(gain_a * gain_b, rel=1e-9)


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

    def test_square_root(self) -> None:
        """knob**2 = 2 has the root sqrt(2)."""
        assert self.search(lambda k: k * k, 2.0) == pytest.approx(
            np.sqrt(2.0), abs=1e-9
        )

    def test_a_cubic_with_an_irrational_root(self) -> None:
        """knob**3 - 2 knob = 5 has one real root, near 2.0946."""
        root = self.search(lambda k: k**3 - 2.0 * k, 5.0, bounds=(1.0, 5.0))
        assert root**3 - 2.0 * root == pytest.approx(5.0, abs=1e-9)

    def test_a_monotone_decreasing_gauge(self) -> None:
        """Direction must not matter: exp(-knob) = 0.5 gives ln 2."""
        assert self.search(lambda k: np.exp(-k), 0.5) == pytest.approx(
            np.log(2.0), abs=1e-9
        )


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

    DECAY = 2.1e-5
    CAPTURE = 2.65e-18
    YIELD = 0.0663
    FISSION = 0.13
    FLUXES = (1e11, 5e12, 2e13, 8e13)

    def chain(self):
        """A one-nuclide chain with a fission source and capture removal."""
        from dt_tools.components.bateman import DecayChain, Nuclide

        return DecayChain(
            [Nuclide("a", decay_constant=self.DECAY,
                     absorption_xs=self.CAPTURE, fission_yield=self.YIELD)],
            [],
            fission_xs=self.FISSION,
        )

    def exact(self, flux: float, seconds: float) -> float:
        """The saturation closed form at one flux."""
        removal = self.DECAY + self.CAPTURE * flux
        equilibrium = self.YIELD * self.FISSION * flux / removal
        return equilibrium * (1.0 - np.exp(-removal * seconds))

    def member(self, _index: int):
        """One cell of the ensemble."""
        from dt_tools.components.bateman import ChainBatemanComponent

        class Cell(ChainBatemanComponent):
            """A named chain, so it can be a component."""

            name = "cell"

        return Cell(self.chain(), {"a": 0.0})

    def build(self):
        """The ensemble, scattered on the flux."""
        from dt_tools.core.adapters import Mapped

        return Mapped(self.member, len(self.FLUXES),
                      scatter={"flux": "fluxes"}, prefix="cell_")

    def test_every_member_matches_its_own_closed_form(self) -> None:
        """Member by member, not just in aggregate."""
        seconds, dt = 3600.0, 1.0
        twin = Twin().add(self.build())
        ctx = None
        for _ in range(int(seconds / dt)):
            ctx = twin.step({"fluxes": self.FLUXES, "dt": dt})

        got = np.asarray(ctx["cell_n_a"], dtype=float)
        want = np.array([self.exact(f, seconds) for f in self.FLUXES])
        assert got == pytest.approx(want, rel=1e-3)

    def test_the_mean_flux_would_give_a_different_answer(self) -> None:
        """The check has teeth: saturation makes the ensemble non-linear."""
        seconds = 3600.0
        per_member = sum(self.exact(f, seconds) for f in self.FLUXES)
        at_the_mean = len(self.FLUXES) * self.exact(
            float(np.mean(self.FLUXES)), seconds
        )
        assert at_the_mean != pytest.approx(per_member, rel=0.01)


@needs_cadence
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
        self, interval, dt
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
        assert fired == expected

    def test_an_unaligned_interval_keeps_its_mean_exactly(self) -> None:
        """0.3 s on a 0.2 s step: no whole number of steps, no drift.

        Individual gaps alternate 1 and 2 steps; the mean must be the
        interval itself, not the 0.4 s a run-to-run measurement would give.
        """
        interval, dt = 0.3, 0.2
        fired = self.run_steps(interval, dt, 3001)
        span = (fired[-1] - fired[0]) * dt
        assert span / (len(fired) - 1) == pytest.approx(interval, rel=1e-12)


@needs_cadence
class TestSampledReporterCount:  # pylint: disable=too-few-public-methods
    """How many rows a sampled archive holds, in closed form.

    A reporter on an interval keeps one row per firing of the same rate, so
    over *N* steps the count is the length of that sequence -- plus the
    final row, which is kept because the last step of a run is the one a
    reader looks at first.
    """

    @pytest.mark.parametrize("interval,dt,steps", [(1.0, 0.1, 100),
                                                   (30.0, 0.05, 2400),
                                                   (0.3, 0.2, 300)])
    def test_row_count_matches_the_cadence(self, interval, dt, steps) -> None:
        """One row per firing, and one for the end."""
        held = MemoryReporter()
        sampled = Sampled(held, interval=interval)
        for step in range(1, steps + 1):
            sampled.report({"dt": dt, "step": step})
        sampled.close()

        fired = TestRateDeadlinesAreExactArithmetic.run_steps(
            interval, dt, steps
        )
        expected = len(fired) + (0 if fired[-1] == steps else 1)
        assert len(held) == expected
