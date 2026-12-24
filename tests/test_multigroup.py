"""Tests for the multigroup neutron balance with buckling.

Verified against closed forms rather than against itself:

* the one- and two-group analytic eigenvalues, exactly;
* the rank-one closed form against a general eigensolve and against power
  iteration, three independent paths to the same *k*;
* the multigroup inhour equation, which involves no generator matrix at all;
* and at ``G = 1``, against :class:`PointKinetics`, whose own asymptotic rate
  is independently checked against the point-kinetics inhour equation.

Nothing here is nuclear data. The cross sections are synthetic sets chosen to
be physically well-posed and analytically tractable; real work needs a real
evaluation.
"""

import numpy as np
import pytest

from dt_tools import Twin
from dt_tools.components import FuelTemperature
from dt_tools.components.kinetics import (
    U235_THERMAL_6GROUP,
    DelayedNeutronData,
    KineticsParameters,
    PointKinetics,
    PromptCriticalError,
)
from dt_tools.components.multigroup import (
    MultigroupBalance,
    MultigroupCrossSections,
    MultigroupKinetics,
    StepTooLargeError,
    SubcriticalRequiredError,
    _growth_rate,
)
from dt_tools.components.parameters import Function, Interpolated

from fixtures.triga import triga_pin
from tests.fixed import refused

BETA = 0.0070

# -- Synthetic cross section sets ------------------------------------

#: A two-group set. Absorption is 0.01 and 0.10, down-scatter 0.02.
TWO_GROUP = {
    "total": [0.53, 1.20],
    "scatter": [[0.50, 0.00], [0.02, 1.10]],
    "nu_fission": [0.005, 0.15],
    "chi": [1.0, 0.0],
    "diffusion": [1.4, 0.4],
    "velocities": [1.0e7, 2.2e5],
}

#: Energy released per neutron produced: 200 MeV per fission over nu = 2.43.
#: Lets the fixtures derive kappa_sig_f from nu_sig_f rather than carrying a
#: second invented number that could silently disagree with the first.
JOULES_PER_NEUTRON = 3.2e-11 / 2.43


def _with_energy(settings):
    """Add a kappa_sig_f consistent with the set's own nu_sig_f."""
    if "kappa_fission" not in settings:
        settings["kappa_fission"] = JOULES_PER_NEUTRON * np.asarray(
            settings["nu_fission"], dtype=float
        )
    return settings


#: One-group constants, with in-group scattering present so that the
#: cancellation against the total cross section is actually exercised.
ONE_SIG_A, ONE_SIG_IN, ONE_D, ONE_B2, ONE_V = 0.08, 0.40, 1.1, 0.0035, 2.2e5
ONE_LOSS = ONE_SIG_A + ONE_D * ONE_B2

SYNTHETIC_8GROUP = DelayedNeutronData(
    fractions=[0.038, 0.107, 0.106, 0.188, 0.204, 0.203, 0.128, 0.026],
    decay_constants=[1.27e-2, 3.0e-2, 3.4e-2, 1.16e-1, 2.9e-1, 3.3e-1,
                     1.40e0, 3.87e0],
    name="synthetic 8 group (test only)",
)


def two_group(**kwargs):
    """The two-group set, with overrides.

    Note this is *prompt supercritical* as it stands -- k = 1.036, so
    k(1 - beta) = 1.029 -- which is fine for steady-state algebra but not
    something to integrate in time. Use :func:`critical_two_group` for that.
    """
    return MultigroupCrossSections(
        groups=2,
        **_with_energy({**TWO_GROUP, "buckling": 2.5e-3, **kwargs}),
    )


def critical_two_group(k_target=1.0, **kwargs):
    """The two-group set with its fission scaled to give exactly *k_target*."""
    found, _ = two_group(**kwargs).evaluate({}).solve()
    scaled = np.asarray(TWO_GROUP["nu_fission"]) * (k_target / found)
    return two_group(nu_fission=scaled, **kwargs)


def one_group(k_target=1.0, **kwargs):
    """A one-group set scaled to give exactly *k_target*."""
    return MultigroupCrossSections(
        groups=1,
        **_with_energy(
            {
                "total": [ONE_SIG_A + ONE_SIG_IN],
                "scatter": [[ONE_SIG_IN]],
                "nu_fission": [ONE_LOSS * k_target],
                "chi": [1.0],
                "diffusion": [ONE_D],
                "buckling": ONE_B2,
                "velocities": [ONE_V],
                **kwargs,
            }
        ),
    )


def random_set(groups, k_target, seed):
    """A well-posed random set of *groups* groups, scaled to *k_target*.

    Down-scattering only, with out-scatter held to 75% of the total so that
    absorption stays positive, and a fast-to-thermal speed range.
    """
    rng = np.random.default_rng(seed)
    total = rng.uniform(0.4, 1.4, groups)
    scatter = np.zeros((groups, groups))
    for source in range(groups):
        for sink in range(source, groups):
            scatter[sink, source] = rng.uniform(0.0, 0.3)
        scatter[:, source] *= (
            0.75 * total[source] / max(scatter[:, source].sum(), 1e-30)
        )
    chi = np.zeros(groups)
    chi[0] = 1.0
    common = {
        "groups": groups,
        "total": total,
        "scatter": scatter,
        "chi": chi,
        "diffusion": rng.uniform(0.4, 2.0, groups),
        "buckling": 0.003,
        "velocities": np.logspace(7.0, 5.3, groups),
    }
    guess = rng.uniform(0.02, 0.4, groups)
    trial = MultigroupCrossSections(nu_fission=guess, **common)
    found, _ = trial.evaluate({}).solve()
    scaled = guess * (k_target / found)
    return MultigroupCrossSections(
        nu_fission=scaled,
        kappa_fission=JOULES_PER_NEUTRON * scaled,
        **common,
    )


ALL_GROUP_COUNTS = [
    pytest.param(1, id="1group"),
    pytest.param(2, id="2group"),
    pytest.param(3, id="3group"),
    pytest.param(8, id="8group"),
]


# -- Independent solvers, for cross-checking -------------------------


def power_iteration(operators, limit=200000):
    """Fission source iteration: the method that survives to a mesh."""
    flux = np.ones(operators.groups)
    k_eff = 1.0
    for _ in range(limit):
        nxt = np.linalg.solve(
            operators.loss, operators.production @ flux / k_eff
        )
        k_next = k_eff * float(
            (operators.nu_fission @ nxt) / (operators.nu_fission @ flux)
        )
        settled = abs(k_next - k_eff) < 1e-15 * max(k_eff, 1.0)
        shape = nxt / nxt.sum()
        if settled and np.allclose(shape, flux / flux.sum(), atol=1e-14):
            return k_next, shape
        flux, k_eff = nxt, k_next
    raise AssertionError("power iteration did not converge")


def dense_eigensolve(operators):
    """The general eigenproblem, making no use of the rank-one structure."""
    values, vectors = np.linalg.eig(
        np.linalg.solve(operators.loss, operators.production)
    )
    dominant = int(np.argmax(np.abs(values)))
    shape = vectors[:, dominant].real
    return float(values[dominant].real), shape / shape.sum()


def bisect(func, low, high, iterations=200):
    """Dependency-free root find, so the tests need no scipy."""
    f_low = func(low)
    assert f_low * func(high) < 0.0, "root is not bracketed"
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        f_mid = func(mid)
        if f_mid == 0.0:
            return mid
        if f_low * f_mid < 0.0:
            high = mid
        else:
            low, f_low = mid, f_mid
    return 0.5 * (low + high)


def inhour_rate(operators, beta_eff, fractions, decay_constants):
    """Solve the multigroup inhour equation for the asymptotic rate.

    Substituting ``phi = phi_hat exp(w t)`` and eliminating the precursors
    via ``C_i = beta_i nu_sig_f^T phi / (w + lambda_i)`` gives

        [(1 - beta) + sum_i lambda_i beta_i / (w + lambda_i)]
            * nu_sig_f^T (A + w/v)^-1 chi  =  1

    which uses only the operators -- never the generator whose eigenvalue it
    is being compared against.
    """
    partials = fractions * beta_eff

    def residual(rate):
        delayed = float((decay_constants * partials / (rate + decay_constants)).sum())
        shifted = operators.loss + np.diag(rate / operators.velocities)
        gain = float(
            operators.nu_fission @ np.linalg.solve(shifted, operators.chi)
        )
        return ((1.0 - beta_eff) + delayed) * gain - 1.0

    smallest = float(np.min(decay_constants))
    return bisect(residual, -smallest * 0.999999999, 1.0e5)


class TestClosedFormEigenvalue:
    """The rank-one closed form, against every other route to k."""

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    @pytest.mark.parametrize("k_target", [0.9, 1.0, 1.15])
    def test_matches_a_dense_eigensolve(self, groups, k_target) -> None:
        """k = nu_sig_f^T A^-1 chi is the dominant eigenvalue of A^-1 F."""
        operators = random_set(groups, k_target, 11 + groups).evaluate({})
        k_closed, flux = operators.solve()
        k_dense, shape = dense_eigensolve(operators)
        assert k_closed == pytest.approx(k_dense, rel=1e-12)
        assert flux == pytest.approx(shape, rel=1e-10)

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    def test_matches_power_iteration(self, groups) -> None:
        """And the iterative method a spatial solver would have to use."""
        operators = random_set(groups, 1.05, 21 + groups).evaluate({})
        k_closed, flux = operators.solve()
        k_iterated, shape = power_iteration(operators)
        assert k_closed == pytest.approx(k_iterated, rel=1e-12)
        assert flux == pytest.approx(shape, rel=1e-9)

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    def test_the_scaling_hits_the_requested_k(self, groups) -> None:
        """The fixture is only useful if it is exact."""
        for k_target in (0.8, 1.0, 1.2):
            k_eff, _ = random_set(groups, k_target, 31).evaluate({}).solve()
            assert k_eff == pytest.approx(k_target, rel=1e-12)

    def test_one_group_matches_the_analytic_form(self) -> None:
        """k = nu_sig_f / (sig_a + D B^2), the non-leakage form."""
        for k_target in (0.5, 1.0, 1.4):
            operators = one_group(k_target).evaluate({})
            k_eff, flux = operators.solve()
            nu_fission = ONE_LOSS * k_target
            assert k_eff == pytest.approx(
                nu_fission / (ONE_SIG_A + ONE_D * ONE_B2), rel=1e-14
            )
            k_inf = nu_fission / ONE_SIG_A
            diffusion_area = ONE_D / ONE_SIG_A
            assert k_eff == pytest.approx(
                k_inf / (1.0 + diffusion_area * ONE_B2), rel=1e-14
            )
            assert flux == pytest.approx([1.0])

    def test_two_group_matches_the_analytic_form(self) -> None:
        """The textbook two-group eigenvalue, with chi entirely in group 1."""
        buckling = 2.5e-3
        operators = two_group(buckling=buckling).evaluate({})
        k_eff, flux = operators.solve()
        sig_a1, sig_a2, down = 0.01, 0.10, 0.02
        fast = sig_a1 + down + 1.4 * buckling
        thermal = sig_a2 + 0.4 * buckling
        assert k_eff == pytest.approx(
            (0.005 + 0.15 * down / thermal) / fast, rel=1e-13
        )
        # And the spectrum: thermal / fast = down-scatter over thermal loss.
        assert flux[1] / flux[0] == pytest.approx(down / thermal, rel=1e-13)

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    def test_the_neutron_balance_closes(self, groups) -> None:
        """Production over k equals absorption plus leakage, exactly."""
        operators = random_set(groups, 1.07, 41 + groups).evaluate({})
        k_eff, flux = operators.solve()
        production = operators.fission_source(flux) / k_eff
        removal = float((operators.absorption + operators.leakage) @ flux)
        assert production == pytest.approx(removal, rel=1e-12)

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    def test_the_flux_is_strictly_positive(self, groups) -> None:
        """Perron-Frobenius, which is what makes the direct solve safe."""
        _, flux = random_set(groups, 1.02, 51 + groups).evaluate({}).solve()
        assert np.all(flux > 0.0)
        assert flux.sum() == pytest.approx(1.0)

    def test_a_non_multiplying_medium_gives_zero(self) -> None:
        """No fission, no eigenvalue -- but still a well-defined spectrum."""
        operators = two_group(nu_fission=[0.0, 0.0]).evaluate({})
        k_eff, flux = operators.solve()
        assert k_eff == pytest.approx(0.0)
        assert np.all(flux > 0.0)


class TestBuckling:
    """Leakage, entering as one more cross section."""

    def test_zero_buckling_is_the_infinite_medium(self) -> None:
        """With B^2 = 0 the leakage term vanishes entirely."""
        operators = MultigroupCrossSections(
            groups=1,
            total=[ONE_SIG_A + ONE_SIG_IN],
            scatter=[[ONE_SIG_IN]],
            nu_fission=[0.11],
            chi=[1.0],
            diffusion=[ONE_D],
            buckling=0.0,
        ).evaluate({})
        k_eff, _ = operators.solve()
        assert k_eff == pytest.approx(0.11 / ONE_SIG_A, rel=1e-14)
        assert operators.leakage == pytest.approx([0.0])

    def test_leakage_lowers_k(self) -> None:
        """Monotone in the buckling, which is what makes it a control."""
        previous = None
        for buckling in (0.0, 1e-3, 3e-3, 1e-2):
            k_eff, _ = two_group(buckling=buckling).evaluate({}).solve()
            if previous is not None:
                assert k_eff < previous
            previous = k_eff

    def test_critical_buckling_round_trips(self) -> None:
        """Find B^2 giving k = 1, then confirm it does."""

        def excess(buckling):
            k_eff, _ = two_group(buckling=buckling).evaluate({}).solve()
            return k_eff - 1.0

        critical = bisect(excess, 0.0, 0.05)
        k_eff, _ = two_group(buckling=critical).evaluate({}).solve()
        assert k_eff == pytest.approx(1.0, abs=1e-12)

    def test_one_group_critical_buckling_matches_the_closed_form(self) -> None:
        """B^2 = (nu_sig_f - sig_a) / D, solved directly."""
        nu_fission = 0.11
        expected = (nu_fission - ONE_SIG_A) / ONE_D
        operators = MultigroupCrossSections(
            groups=1,
            total=[ONE_SIG_A + ONE_SIG_IN],
            scatter=[[ONE_SIG_IN]],
            nu_fission=[nu_fission],
            chi=[1.0],
            diffusion=[ONE_D],
            buckling=expected,
        ).evaluate({})
        k_eff, _ = operators.solve()
        assert k_eff == pytest.approx(1.0, abs=1e-14)

    def test_a_scalar_buckling_spreads_over_the_groups(self) -> None:
        """One number for the whole core is the normal case."""
        scalar = two_group(buckling=2.5e-3).evaluate({})
        per_group = two_group(buckling=[2.5e-3, 2.5e-3]).evaluate({})
        assert scalar.leakage == pytest.approx(per_group.leakage)
        assert scalar.solve()[0] == pytest.approx(per_group.solve()[0])

    def test_a_group_dependent_buckling_is_allowed(self) -> None:
        """Nothing forces one buckling for every group."""
        operators = two_group(buckling=[2.0e-3, 3.0e-3]).evaluate({})
        assert operators.leakage == pytest.approx([1.4 * 2.0e-3, 0.4 * 3.0e-3])

    def test_a_negative_buckling_is_accepted(self) -> None:
        """The reason buckling is not a CrossSection: it may be negative.

        A reflector-dominated configuration carries a negative B^2, raising k
        above its infinite-medium value. A non-negativity check would reject
        a physically real case.
        """
        bare, _ = two_group(buckling=0.0).evaluate({}).solve()
        reflected, _ = two_group(buckling=-1.0e-3).evaluate({}).solve()
        assert reflected > bare

    def test_buckling_may_depend_on_the_state(self) -> None:
        """The whole point of it being a Parameter."""
        cross_sections = two_group(
            buckling=Interpolated("rod_position", [0.0, 1.0], [1.0e-3, 6.0e-3])
        )
        assert cross_sections.depends_on == frozenset({"rod_position"})
        withdrawn, _ = cross_sections.evaluate({"rod_position": 0.0}).solve()
        inserted, _ = cross_sections.evaluate({"rod_position": 1.0}).solve()
        assert withdrawn > inserted

    def test_a_negative_buckling_that_cancels_absorption_is_rejected(self) -> None:
        """Leakage may be negative, but not enough to break the balance."""
        with pytest.raises(ValueError, match="absorption \\+ leakage must be"):
            two_group(buckling=-1.0).evaluate({})


class TestReductionToPointKinetics:
    """At one group this *is* point kinetics, so the two must agree.

    ``PointKinetics`` is independently validated against the inhour equation
    and steps exactly, so agreement here validates the multigroup generator
    -- assembly, delayed coupling and velocities -- to machine precision, and
    its implicit-Euler time integration to first order.

    The mapping is ``Lambda = 1 / (v nu_sig_f)`` and ``rho = (k - 1) / k``.
    """

    @staticmethod
    def _pair(k_target, data=U235_THERMAL_6GROUP):
        """One-group multigroup kinetics and its point-kinetics twin."""
        nu_fission = ONE_LOSS * k_target
        multigroup = MultigroupKinetics(
            one_group(k_target),
            data,
            beta_eff=BETA,
            guard_prompt_critical=False,
        )
        point = PointKinetics(
            KineticsParameters(
                data,
                beta_eff=BETA,
                generation_time=1.0 / (ONE_V * nu_fission),
            ),
        )
        return (k_target - 1.0) / k_target, multigroup, point

    @staticmethod
    def _march(multigroup, point, reactivity, duration, step):
        """Step both from the same critical start."""
        multigroup.initialise(1.0)
        point.initialise(power=1.0)
        spectral, lumped = Twin().add(multigroup), Twin().add(point)
        for _ in range(int(round(duration / step))):
            spectral.step({"dt": step})
            lumped.step({"dt": step, "rho_total": reactivity})

    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(U235_THERMAL_6GROUP.collapse(), id="1precursor"),
            pytest.param(U235_THERMAL_6GROUP, id="6precursor"),
            pytest.param(SYNTHETIC_8GROUP, id="8precursor"),
        ],
    )
    @pytest.mark.parametrize("k_target", [0.999, 1.0, 1.003])
    def test_the_generators_are_the_same_system(self, data, k_target) -> None:
        """To machine precision, with no time step in the comparison.

        The two conventions differ by exactly the neutron speed. Precursor
        production is ``beta_i nu_sig_f^T phi`` here against ``beta_i n /
        Lambda`` in point kinetics, and with ``Lambda = 1/(v nu_sig_f)`` the
        latter is ``beta_i n v nu_sig_f`` -- a factor of *v* larger at equal
        amplitude. So the generators are similar under ``diag(1, 1/v, ...)``.
        """
        reactivity, multigroup, point = self._pair(k_target, data)
        _, generator, _ = multigroup._system({})  # pylint: disable=protected-access
        matrix = point.parameters.evaluate({}).matrix(reactivity)
        scale = np.diag([1.0] + [1.0 / ONE_V] * data.groups)
        assert generator == pytest.approx(
            scale @ matrix @ np.linalg.inv(scale), rel=1e-10
        )

    @pytest.mark.parametrize("k_target", [0.999, 1.0005, 1.003])
    def test_the_transient_converges_at_first_order(self, k_target) -> None:
        """Implicit Euler against the exact point-kinetics step: halving the
        step halves the gap."""
        gaps = []
        for step in (2.0e-3, 1.0e-3):
            reactivity, multigroup, point = self._pair(k_target)
            self._march(multigroup, point, reactivity, 1.0, step)
            gaps.append(multigroup.flux[0] / point.power - 1.0)
        assert gaps[1] == pytest.approx(gaps[0] / 2.0, rel=0.05)

    def test_a_long_transient_stays_close(self) -> None:
        """50 s and three orders of magnitude, within implicit Euler's error."""
        reactivity, multigroup, point = self._pair(1.003)
        self._march(multigroup, point, reactivity, 50.0, 1.0e-2)
        assert multigroup.flux[0] > 100.0
        assert multigroup.flux[0] == pytest.approx(point.power, rel=5e-3)

    def test_the_precursor_inventories_agree(self) -> None:
        """Not just the amplitude: the delayed state matches too, a factor
        of *v* apart."""
        reactivity, multigroup, point = self._pair(1.0008)
        self._march(multigroup, point, reactivity, 5.0, 1.0e-2)
        assert multigroup.precursors == pytest.approx(
            point.state[1:] / ONE_V, rel=1e-3
        )


class TestInhourEquation:
    """The asymptotic rate, against a closed form that uses no generator."""

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    @pytest.mark.parametrize("k_target", [0.998, 1.0004, 1.002])
    def test_matches_at_any_group_count(self, groups, k_target) -> None:
        """Group-count agnostic, so one test covers 1, 2, 3 and 8."""
        operators = random_set(groups, k_target, 61 + groups).evaluate({})
        data = U235_THERMAL_6GROUP
        spectrum = np.tile(operators.chi, (data.groups, 1))
        generator = operators.generator(
            beta_eff=BETA,
            fractions=data.fractions,
            decay_constants=data.decay_constants,
            delayed_spectrum=spectrum,
        )
        expected = inhour_rate(
            operators, BETA, data.fractions, data.decay_constants
        )
        assert _growth_rate(generator) == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    def test_critical_gives_a_zero_rate(self, groups) -> None:
        """At k = 1 the asymptotic rate is exactly zero, so compare absolutely.

        Relative comparison is meaningless here: both routes land at round-off,
        and their ratio is arbitrary.
        """
        operators = random_set(groups, 1.0, 71 + groups).evaluate({})
        data = U235_THERMAL_6GROUP
        generator = operators.generator(
            beta_eff=BETA,
            fractions=data.fractions,
            decay_constants=data.decay_constants,
            delayed_spectrum=np.tile(operators.chi, (data.groups, 1)),
        )
        assert _growth_rate(generator) == pytest.approx(0.0, abs=1e-11)

    def test_the_simulated_growth_matches_the_rate(self) -> None:
        """Marching the solver reproduces the predicted exponential.

        Settled long enough for the slowest precursor mode to die away: the
        1.24e-2 /s group has an 81 s time constant, so a short run measures a
        transient, not the asymptote.
        """
        cross_sections = random_set(2, 1.0015, 81)
        operators = cross_sections.evaluate({})
        data = U235_THERMAL_6GROUP
        expected = inhour_rate(
            operators, BETA, data.fractions, data.decay_constants
        )
        kinetics = MultigroupKinetics(
            cross_sections, data, beta_eff=BETA, substeps=4
        ).initialise(1.0)
        twin = Twin().add(kinetics)
        for _ in range(4000):
            twin.step({"dt": 0.1})
        first = float(kinetics.flux.sum())
        for _ in range(1000):
            twin.step({"dt": 0.1})
        second = float(kinetics.flux.sum())
        measured = np.log(second / first) / 100.0
        assert measured == pytest.approx(expected, rel=2e-3)


class TestFixedSource:
    """The subcritical steady state, which needs no eigenvalue."""

    def test_matches_a_direct_balance(self) -> None:
        """(A - F) phi = S, checked by substituting back."""
        operators = two_group(nu_fission=[0.004, 0.10]).evaluate({})
        source = np.array([1.0e10, 0.0])
        flux = operators.fixed_source(source)
        residual = (operators.loss - operators.production) @ flux - source
        assert np.all(np.abs(residual) < 1e-3)
        assert np.all(flux > 0.0)

    def test_one_group_matches_the_closed_form(self) -> None:
        """phi = S / (sig_a + D B^2 - nu_sig_f), directly."""
        k_target = 0.8
        operators = one_group(k_target).evaluate({})
        source = np.array([5.0e9])
        flux = operators.fixed_source(source)
        expected = 5.0e9 / (ONE_LOSS - ONE_LOSS * k_target)
        assert flux[0] == pytest.approx(expected, rel=1e-12)

    def test_approaching_critical_raises_the_flux(self) -> None:
        """The 1/(1-k) blow-up, which is why there is no steady state at k=1."""
        source = np.array([1.0e10])
        previous = None
        for k_target in (0.5, 0.9, 0.99):
            flux = one_group(k_target).evaluate({}).fixed_source(source)
            if previous is not None:
                assert flux[0] > previous
            previous = flux[0]

    @pytest.mark.parametrize("k_target", [1.0 + 1e-12, 1.05])
    def test_at_or_above_critical_is_refused(self, k_target) -> None:
        """No steady state exists there, so it is not quietly approximated.

        Exactly ``k = 1`` is not usable as a test point: the one-group fixture
        lands on 0.9999999999999997, because ``sig_a + D B^2`` does not
        round-trip through the operator assembly bit-for-bit. The guard tests
        ``k >= 1``, which is the mathematically exact condition; how close to
        it a given set of constants can be placed is a separate question.
        """
        operators = one_group(k_target).evaluate({})
        with pytest.raises(SubcriticalRequiredError) as info:
            operators.fixed_source(np.array([1.0e10]))
        assert info.value.k_eff == pytest.approx(k_target, rel=1e-12)

    def test_just_below_critical_gives_an_enormous_flux(self) -> None:
        """Not an error -- the physics really does diverge as k -> 1."""
        flux = one_group(1.0 - 1e-9).evaluate({}).fixed_source(np.array([1.0]))
        assert flux[0] > 1e9

    def test_the_component_equilibrium_is_a_fixed_point(self) -> None:
        """Committed by equilibrium(), it must then not move."""
        kinetics = MultigroupKinetics(
            one_group(0.95), U235_THERMAL_6GROUP, beta_eff=BETA,
            source=1.0e8,
        ).equilibrium()
        start = kinetics.state.copy()
        twin = Twin().add(kinetics)
        for _ in range(500):
            twin.step({"dt": 0.05})
        assert kinetics.state == pytest.approx(start, rel=1e-9)

    def test_equilibrium_needs_a_source(self) -> None:
        """Without one the only equilibrium is zero, so say so."""
        kinetics = MultigroupKinetics(
            one_group(0.95), U235_THERMAL_6GROUP, beta_eff=BETA
        )
        with pytest.raises(ValueError, match="needs a source"):
            kinetics.equilibrium()

    def test_equilibrium_refuses_at_critical(self) -> None:
        """Same reason as the operator-level solve."""
        kinetics = MultigroupKinetics(
            one_group(1.01), U235_THERMAL_6GROUP, beta_eff=BETA,
            source=1.0e8, guard_prompt_critical=False,
        )
        with pytest.raises(SubcriticalRequiredError):
            kinetics.equilibrium()


class TestSteadyState:
    """Criticality must be a genuine fixed point."""

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    def test_critical_does_not_drift(self, groups) -> None:
        """k = 1 held for 2000 steps, at any group count."""
        kinetics = MultigroupKinetics(
            random_set(groups, 1.0, 91 + groups),
            U235_THERMAL_6GROUP,
            beta_eff=BETA,
        ).initialise(1.0)
        twin = Twin().add(kinetics)
        start = kinetics.flux.copy()
        for _ in range(2000):
            twin.step({"dt": 0.05})
        assert kinetics.flux == pytest.approx(start, rel=1e-9)

    def test_initialise_puts_the_flux_on_the_eigenvector(self) -> None:
        """Scaled to the requested total."""
        cross_sections = two_group(buckling=2.5e-3)
        kinetics = MultigroupKinetics(
            cross_sections, U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e13)
        _, shape = cross_sections.evaluate({}).solve()
        assert kinetics.flux == pytest.approx(shape * 1.0e13)
        assert kinetics.flux.sum() == pytest.approx(1.0e13)

    def test_precursors_start_in_balance(self) -> None:
        """C_i = beta_i nu_sig_f^T phi / lambda_i, so nothing fills up."""
        cross_sections = two_group()
        kinetics = MultigroupKinetics(
            cross_sections, U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e13)
        operators = cross_sections.evaluate({})
        data = U235_THERMAL_6GROUP
        expected = (
            data.fractions
            * BETA
            * operators.fission_source(kinetics.flux)
            / data.decay_constants
        )
        assert kinetics.precursors == pytest.approx(expected)

    def test_zero_flux_stays_zero(self) -> None:
        """A shut-down model with no source does not spontaneously start."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(0.0)
        twin = Twin().add(kinetics)
        for _ in range(100):
            twin.step({"dt": 0.1})
        assert kinetics.flux == pytest.approx([0.0, 0.0])
        assert kinetics.precursors == pytest.approx(np.zeros(6))

    @pytest.mark.parametrize("groups", ALL_GROUP_COUNTS)
    def test_the_flux_stays_positive_through_a_transient(self, groups) -> None:
        """The Metzler structure, which is what implicit Euler relies on."""
        kinetics = MultigroupKinetics(
            random_set(groups, 0.97, 101 + groups),
            U235_THERMAL_6GROUP,
            beta_eff=BETA,
        ).initialise(1.0e13)
        twin = Twin().add(kinetics)
        for _ in range(400):
            twin.step({"dt": 0.25})
            assert np.all(kinetics.flux > 0.0)
            assert np.all(kinetics.precursors > 0.0)


class TestStepGuard:
    """The a priori check on ``step * omega``, and why it has to be a priori."""

    @staticmethod
    def _supercritical(k_target=1.1, **kwargs):
        """A set well past prompt critical, with the physics guard off."""
        kwargs.setdefault("guard_prompt_critical", False)
        return MultigroupKinetics(
            one_group(k_target), U235_THERMAL_6GROUP, beta_eff=BETA, **kwargs
        ).initialise(1.0)

    def test_a_step_past_the_singularity_is_refused(self) -> None:
        """dt * omega >= 1 raises rather than returning a number."""
        kinetics = self._supercritical()
        with pytest.raises(StepTooLargeError) as info:
            Twin().add(kinetics).step({"dt": 1.0e-3})
        error = info.value
        assert error.growth_rate == pytest.approx(1702.69, rel=1e-3)
        assert error.step * error.growth_rate >= 1.0
        assert error.substeps_needed >= 2

    def test_a_step_inside_the_limit_is_allowed(self) -> None:
        """Just under 1/omega = 5.87e-4 s is fine."""
        kinetics = self._supercritical()
        Twin().add(kinetics).step({"dt": 5.0e-4})
        assert kinetics.flux[0] > 1.0

    def test_the_suggested_substeps_actually_work(self) -> None:
        """An error that tells you what to do has to be right about it."""
        kinetics = self._supercritical()
        with pytest.raises(StepTooLargeError) as info:
            Twin().add(kinetics).step({"dt": 1.0e-3})
        fixed = self._supercritical(substeps=info.value.substeps_needed)
        Twin().add(fixed).step({"dt": 1.0e-3})
        assert fixed.flux[0] > 0.0

    def test_substeps_are_what_the_limit_is_measured_against(self) -> None:
        """The check is on the substep, not the whole step."""
        coarse = self._supercritical(substeps=1)
        with pytest.raises(StepTooLargeError):
            Twin().add(coarse).step({"dt": 1.0e-3})
        fine = self._supercritical(substeps=4)
        Twin().add(fine).step({"dt": 1.0e-3})
        assert fine.flux[0] > 0.0

    def test_a_subcritical_system_is_never_limited(self) -> None:
        """Negative omega imposes no constraint, so a huge step is fine."""
        kinetics = MultigroupKinetics(
            one_group(0.9), U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0)
        Twin().add(kinetics).step({"dt": 1.0e6})
        assert np.all(kinetics.flux >= 0.0)

    def test_the_limit_can_be_tightened_for_accuracy(self) -> None:
        """The default polices validity; a smaller limit polices accuracy."""
        kinetics = self._supercritical(step_limit=0.01)
        with pytest.raises(StepTooLargeError) as info:
            Twin().add(kinetics).step({"dt": 1.0e-5})
        assert info.value.substeps_needed > 1

    def test_the_answer_past_the_singularity_alternates_sign(self) -> None:
        """Why the guard cannot just check the sign of its own output.

        Past ``dt * omega = 1`` implicit Euler is not merely inaccurate. The
        step operator has passed through a singularity, so each step applies a
        negative factor: on an even number of steps the result comes back
        positive and plausible-looking, and on an odd number it is negative.
        Its magnitude is wrong by tens of orders of magnitude either way.

        This test asserts the broken behaviour deliberately, with the guard
        disabled, to pin the reason the guard runs *before* the solve.
        """
        wrong = {}
        for steps in (100, 101):
            kinetics = self._supercritical(step_limit=1.0e9)
            twin = Twin().add(kinetics)
            for _ in range(steps):
                twin.step({"dt": 1.0e-3})
            wrong[steps] = kinetics.flux[0]
        assert wrong[100] > 0.0
        assert wrong[101] < 0.0

        # The correct answer, reached by staying inside the limit, is
        # enormously larger than the plausible-looking positive one.
        right = self._supercritical(substeps=100)
        twin = Twin().add(right)
        for _ in range(100):
            twin.step({"dt": 1.0e-3})
        assert right.flux[0] > 0.0
        assert right.flux[0] > 1.0e3 * abs(wrong[100])

    @pytest.mark.parametrize("step_limit", [0.0, -1.0])
    def test_a_non_positive_limit_is_rejected(self, step_limit) -> None:
        """It multiplies a growth rate, so zero disables nothing usefully."""
        with pytest.raises(ValueError, match="step_limit must be > 0"):
            MultigroupKinetics(
                one_group(1.0), U235_THERMAL_6GROUP, beta_eff=BETA,
                step_limit=step_limit,
            )


class TestPromptCritical:
    """The physics guard, at ``k (1 - beta) = 1``."""

    def test_the_threshold_is_one_over_one_minus_beta(self) -> None:
        """k(1-beta) = 1 rearranges to k = 1/(1-beta), the same as rho = beta."""
        threshold = 1.0 / (1.0 - BETA)
        below = MultigroupKinetics(
            one_group(threshold * (1.0 - 1e-6)),
            U235_THERMAL_6GROUP, beta_eff=BETA, substeps=200,
        ).initialise(1.0)
        Twin().add(below).step({"dt": 1.0e-3})

        above = MultigroupKinetics(
            one_group(threshold * (1.0 + 1e-6)),
            U235_THERMAL_6GROUP, beta_eff=BETA, substeps=200,
        ).initialise(1.0)
        with pytest.raises(PromptCriticalError):
            Twin().add(above).step({"dt": 1.0e-3})

    def test_the_error_reports_the_reactivity(self) -> None:
        """Converted to Δk/k, matching the point-kinetics convention."""
        k_target = 1.02
        kinetics = MultigroupKinetics(
            one_group(k_target), U235_THERMAL_6GROUP, beta_eff=BETA,
            substeps=2000,
        ).initialise(1.0)
        with pytest.raises(PromptCriticalError) as info:
            Twin().add(kinetics).step({"dt": 1.0e-4})
        assert info.value.reactivity == pytest.approx(
            (k_target - 1.0) / k_target, rel=1e-9
        )
        assert info.value.beta_eff == pytest.approx(BETA)

    def test_the_guard_can_be_turned_off(self) -> None:
        """For a model that means to go there."""
        kinetics = MultigroupKinetics(
            one_group(1.02), U235_THERMAL_6GROUP, beta_eff=BETA,
            substeps=2000, guard_prompt_critical=False,
        ).initialise(1.0)
        Twin().add(kinetics).step({"dt": 1.0e-4})
        assert kinetics.flux[0] > 1.0

    def test_a_sweep_may_overshoot_without_aborting(self) -> None:
        """Checked on commit, so an iteration can pass through the limit.

        The buckling here is driven by a key that starts prompt supercritical
        and settles below it, which is exactly the case that must not abort.
        """
        cross_sections = MultigroupCrossSections(
            groups=1,
            total=[ONE_SIG_A + ONE_SIG_IN],
            scatter=[[ONE_SIG_IN]],
            nu_fission=[ONE_LOSS * 1.02],
            chi=[1.0],
            diffusion=[ONE_D],
            buckling=Function(
                lambda ctx: ctx["squeeze"], depends_on={"squeeze"}
            ),
            velocities=[ONE_V],
            kappa_fission=[JOULES_PER_NEUTRON * ONE_LOSS * 1.02],
        )
        kinetics = MultigroupKinetics(
            cross_sections, U235_THERMAL_6GROUP, beta_eff=BETA, substeps=4000
        )
        # A large buckling brings k back under the prompt limit.
        operators = cross_sections.evaluate({"squeeze": 0.02})
        assert operators.solve()[0] * (1.0 - BETA) < 1.0
        kinetics.initialise(1.0, {"squeeze": 0.02})
        Twin().add(kinetics).step({"dt": 1.0e-4, "squeeze": 0.02})
        assert kinetics.flux[0] > 0.0


class TestCrossSectionValidation:
    """Bad data is rejected where it is written, not where it goes wrong."""

    @pytest.mark.parametrize(
        "overrides,match",
        [
            ({"total": [0.53]}, "total must be 2 values"),
            ({"nu_fission": [0.005, 0.15, 0.2]}, "nu_fission must be 2 values"),
            ({"chi": [1.0]}, "chi must be 2 values"),
            ({"scatter": [[0.5, 0.0]]}, "scatter must be 2 x 2"),
            ({"scatter": [0.5, 0.0]}, "scatter must be 2 x 2"),
            ({"total": [-0.1, 1.2]}, "every entry of total must be >= 0"),
            ({"nu_fission": [-0.1, 0.15]}, "every entry of nu_fission"),
            ({"chi": [-1.0, 2.0]}, "every entry of chi"),
            ({"diffusion": [-1.4, 0.4]}, "every entry of diffusion"),
            ({"chi": [0.0, 0.0]}, "chi sums to"),
            ({"velocities": [0.0, 2.2e5]}, "neutron speed must be > 0"),
            ({"velocities": [1.0e7]}, "velocities must be 2 values"),
        ],
    )
    def test_bad_constants_rejected(self, overrides, match) -> None:
        """Each with a message naming the offending quantity."""
        with pytest.raises(ValueError, match=match):
            two_group(**overrides).evaluate({})

    def test_out_scatter_exceeding_the_total_is_rejected(self) -> None:
        """That is negative absorption, which breaks the loss operator."""
        with pytest.raises(ValueError, match="absorption \\+ leakage must be"):
            two_group(total=[0.40, 1.20]).evaluate({})

    def test_the_message_names_the_offending_groups(self) -> None:
        """So a seventy-group set does not have to be read by eye."""
        with pytest.raises(ValueError) as info:
            two_group(total=[0.40, 1.20], buckling=0.0).evaluate({})
        assert "group(s) [0]" in str(info.value)

    def test_a_named_set_says_so(self) -> None:
        """The name reaches the error, not just the repr."""
        with pytest.raises(ValueError, match="core mid-burnup"):
            two_group(total=[-1.0, 1.2], name="core mid-burnup").evaluate({})

    @pytest.mark.parametrize("groups", [0, -1])
    def test_a_non_positive_group_count_is_rejected(self, groups) -> None:
        """There is no zero-group balance."""
        with pytest.raises(ValueError, match="at least one group"):
            MultigroupCrossSections(groups=groups, **TWO_GROUP)

    def test_chi_is_renormalised(self) -> None:
        """Relative values are accepted, so the magnitude cannot mislead."""
        plain = two_group(chi=[1.0, 0.0]).evaluate({})
        scaled = two_group(chi=[7.0, 0.0]).evaluate({})
        assert plain.solve()[0] == pytest.approx(scaled.solve()[0])
        assert scaled.chi.sum() == pytest.approx(1.0)

    def test_in_group_scattering_cancels(self) -> None:
        """Including it on the diagonal changes nothing, as documented."""
        without = MultigroupCrossSections(
            groups=1, total=[ONE_SIG_A], scatter=[[0.0]],
            nu_fission=[0.09], chi=[1.0], diffusion=[ONE_D], buckling=ONE_B2,
        ).evaluate({})
        with_in_group = MultigroupCrossSections(
            groups=1, total=[ONE_SIG_A + 0.4], scatter=[[0.4]],
            nu_fission=[0.09], chi=[1.0], diffusion=[ONE_D], buckling=ONE_B2,
        ).evaluate({})
        assert without.solve()[0] == pytest.approx(with_in_group.solve()[0])
        assert without.loss == pytest.approx(with_in_group.loss)


class TestStateDependentParameters:
    """The whole reason these are Parameters and not arrays."""

    def test_constants_declare_nothing(self) -> None:
        """A wholly constant set adds no requirements."""
        assert two_group().depends_on == frozenset()

    def test_declared_keys_reach_requires(self) -> None:
        """Through the cross sections, into the component, to the resolver."""
        cross_sections = two_group(
            total=Function(lambda ctx: np.array([0.53, 1.20]),
                           depends_on={"fuel_temp"}),
            buckling=Interpolated("rod_position", [0.0, 1.0], [1e-3, 6e-3]),
        )
        assert cross_sections.depends_on == frozenset(
            {"fuel_temp", "rod_position"}
        )
        balance = MultigroupBalance(cross_sections)
        assert balance.requires == {"fuel_temp", "rod_position"}
        kinetics = MultigroupKinetics(
            cross_sections, U235_THERMAL_6GROUP,
            beta_eff=Function(lambda ctx: 0.0070, depends_on={"burnup"}),
        )
        assert kinetics.requires == {
            "dt", "fuel_temp", "rod_position", "burnup"
        }

    def test_a_missing_key_names_the_cross_sections(self) -> None:
        """Rather than surfacing from inside a parameter."""
        cross_sections = two_group(
            buckling=Interpolated("rod_position", [0.0, 1.0], [1e-3, 6e-3])
        )
        with pytest.raises(KeyError, match="rod_position"):
            cross_sections.evaluate({})

    def test_a_scattering_matrix_can_be_tabulated(self) -> None:
        """The matrix-valued parameter this work added, doing its job.

        A down-scatter cross section that falls with burnup, tabulated as a
        2 x 2 matrix per point.
        """
        cross_sections = two_group(
            scatter=Interpolated(
                "burnup",
                [0.0, 30.0],
                [[[0.50, 0.00], [0.02, 1.10]],
                 [[0.50, 0.00], [0.01, 1.10]]],
            )
        )
        assert cross_sections.depends_on == frozenset({"burnup"})
        fresh = cross_sections.evaluate({"burnup": 0.0})
        spent = cross_sections.evaluate({"burnup": 30.0})
        midway = cross_sections.evaluate({"burnup": 15.0})
        assert fresh.loss[1, 0] == pytest.approx(-0.02)
        assert spent.loss[1, 0] == pytest.approx(-0.01)
        assert midway.loss[1, 0] == pytest.approx(-0.015)
        # Less down-scatter starves the thermal group, so k falls.
        assert spent.solve()[0] < fresh.solve()[0]

    def test_the_cross_sections_are_re_read_every_evaluation(self) -> None:
        """A stale operator would silently freeze the feedback."""
        cross_sections = two_group(
            buckling=Function(lambda ctx: ctx["squeeze"],
                              depends_on={"squeeze"})
        )
        loose, _ = cross_sections.evaluate({"squeeze": 1.0e-3}).solve()
        tight, _ = cross_sections.evaluate({"squeeze": 8.0e-3}).solve()
        assert tight < loose

    def test_beta_eff_may_depend_on_the_state(self) -> None:
        """It genuinely moves with burnup as plutonium builds in.

        Observed through the transient rather than by reading the parameter
        back: a smaller delayed fraction means less of the fission source is
        held back, so the same reactivity drives the flux up faster.
        """
        results = {}
        for burnup in (0.0, 30.0):
            kinetics = MultigroupKinetics(
                one_group(1.0006),
                U235_THERMAL_6GROUP,
                beta_eff=Interpolated(
                    "burnup", [0.0, 30.0], [0.0070, 0.0050]
                ),
            ).initialise(1.0, {"burnup": burnup})
            assert kinetics.requires == {"dt", "burnup"}
            twin = Twin().add(kinetics)
            for _ in range(200):
                twin.step({"dt": 0.05, "burnup": burnup})
            results[burnup] = kinetics.flux[0]
        assert results[30.0] > results[0.0]

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"beta_eff": 0.0}, "beta_eff must be between 0 and 1"),
            ({"beta_eff": 1.0}, "beta_eff must be between 0 and 1"),
            ({"beta_eff": -0.1}, "beta_eff must be between 0 and 1"),
            ({"beta_eff": BETA, "fractions": [1.0] * 6 + [1.0]},
             "fractions must be 6 values"),
            ({"beta_eff": BETA, "decay_constants": [0.0] * 6},
             "every entry of decay_constants must be > 0"),
        ],
    )
    def test_unphysical_delayed_parameters_rejected(self, kwargs, match) -> None:
        """Checked on evaluation, since they may be state-dependent."""
        kinetics = MultigroupKinetics(
            one_group(1.0), U235_THERMAL_6GROUP, **kwargs
        )
        with pytest.raises(ValueError, match=match):
            kinetics.initialise(1.0)


class TestBalanceComponent:
    """The steady component's contract."""

    def test_publishes_k_and_the_spectrum(self) -> None:
        """The two things an eigenvalue solve produces."""
        balance = MultigroupBalance(two_group())
        assert balance.provides == {"k_eff", "flux"}
        ctx = Twin().add(balance).step({})
        assert ctx["k_eff"] == pytest.approx(1.0359095611053672, rel=1e-12)
        assert ctx["flux"].sum() == pytest.approx(1.0)

    def test_reactivity_is_opt_in(self) -> None:
        """It is the bridge to PointKinetics, but it is not always wanted."""
        assert "rho" not in MultigroupBalance(two_group()).provides
        balance = MultigroupBalance(two_group(), reactivity_key="rho")
        ctx = Twin().add(balance).step({})
        assert ctx["rho"] == pytest.approx(
            (ctx["k_eff"] - 1.0) / ctx["k_eff"], rel=1e-14
        )

    def test_the_reactivity_feeds_point_kinetics(self) -> None:
        """The two components compose, which is the point of the key."""
        balance = MultigroupBalance(
            critical_two_group(1.001), reactivity_key="rho_total"
        )
        kinetics = PointKinetics(
            KineticsParameters(
                U235_THERMAL_6GROUP, beta_eff=BETA, generation_time=4.6e-5
            )
        ).initialise(power=1.0)
        twin = Twin().add(balance).add(kinetics)
        for _ in range(200):
            ctx = twin.step({"dt": 0.01})
        assert ctx["rho_total"] == pytest.approx(0.001 / 1.001, rel=1e-9)
        assert ctx["power"] > 1.0

    def test_a_non_multiplying_medium_has_no_reactivity(self) -> None:
        """(k-1)/k is undefined at k = 0, so it is refused rather than inf."""
        balance = MultigroupBalance(
            two_group(nu_fission=[0.0, 0.0]), reactivity_key="rho"
        )
        with pytest.raises(ValueError, match="does not multiply"):
            Twin().add(balance).step({})

    def test_the_normalisation_scales_the_flux(self) -> None:
        """A spectrum has no amplitude until something supplies one."""
        balance = MultigroupBalance(two_group(), normalisation=2.5e13)
        ctx = Twin().add(balance).step({})
        assert ctx["flux"].sum() == pytest.approx(2.5e13)

    def test_the_normalisation_may_depend_on_the_state(self) -> None:
        """So a power normalisation elsewhere can drive the amplitude."""
        balance = MultigroupBalance(
            two_group(),
            normalisation=Function(
                lambda ctx: ctx["power"] * 1.0e8, depends_on={"power"}
            ),
        )
        assert balance.requires == {"power"}
        ctx = Twin().add(balance).step({"power": 3.0})
        assert ctx["flux"].sum() == pytest.approx(3.0e8)

    def test_execute_is_repeatable(self) -> None:
        """Stateless, so this holds by construction -- and is asserted."""
        balance = MultigroupBalance(two_group())
        twin = Twin().add(balance)
        first = twin.step({})["flux"].copy()
        second = twin.step({})["flux"]
        assert first == pytest.approx(second)

    def test_keys_are_configurable(self) -> None:
        """Two cores in one twin need different key names."""
        balance = MultigroupBalance(
            two_group(), name="core_b", k_key="k_b", flux_key="phi_b"
        )
        assert balance.name == "core_b"
        assert balance.provides == {"k_b", "phi_b"}

    def test_repr_names_the_component(self) -> None:
        """Useful in a resolved plan."""
        assert "multigroup_balance" in repr(MultigroupBalance(two_group()))
        assert "groups=2" in repr(MultigroupBalance(two_group()))


class TestKineticsComponent:
    """The transient component's contract."""

    def test_declares_the_flux(self) -> None:
        """And nothing else, unless asked."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        )
        assert kinetics.provides == {"flux", "power"}
        assert kinetics.requires == {"dt"}

    def test_diagnostics_are_opt_in(self) -> None:
        """Precursors are state, not output; the fission rate is derived."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
            fission_source_key="fissions", precursor_key="precursors",
        ).initialise(1.0e13)
        assert kinetics.provides == {
            "flux", "power", "fissions", "precursors"
        }
        ctx = Twin().add(kinetics).step({"dt": 0.1})
        assert ctx["precursors"].size == 6
        operators = critical_two_group().evaluate({})
        assert ctx["fissions"] == pytest.approx(
            operators.fission_source(ctx["flux"]), rel=1e-12
        )

    def test_execute_is_repeatable(self) -> None:
        """The committed state must not move during a sweep."""
        kinetics = MultigroupKinetics(
            critical_two_group(1.0005), U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e13)
        committed = kinetics.state.copy()
        ctx = {"dt": 0.5}
        kinetics.execute(ctx)
        first = ctx["flux"].copy()
        kinetics.execute(ctx)
        assert ctx["flux"] == pytest.approx(first)
        assert kinetics.state == pytest.approx(committed)

    def test_finalize_commits(self) -> None:
        """And only finalize_step does."""
        kinetics = MultigroupKinetics(
            critical_two_group(1.0005), U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e13)
        before = kinetics.state.copy()
        kinetics.finalize_step({"dt": 0.5})
        assert not np.allclose(kinetics.state, before)

    def test_state_is_flux_then_precursors(self) -> None:
        """The documented ordering."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e13)
        assert kinetics.state.size == 8
        assert kinetics.state[:2] == pytest.approx(kinetics.flux)
        assert kinetics.state[2:] == pytest.approx(kinetics.precursors)

    def test_the_state_accessors_are_copies(self) -> None:
        """Handing out the live array would let a caller corrupt it."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e13)
        kinetics.flux[0] = 0.0
        kinetics.precursors[0] = 0.0
        kinetics.state[0] = 0.0
        assert kinetics.flux[0] > 0.0
        assert kinetics.precursors[0] > 0.0

    def test_set_state_replaces_and_chains(self) -> None:
        """For a restart."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        )
        returned = kinetics.set_state(np.arange(8, dtype=float))
        assert returned is kinetics
        assert kinetics.flux == pytest.approx([0.0, 1.0])

    def test_set_state_length_is_checked(self) -> None:
        """Naming both group counts, since either could be the mistake."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        )
        with pytest.raises(ValueError, match="2 energy groups and 6 precursor"):
            kinetics.set_state(np.zeros(7))

    def test_a_delayed_spectrum_can_be_supplied(self) -> None:
        """Per precursor group, or one shared across them."""
        shared = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
            delayed_spectrum=[1.0, 0.0],
        ).initialise(1.0e13)
        per_group = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
            delayed_spectrum=np.tile([1.0, 0.0], (6, 1)),
        ).initialise(1.0e13)
        for kinetics in (shared, per_group):
            Twin().add(kinetics).step({"dt": 0.1})
        assert shared.flux == pytest.approx(per_group.flux)

    def test_a_softer_delayed_spectrum_changes_the_answer(self) -> None:
        """Otherwise supplying one would be decorative."""
        prompt_like = MultigroupKinetics(
            critical_two_group(1.001), U235_THERMAL_6GROUP, beta_eff=BETA,
            delayed_spectrum=[1.0, 0.0],
        ).initialise(1.0e13)
        thermal = MultigroupKinetics(
            critical_two_group(1.001), U235_THERMAL_6GROUP, beta_eff=BETA,
            delayed_spectrum=[0.0, 1.0],
        ).initialise(1.0e13)
        for kinetics in (prompt_like, thermal):
            twin = Twin().add(kinetics)
            for _ in range(100):
                twin.step({"dt": 0.1})
        assert not np.allclose(prompt_like.flux, thermal.flux)

    @pytest.mark.parametrize(
        "spectrum,match",
        [
            ([1.0, 0.0, 0.0], "delayed_spectrum must be 2 values or 6 x 2"),
            ([[1.0, 0.0]] * 5, "delayed_spectrum must be 2 values or 6 x 2"),
            ([[-1.0, 2.0]] * 6, "every entry of delayed_spectrum"),
            ([[0.0, 0.0]] * 6, "must put neutrons somewhere"),
        ],
    )
    def test_a_bad_delayed_spectrum_is_rejected(self, spectrum, match) -> None:
        """Shape and physics both."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
            delayed_spectrum=spectrum,
        )
        with pytest.raises(ValueError, match=match):
            kinetics.initialise(1.0e13)

    def test_a_source_holds_flux_up_in_a_subcritical_core(self) -> None:
        """The startup case, from a cold zero flux."""
        kinetics = MultigroupKinetics(
            one_group(0.9), U235_THERMAL_6GROUP, beta_eff=BETA, source=1.0e6,
        ).initialise(0.0)
        twin = Twin().add(kinetics)
        for _ in range(2000):
            twin.step({"dt": 0.5})
        expected = kinetics.state.copy()
        settled = MultigroupKinetics(
            one_group(0.9), U235_THERMAL_6GROUP, beta_eff=BETA, source=1.0e6,
        ).equilibrium()
        assert kinetics.flux == pytest.approx(settled.flux, rel=1e-6)
        assert expected[0] > 0.0

    def test_velocities_are_required_for_a_transient(self) -> None:
        """A steady set is not enough, and the message says what to add."""
        with pytest.raises(ValueError, match="needs neutron speeds"):
            MultigroupKinetics(
                MultigroupCrossSections(
                    groups=1, total=[0.48], scatter=[[0.4]],
                    nu_fission=[0.08], chi=[1.0],
                ),
                U235_THERMAL_6GROUP,
                beta_eff=BETA,
            )

    @pytest.mark.parametrize("substeps", [0, -1])
    def test_substeps_must_be_positive(self, substeps) -> None:
        """Zero substeps would advance nothing."""
        with pytest.raises(ValueError, match="substeps must be >= 1"):
            MultigroupKinetics(
                critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
                substeps=substeps,
            )

    @pytest.mark.parametrize("dt", [0.0, -1.0])
    def test_non_positive_dt_rejected(self, dt) -> None:
        """Naming the component and the key, since either may be wrong."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e13)
        with pytest.raises(ValueError, match="dt must be > 0"):
            Twin().add(kinetics).step({"dt": dt})

    def test_a_negative_initial_flux_is_rejected(self) -> None:
        """There is no such state."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
        )
        with pytest.raises(ValueError, match="total_flux must be >= 0"):
            kinetics.initialise(-1.0)

    def test_keys_are_configurable(self) -> None:
        """As everywhere else."""
        kinetics = MultigroupKinetics(
            critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
            name="core_b", dt_key="step", flux_key="phi_b",
            power_key="p_b",
        )
        assert kinetics.name == "core_b"
        assert kinetics.requires == {"step"}
        assert kinetics.provides == {"phi_b", "p_b"}

    def test_repr_names_both_group_counts(self) -> None:
        """The two numbers that matter for reading a failure."""
        text = repr(
            MultigroupKinetics(
                critical_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA
            )
        )
        assert "groups=2" in text
        assert "precursors=6" in text

    def test_the_cross_section_repr_is_informative(self) -> None:
        """Including what it reads."""
        text = repr(
            two_group(
                buckling=Interpolated("rod_position", [0.0, 1.0], [1e-3, 6e-3])
            )
        )
        assert "groups=2" in text
        assert "rod_position" in text


class TestOperatorsDirectly:
    """The assembly layer, where the component cannot reach the guards."""

    def test_prompt_multiplication_is_k_times_one_minus_beta(self) -> None:
        """The quantity finalize_step tests against."""
        operators = two_group().evaluate({})
        k_eff, _ = operators.solve()
        assert operators.prompt_multiplication(BETA) == pytest.approx(
            k_eff * (1.0 - BETA), rel=1e-14
        )

    def test_a_power_without_an_energy_release_is_refused(self) -> None:
        """The components check at construction, but the layer stands alone."""
        operators = MultigroupCrossSections(
            groups=1, total=[0.48], scatter=[[0.4]], nu_fission=[0.08],
            chi=[1.0], diffusion=[ONE_D], buckling=ONE_B2,
        ).evaluate({})
        assert operators.kappa_fission is None
        with pytest.raises(ValueError, match="needs an energy release"):
            operators.power(np.array([1.0e13]))

    def test_a_generator_without_speeds_is_refused(self) -> None:
        """The component checks this at construction, but the layer stands alone."""
        operators = MultigroupCrossSections(
            groups=1, total=[0.48], scatter=[[0.4]], nu_fission=[0.08],
            chi=[1.0], diffusion=[ONE_D], buckling=ONE_B2,
        ).evaluate({})
        assert operators.velocities is None
        data = U235_THERMAL_6GROUP
        with pytest.raises(ValueError, match="needs neutron speeds"):
            operators.generator(
                beta_eff=BETA,
                fractions=data.fractions,
                decay_constants=data.decay_constants,
                delayed_spectrum=np.tile(operators.chi, (data.groups, 1)),
            )


class TestPower:
    """Power: a constraint on the steady solve, a result of the transient."""

    def test_the_balance_normalises_to_the_imposed_power(self) -> None:
        """Round trip: impose P, and the published flux releases exactly P."""
        cross_sections = two_group(volume=5.0e4)
        balance = MultigroupBalance(cross_sections, power_key="power")
        assert balance.requires == {"power"}
        ctx = Twin().add(balance).step({"power": 2.5e6})
        operators = cross_sections.evaluate({})
        assert operators.power(ctx["flux"]) == pytest.approx(2.5e6, rel=1e-12)

    def test_the_imposed_power_does_not_move_k(self) -> None:
        """Amplitude and eigenvalue are independent, which is the whole point."""
        balance = MultigroupBalance(two_group(), power_key="power")
        twin = Twin().add(balance)
        low = twin.step({"power": 1.0})
        k_low, shape_low = low["k_eff"], low["flux"] / low["flux"].sum()
        high = twin.step({"power": 1.0e9})
        assert high["k_eff"] == pytest.approx(k_low, rel=1e-14)
        assert high["flux"] / high["flux"].sum() == pytest.approx(shape_low)

    def test_doubling_the_power_doubles_the_flux(self) -> None:
        """Linear, since the operators do not depend on the amplitude."""
        balance = MultigroupBalance(two_group(), power_key="power")
        twin = Twin().add(balance)
        once = twin.step({"power": 1.0e6})["flux"].copy()
        twice = twin.step({"power": 2.0e6})["flux"]
        assert twice == pytest.approx(once * 2.0)

    def test_volume_scales_the_flux_needed_for_a_power(self) -> None:
        """A bigger core makes the same power at a lower flux."""
        small = MultigroupBalance(two_group(volume=1.0e4), power_key="power")
        large = MultigroupBalance(two_group(volume=1.0e5), power_key="power")
        thin = Twin().add(small).step({"power": 1.0e6})["flux"].sum()
        thick = Twin().add(large).step({"power": 1.0e6})["flux"].sum()
        assert thick == pytest.approx(thin / 10.0, rel=1e-12)

    def test_a_unit_volume_gives_a_power_density(self) -> None:
        """The documented default, stated rather than assumed."""
        operators = two_group().evaluate({})
        assert operators.volume == pytest.approx(1.0)
        flux = np.array([1.0e14, 2.0e13])
        assert operators.power(flux) == pytest.approx(
            float(operators.kappa_fission @ flux)
        )

    def test_the_power_constraint_may_come_from_another_component(self) -> None:
        """Which is what "constraint" means: something else supplies it."""
        balance = MultigroupBalance(
            two_group(volume=5.0e4), power_key="reactor_power"
        )
        twin = Twin().add(balance).set_initial("reactor_power", 7.5e5)
        ctx = twin.step({})
        operators = two_group(volume=5.0e4).evaluate({})
        assert operators.power(ctx["flux"]) == pytest.approx(7.5e5, rel=1e-12)

    def test_the_transient_publishes_power(self) -> None:
        """Part of the solution, so it comes out rather than going in."""
        cross_sections = critical_two_group(volume=5.0e4)
        kinetics = MultigroupKinetics(
            cross_sections, U235_THERMAL_6GROUP, beta_eff=BETA
        ).initialise(1.0e14)
        assert "power" in kinetics.provides
        assert "power" not in kinetics.requires
        ctx = Twin().add(kinetics).step({"dt": 0.1})
        operators = cross_sections.evaluate({})
        assert ctx["power"] == pytest.approx(
            operators.power(ctx["flux"]), rel=1e-12
        )

    def test_the_published_power_follows_the_transient(self) -> None:
        """It tracks the flux, rather than being pinned at its initial value."""
        kinetics = MultigroupKinetics(
            critical_two_group(1.0008, volume=5.0e4),
            U235_THERMAL_6GROUP,
            beta_eff=BETA,
        ).initialise(1.0e14)
        twin = Twin().add(kinetics)
        start = twin.step({"dt": 0.1})["power"]
        for _ in range(500):
            ctx = twin.step({"dt": 0.1})
        assert ctx["power"] > 2.0 * start

    def test_the_transient_power_drives_the_thermal_solver(self) -> None:
        """The composition the energy release exists for.

        FuelTemperature requires 'power', so before kappa_fission there was
        no way to connect the two without a hand-written adapter.
        """
        kinetics = MultigroupKinetics(
            critical_two_group(volume=5.0e4),
            U235_THERMAL_6GROUP,
            beta_eff=BETA,
        ).initialise(2.0e13)
        thermal = FuelTemperature(triga_pin()).initialise(1.0e5)
        twin = Twin().add(kinetics).add(thermal)
        for _ in range(20):
            ctx = twin.step({"dt": 0.5})
        assert ctx["power"] > 0.0
        assert ctx["fuel_temp"] > 293.15

    @pytest.mark.parametrize(
        "builder,match",
        [
            pytest.param(
                lambda xs: MultigroupBalance(xs, power_key="power"),
                "normalising to a power needs an energy release",
                id="balance",
            ),
            pytest.param(
                lambda xs: MultigroupKinetics(
                    xs, U235_THERMAL_6GROUP, beta_eff=BETA
                ),
                "reporting a power needs an energy release",
                id="kinetics",
            ),
        ],
    )
    def test_power_without_an_energy_release_is_refused(
        self, builder, match
    ) -> None:
        """At construction, naming the parameter to add."""
        bare = MultigroupCrossSections(
            groups=1, total=[ONE_SIG_A + ONE_SIG_IN], scatter=[[ONE_SIG_IN]],
            nu_fission=[ONE_LOSS], chi=[1.0], diffusion=[ONE_D],
            buckling=ONE_B2, velocities=[ONE_V],
        )
        with pytest.raises(ValueError, match=match):
            builder(bare)

    def test_a_set_without_an_energy_release_still_solves(self) -> None:
        """k and the spectrum need no energy release, so neither is forced."""
        bare = MultigroupCrossSections(
            groups=1, total=[ONE_SIG_A + ONE_SIG_IN], scatter=[[ONE_SIG_IN]],
            nu_fission=[ONE_LOSS], chi=[1.0], diffusion=[ONE_D],
            buckling=ONE_B2, velocities=[ONE_V],
        )
        ctx = Twin().add(MultigroupBalance(bare)).step({})
        assert ctx["k_eff"] == pytest.approx(1.0, abs=1e-12)
        kinetics = MultigroupKinetics(
            bare, U235_THERMAL_6GROUP, beta_eff=BETA, power_key=None
        ).initialise(1.0)
        assert kinetics.provides == {"flux"}
        Twin().add(kinetics).step({"dt": 0.1})

    def test_a_power_constraint_and_a_flux_level_conflict(self) -> None:
        """Two amplitude sources, so it is refused rather than one winning."""
        with pytest.raises(ValueError, match="not both"):
            MultigroupBalance(
                two_group(), power_key="power", normalisation=1.0e13
            )

    def test_none_beside_a_power_constraint_is_not_given(self) -> None:
        """So the balance a checkpoint writes back is accepted (#146)."""
        balance = MultigroupBalance(
            two_group(), power_key="power", normalisation=None
        )
        assert balance.normalisation is None
        assert balance.requires == {"power"}

    def test_a_power_constraint_dropped_later_leaves_a_total_of_one(
        self,
    ) -> None:
        """The normalisation it was not given is still a total of one."""
        balance = MultigroupBalance(two_group(), power_key="power")
        balance.power_key = None
        assert balance.requires == set()
        flux = Twin().add(balance).step({})["flux"]
        assert float(np.sum(flux)) == pytest.approx(1.0, rel=1e-12)

    def test_a_normalisation_beside_a_power_constraint_is_not_required(
        self,
    ) -> None:
        """One set after construction is never read, so its keys are not."""
        balance = MultigroupBalance(two_group(), power_key="power")
        balance.normalisation = Function(lambda ctx: ctx["x"], depends_on={"x"})
        assert balance.requires == {"power"}

    def test_none_without_a_power_constraint_is_a_total_of_one(self) -> None:
        """As when it is not given at all."""
        balance = MultigroupBalance(two_group(), normalisation=None)
        flux = Twin().add(balance).step({})["flux"]
        assert float(np.sum(flux)) == pytest.approx(1.0, rel=1e-12)

    def test_a_non_releasing_medium_cannot_be_held_at_power(self) -> None:
        """Dividing by a zero energy release, caught with an explanation."""
        operators = two_group(kappa_fission=[0.0, 0.0]).evaluate({})
        _, shape = operators.solve()
        with pytest.raises(ValueError, match="releases no energy"):
            operators.scale_to_power(shape, 1.0e6)

    def test_a_negative_energy_release_is_rejected(self) -> None:
        """Fission does not absorb energy."""
        with pytest.raises(ValueError, match="every entry of kappa_fission"):
            two_group(kappa_fission=[-1.0e-13, 1.0e-13]).evaluate({})

    @pytest.mark.parametrize("volume", [0.0, -1.0])
    def test_a_non_positive_volume_is_rejected(self, volume) -> None:
        """It divides a power, and a negative one has no meaning."""
        with pytest.raises(ValueError, match="volume must be > 0"):
            two_group(volume=volume).evaluate({})

    def test_the_energy_release_may_depend_on_the_state(self) -> None:
        """It tracks burnup as the fissile inventory shifts."""
        cross_sections = two_group(
            kappa_fission=Interpolated(
                "burnup", [0.0, 30.0],
                [[3.2e-16, 9.6e-15], [2.9e-16, 8.6e-15]],
            ),
            volume=5.0e4,
        )
        assert "burnup" in cross_sections.depends_on
        balance = MultigroupBalance(cross_sections, power_key="power")
        assert balance.requires == {"burnup", "power"}
        twin = Twin().add(balance)
        fresh = twin.step({"power": 1.0e6, "burnup": 0.0})["flux"].sum()
        spent = twin.step({"power": 1.0e6, "burnup": 30.0})["flux"].sum()
        # Less energy per fission means more flux for the same power.
        assert spent > fresh


class TestFixedSettings:
    """The state is sized from the cross sections and data once (#147)."""

    @staticmethod
    def _kinetics(**kwargs):
        """A critical two-group model, six precursor groups."""
        kwargs.setdefault("cross_sections", critical_two_group())
        kwargs.setdefault("data", U235_THERMAL_6GROUP)
        return MultigroupKinetics(beta_eff=BETA, **kwargs).initialise(1.0)

    def test_new_cross_sections_are_refused(self) -> None:
        """A one-group set would meet a two-group flux."""
        kinetics = self._kinetics()
        cross_sections = kinetics.cross_sections
        refused(kinetics, "cross_sections", one_group())
        assert kinetics.cross_sections is cross_sections
        fresh = self._kinetics()
        Twin().add(kinetics).step({"dt": 0.01})
        Twin().add(fresh).step({"dt": 0.01})
        np.testing.assert_array_equal(kinetics.flux, fresh.flux)

    def test_following_the_cross_sections_advice_sizes_the_flux(self) -> None:
        """Building with the advised argument gives the new set (rule 2)."""
        new = one_group()
        argument = refused(self._kinetics(), "cross_sections", new)
        kinetics = self._kinetics(**{argument: new})
        assert kinetics.cross_sections is new
        assert kinetics.flux.shape == (1,)

    def test_new_data_are_refused(self) -> None:
        """One-group data would meet six precursor groups."""
        kinetics = self._kinetics()
        refused(kinetics, "data", U235_THERMAL_6GROUP.collapse())
        assert kinetics.data is U235_THERMAL_6GROUP
        assert kinetics.precursors.shape == (6,)

    def test_following_the_data_advice_sizes_the_precursors(self) -> None:
        """Building with the advised argument gives the new data (rule 2)."""
        new = U235_THERMAL_6GROUP.collapse()
        argument = refused(self._kinetics(), "data", new)
        kinetics = self._kinetics(**{argument: new})
        assert kinetics.data is new
        assert kinetics.precursors.shape == (1,)
