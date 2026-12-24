"""Tests for the fuel-pin thermal solver."""

import copy
import math
import pickle
import re

import numpy as np
import pytest

from dt_tools import Component, Mapped, Twin
from dt_tools.components import (
    FuelPin,
    FuelTemperature,
    Gap,
    Layer,
    Material,
    SurfaceHTC,
    ThermalConvergenceError,
)
from dt_tools.components.thermal import (
    Function,
    Polynomial,
    Tabulated,
    as_property,
)
from dt_tools.components.thermal.component import _PIN_SETTINGS
from dt_tools.components.thermal.pin import _solve_tridiagonal
from tests.fixed import refused, refused_deletion

# The concrete element these golden values are tuned to.  Repository data,
# not library data -- see fixtures/triga.py.
from fixtures.triga import (
    triga_clad,
    triga_fuel,
    triga_pin,
    triga_surface_htc,
    triga_zirconium,
)


# --- Analytical reference cases --------------------------------------

R_OUTER, LENGTH, K, HTC, T_COOL, Q = 0.01, 1.0, 10.0, 1000.0, 300.0, 1.0e6
POWER = Q * math.pi * R_OUTER**2 * LENGTH


def uniform_material(conductivity=K, heat_capacity=2.0e6):
    """A material with no temperature dependence, for exact comparisons."""
    return Material("uniform", conductivity, heat_capacity)


def solid_pin(cells=20, **kwargs):
    """Solid heated cylinder with a convective surface."""
    settings = {
        "length": LENGTH,
        "coolant_temperature": T_COOL,
        "surface_htc": HTC,
    }
    settings.update(kwargs)
    return FuelPin(
        [Layer(uniform_material(), R_OUTER, cells, generates_heat=True)],
        **settings,
    )


def exact_solid(r):
    """T(r) = T_c + QR/(2h) + Q(R^2 - r^2)/(4k)."""
    return T_COOL + Q * R_OUTER / (2 * HTC) + Q * (R_OUTER**2 - r**2) / (4 * K)


class TestAnalyticalSolidCylinder:
    """Against the closed form for a uniformly heated cylinder."""

    def test_converges_at_second_order(self) -> None:
        """Halving the cell width must quarter the error."""
        errors = []
        for cells in (10, 20, 40, 80):
            pin = solid_pin(cells)
            profile = pin.solve(POWER)
            centres = (pin.r_in + pin.r_out) / 2
            errors.append(float(np.abs(profile - exact_solid(centres)).max()))

        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine == pytest.approx(4.0, rel=0.05)

    def test_centreline_and_surface_drops_match(self) -> None:
        """Both ends of the profile match the closed form on a fine mesh."""
        pin = solid_pin(200)
        profile = pin.solve(POWER)
        centres = (pin.r_in + pin.r_out) / 2
        assert profile[0] == pytest.approx(exact_solid(centres[0]), rel=1e-6)
        assert pin.wall_temperature(profile, POWER) == pytest.approx(
            exact_solid(R_OUTER), rel=1e-9
        )

    def test_wall_temperature_is_exact_at_any_mesh(self) -> None:
        """Recovered from the heat flow, so it does not depend on the mesh."""
        for cells in (2, 10, 100):
            pin = solid_pin(cells)
            wall = pin.wall_temperature(pin.solve(POWER), POWER)
            assert wall == pytest.approx(exact_solid(R_OUTER), rel=1e-9)

    def test_doubling_power_doubles_every_temperature_rise(self) -> None:
        """With constant properties the problem is linear."""
        pin = solid_pin(40)
        single = pin.solve(POWER) - T_COOL
        double = pin.solve(2 * POWER) - T_COOL
        assert double == pytest.approx(2 * single, rel=1e-9)

    def test_zero_power_sits_at_the_coolant_temperature(self) -> None:
        """With no source the whole pin is isothermal at the coolant."""
        pin = solid_pin(20)
        assert pin.solve(0.0) == pytest.approx(np.full(20, T_COOL))


class TestAnalyticalAnnulus:
    """Against the logarithmic profile through an unheated annulus."""

    def _pin(self, cells):
        inner, outer = 0.005, 0.010
        return FuelPin(
            [
                Layer(uniform_material(), inner, cells, generates_heat=True),
                Layer(uniform_material(), outer - inner, cells),
            ],
            length=LENGTH,
            coolant_temperature=T_COOL,
            surface_htc=HTC,
        ), inner, outer

    def test_unheated_annulus_is_logarithmic(self) -> None:
        """T(r) = T(r2) + P/(2 pi k L) ln(r2/r), to second order."""
        errors = []
        for cells in (10, 20, 40):
            pin, inner, outer = self._pin(cells)
            power = Q * math.pi * inner**2 * LENGTH
            profile = pin.solve(power)
            wall = pin.wall_temperature(profile, power)

            centres = (pin.r_in + pin.r_out) / 2
            in_annulus = centres > inner
            expected = wall + power / (2 * math.pi * K * LENGTH) * np.log(
                outer / centres[in_annulus]
            )
            errors.append(
                float(np.abs(profile[in_annulus] - expected).max())
            )

        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine == pytest.approx(4.0, rel=0.15)

    def test_no_source_means_no_gradient_without_power(self) -> None:
        """An unheated stack has nothing to drive a gradient."""
        pin, _, _ = self._pin(10)
        assert pin.solve(0.0) == pytest.approx(np.full(pin.cells, T_COOL))


class TestGap:
    """A gap must add exactly its own resistance."""

    def _stack(self, conductance=None):
        layers = [
            Layer(uniform_material(), 0.005, 20, generates_heat=True),
        ]
        if conductance is not None:
            layers.append(Gap(thickness=1e-9, conductance=conductance))
        layers.append(Layer(uniform_material(), 0.005, 20))
        return FuelPin(
            layers,
            length=LENGTH,
            coolant_temperature=T_COOL,
            surface_htc=HTC,
        )

    def test_gap_adds_the_expected_temperature_drop(self) -> None:
        """The extra drop is the heat flux divided by the conductance."""
        conductance = 2000.0
        power = Q * math.pi * 0.005**2 * LENGTH

        without = self._stack()
        with_gap = self._stack(conductance)
        cold = without.solve(power)
        hot = with_gap.solve(power)

        radius = 0.005
        flux = (power / 1) / (2 * math.pi * radius * LENGTH)
        expected = flux / conductance

        # Compare at the innermost cell: the whole profile shifts by the
        # drop the gap introduces.
        assert hot[0] - cold[0] == pytest.approx(expected, rel=1e-3)

    def test_a_very_conductive_gap_is_a_contact(self) -> None:
        """As the conductance grows the gap must vanish from the answer."""
        power = Q * math.pi * 0.005**2 * LENGTH
        contact = self._stack().solve(power)
        nearly = self._stack(1e12).solve(power)
        assert nearly == pytest.approx(contact, rel=1e-6)

    def test_gap_conserves_energy(self) -> None:
        """The mean gap radius is used so both sides carry the same heat."""
        power = Q * math.pi * 0.005**2 * LENGTH
        pin = self._stack(2000.0)
        profile = pin.solve(power)
        assert pin.surface_heat_flow(profile, power) == pytest.approx(
            power, rel=1e-9
        )


class TestEnergyBalance:
    """Steady state must remove exactly the heat it generates."""

    @pytest.mark.parametrize("power", [0.0, 1.0e3, 1.0e5, 5.0e5])
    def test_triga_pin_closes(self, power: float) -> None:
        """Surface heat flow equals the pin's share of the power."""
        pin = triga_pin()
        profile = pin.solve(power)
        assert pin.surface_heat_flow(profile, power) == pytest.approx(
            power / pin.pin_count, rel=1e-9, abs=1e-9
        )

    @pytest.mark.parametrize("cells", [1, 3, 10, 50])
    def test_closes_at_any_mesh_density(self, cells: int) -> None:
        """Conservation is a property of the assembly, not of resolution."""
        pin = triga_pin(cells=cells)
        profile = pin.solve(1.0e5)
        assert pin.surface_heat_flow(profile, 1.0e5) == pytest.approx(
            1.0e5 / pin.pin_count, rel=1e-8
        )

    def test_pin_count_divides_the_power(self) -> None:
        """A constant htc, since the default correlation reads total power."""
        one = triga_pin(pin_count=1, surface_htc=800.0).solve(1.0e5 / 114)
        many = triga_pin(pin_count=114, surface_htc=800.0).solve(1.0e5)
        assert one == pytest.approx(many, rel=1e-9)

    def test_the_htc_correlation_sees_total_power_not_pin_power(self) -> None:
        """So pin_count does not cancel with the default correlation."""
        one = triga_pin(pin_count=1).solve(1.0e5 / 114)
        many = triga_pin(pin_count=114).solve(1.0e5)
        assert one[0] != pytest.approx(many[0], rel=1e-6)


class TestTransient:
    """The time-dependent solve, and its relationship to the steady one."""

    def test_relaxes_to_the_steady_state(self) -> None:
        """Marching from cold must arrive at the steady solution."""
        pin = triga_pin()
        steady = pin.solve(1.0e5)
        profile = np.full(pin.cells, pin.coolant_temperature)
        for _ in range(4000):
            profile = pin.solve(1.0e5, profile, 0.5)
        assert profile == pytest.approx(steady, rel=1e-6)

    def test_steady_state_is_a_fixed_point(self) -> None:
        """Started at steady state, marching must not move."""
        pin = triga_pin()
        steady = pin.solve(1.0e5)
        profile = steady.copy()
        for _ in range(50):
            profile = pin.solve(1.0e5, profile, 10.0)
        assert profile == pytest.approx(steady, rel=1e-9)

    def test_cools_to_the_coolant_after_shutdown(self) -> None:
        """With the power removed the stored energy must all leave."""
        pin = triga_pin()
        profile = pin.solve(5.0e5)
        for _ in range(2000):
            profile = pin.solve(0.0, profile, 1.0)
        assert profile == pytest.approx(
            np.full(pin.cells, pin.coolant_temperature), abs=1e-6
        )

    def test_energy_balance_over_a_step(self) -> None:
        """Stored energy must change by the net heat that crossed."""
        pin = triga_pin()
        start = pin.solve(1.0e5)
        power, dt = 3.0e5, 0.01
        end = pin.solve(power, start, dt)

        gained = pin.stored_energy(end) - pin.stored_energy(start)
        removed = pin.surface_heat_flow(end, power) * dt
        supplied = power / pin.pin_count * dt
        assert gained == pytest.approx(supplied - removed, rel=2e-3)

    def test_energy_balance_improves_as_the_step_shrinks(self) -> None:
        """The residual is the capacitance linearisation, first order in dt."""
        pin = triga_pin()
        start = pin.solve(1.0e5)
        errors = []
        for dt in (0.4, 0.2, 0.1):
            end = pin.solve(3.0e5, start, dt)
            gained = pin.stored_energy(end) - pin.stored_energy(start)
            net = (
                3.0e5 / pin.pin_count - pin.surface_heat_flow(end, 3.0e5)
            ) * dt
            errors.append(abs(gained - net) / net)

        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine == pytest.approx(2.0, rel=0.25)

    def test_stored_energy_integrates_rather_than_samples(self) -> None:
        """rho_cp(T) * dT would overstate a rising heat capacity."""
        pin = triga_pin()
        profile = pin.solve(5.0e5)
        volume = 2.0 * np.pi * pin.length * pin.volume_factor
        sampled = float(
            (
                pin.heat_capacity(profile)
                * volume
                * (profile - pin.coolant_temperature)
            ).sum()
        )
        assert pin.stored_energy(profile) < sampled

    def test_a_larger_step_reaches_further(self) -> None:
        """A longer step moves further toward the new steady state."""
        pin = triga_pin()
        start = pin.solve(1.0e5)
        short = pin.solve(4.0e5, start, 0.1)
        long = pin.solve(4.0e5, start, 1.0)
        assert long[0] > short[0] > start[0]

    def test_step_refinement_converges(self) -> None:
        """Halving dt must halve the error: implicit Euler is first order."""
        pin = triga_pin()
        start = pin.solve(1.0e5)
        reference = start.copy()
        for _ in range(4096):
            reference = pin.solve(4.0e5, reference, 8.0 / 4096)

        errors = []
        for steps in (16, 32, 64):
            profile = start.copy()
            for _ in range(steps):
                profile = pin.solve(4.0e5, profile, 8.0 / steps)
            errors.append(float(np.abs(profile - reference).max()))

        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine == pytest.approx(2.0, rel=0.2)


class TestReductions:
    """Volume weighting, layer selection and derived quantities."""

    def test_average_is_volume_weighted(self) -> None:
        """An annulus holds more material outside than inside."""
        pin = solid_pin(2)
        profile = np.array([100.0, 200.0])
        plain = profile.mean()
        weights = pin.volume_factor
        weighted = (profile * weights).sum() / weights.sum()
        assert pin.average(profile) == pytest.approx(weighted)
        assert pin.average(profile) > plain

    def test_heated_only_selects_the_fuel(self) -> None:
        """The fuel is hotter than the pin as a whole."""
        pin = triga_pin()
        profile = pin.solve(1.0e5)
        fuel = pin.average(profile, heated_only=True)
        whole = pin.average(profile)
        assert fuel > whole  # the fuel is the hot part

    def test_average_by_layer_name(self) -> None:
        """Each layer averages over its own cells only."""
        pin = triga_pin()
        profile = pin.solve(1.0e5)
        assert (
            pin.average(profile, "ss_clad")
            < pin.average(profile, "uzrh_fuel")
        )
        assert (
            pin.average(profile, "zirconium")
            > pin.average(profile, "ss_clad")
        )

    def test_unknown_layer_lists_what_there_is(self) -> None:
        """A misspelt layer name reports the available ones."""
        pin = triga_pin()
        with pytest.raises(KeyError, match="uzrh_fuel"):
            pin.average(pin.solve(1.0e5), "graphite")

    def test_stored_energy_is_zero_at_the_coolant_temperature(self) -> None:
        """Energy is measured above the coolant, so a cold pin holds none."""
        pin = triga_pin()
        cold = np.full(pin.cells, pin.coolant_temperature)
        assert pin.stored_energy(cold) == pytest.approx(0.0)

    def test_stored_energy_rises_with_power(self) -> None:
        """A hotter pin stores more."""
        pin = triga_pin()
        assert pin.stored_energy(pin.solve(2.0e5)) > pin.stored_energy(
            pin.solve(1.0e5)
        )


class TestTridiagonalSolver:
    """The Thomas algorithm, against a dense factorisation."""

    def test_matches_a_dense_solve(self) -> None:
        """The Thomas algorithm must agree with a general factorisation."""
        rng = np.random.default_rng(0)
        for n in (1, 2, 5, 40):
            lower = np.concatenate([[0.0], -rng.uniform(0.1, 1.0, n - 1)])
            upper = np.concatenate([-rng.uniform(0.1, 1.0, n - 1), [0.0]])
            diag = rng.uniform(3.0, 4.0, n)  # diagonally dominant
            rhs = rng.normal(size=n)

            dense = np.diag(diag) + np.diag(lower[1:], -1) + np.diag(upper[:-1], 1)
            assert _solve_tridiagonal(lower, diag, upper, rhs) == pytest.approx(
                np.linalg.solve(dense, rhs)
            )

    def test_zero_pivot_is_reported(self) -> None:
        """A singular system raises rather than returning nonsense."""
        with pytest.raises(FloatingPointError, match="zero pivot in row 0"):
            _solve_tridiagonal(
                np.zeros(2), np.zeros(2), np.zeros(2), np.ones(2)
            )


class TestProperties:
    """Property specification and coercion."""

    def test_number_becomes_a_constant(self) -> None:
        """A scalar specification is temperature-independent."""
        prop = as_property(3.5)
        assert prop(np.array([100.0, 900.0])) == pytest.approx([3.5, 3.5])

    def test_sequence_becomes_a_polynomial_in_ascending_powers(self) -> None:
        """[1, 2, 3] means 1 + 2T + 3T**2."""
        prop = as_property([1.0, 2.0, 3.0])
        assert prop(np.array([2.0])) == pytest.approx([1 + 4 + 12])

    def test_callable_is_wrapped(self) -> None:
        """Any callable of temperature is accepted as-is."""
        prop = as_property(lambda t: 2.0 * t)
        assert prop(np.array([3.0])) == pytest.approx([6.0])

    def test_property_passes_through(self) -> None:
        """An existing Property is returned unchanged, not re-wrapped."""
        prop = Polynomial([1.0])
        assert as_property(prop) is prop

    def test_other_types_rejected(self) -> None:
        """Anything else is a specification error."""
        with pytest.raises(TypeError, match="expected a number"):
            as_property("hot")

    def test_empty_polynomial_rejected(self) -> None:
        """A polynomial with no coefficients has no value."""
        with pytest.raises(ValueError, match="at least one coefficient"):
            Polynomial([])

    def test_non_callable_function_rejected(self) -> None:
        """A Function must have something to call."""
        with pytest.raises(TypeError, match="must be callable"):
            Function(4)

    def test_constant_function_broadcasts(self) -> None:
        """A callable returning a scalar still fills the profile."""
        prop = Function(lambda t: 7.0)
        assert prop(np.array([1.0, 2.0, 3.0])) == pytest.approx([7.0] * 3)

    def test_tabulated_interpolates_and_holds_the_ends(self) -> None:
        """Linear inside the table, held outside it."""
        prop = Tabulated([300.0, 400.0], [10.0, 20.0])
        assert prop(np.array([350.0])) == pytest.approx([15.0])
        assert prop(np.array([100.0])) == pytest.approx([10.0])
        assert prop(np.array([9000.0])) == pytest.approx([20.0])

    @pytest.mark.parametrize(
        "temperatures,values,match",
        [
            ([], [], "at least one point"),
            ([1.0, 2.0], [1.0], "2 temperatures but 1 values"),
            ([2.0, 1.0], [1.0, 2.0], "strictly increasing"),
            ([1.0, 2.0], [1.0, -1.0], "must be > 0"),
        ],
    )
    def test_bad_tables_rejected(self, temperatures, values, match) -> None:
        """A table that cannot be interpolated is rejected at construction."""
        with pytest.raises(ValueError, match=match):
            Tabulated(temperatures, values)


class TestMaterial:
    """Material construction."""

    def test_specifications_are_normalised(self) -> None:
        """Shorthand forms become Property objects on construction."""
        material = Material("x", 10.0, [1.0, 2.0])
        assert material.conductivity(np.array([1.0])) == pytest.approx([10.0])
        assert material.heat_capacity(np.array([2.0])) == pytest.approx([5.0])

    def test_from_density_multiplies(self) -> None:
        """Volumetric capacity is density times specific heat."""
        material = Material.from_density("x", 10.0, density=2.0, specific_heat=3.0)
        assert material.heat_capacity(np.array([500.0])) == pytest.approx([6.0])

    def test_from_density_takes_a_temperature_dependent_cp(self) -> None:
        """The specific heat may itself vary with temperature."""
        material = Material.from_density(
            "x", 10.0, density=2.0, specific_heat=[0.0, 1.0]
        )
        assert material.heat_capacity(np.array([5.0])) == pytest.approx([10.0])

    def test_non_positive_density_rejected(self) -> None:
        """A material has to have mass."""
        with pytest.raises(ValueError, match="density must be > 0"):
            Material.from_density("x", 1.0, density=0.0, specific_heat=1.0)

    def test_invalid_property_names_the_material(self) -> None:
        """In a stack of four, which one failed is the useful part."""
        with pytest.raises(TypeError, match="'clad': conductivity is invalid"):
            Material("clad", "warm", 1.0)


class TestValidation:
    """A pin that could not be solved must be rejected at construction."""

    def test_empty_stack_rejected(self) -> None:
        """A pin with no layers has nothing to solve."""
        with pytest.raises(ValueError, match="at least one layer"):
            FuelPin([], length=1.0)

    def test_gap_only_stack_rejected(self) -> None:
        """Gaps store no energy, so a stack of them cannot conduct."""
        with pytest.raises(ValueError, match="at least one Layer"):
            FuelPin([Gap(1e-4, 1000.0)], length=1.0)

    def test_gap_cannot_bound_the_stack(self) -> None:
        """A contact resistance needs a solid on each side."""
        layer = Layer(uniform_material(), 0.01, 5)
        for stack in (
            [Gap(1e-4, 1000.0), layer],
            [layer, Gap(1e-4, 1000.0)],
        ):
            with pytest.raises(ValueError, match="must lie between two layers"):
                FuelPin(stack, length=1.0)

    def test_adjacent_gaps_rejected(self) -> None:
        """Two resistances in a row have no cell between them."""
        layer = Layer(uniform_material(), 0.01, 5)
        with pytest.raises(ValueError, match="two gaps cannot be adjacent"):
            FuelPin(
                [layer, Gap(1e-4, 1e3), Gap(1e-4, 1e3), layer], length=1.0
            )

    def test_wrong_stack_contents_rejected(self) -> None:
        """A stack holds Layer and Gap objects and nothing else."""
        with pytest.raises(TypeError, match="Layer and Gap"):
            FuelPin(["fuel"], length=1.0)

    @pytest.mark.parametrize("thickness", [0.0, -1.0])
    def test_non_positive_thickness_rejected(self, thickness: float) -> None:
        """Every region must occupy radial space."""
        with pytest.raises(ValueError, match="thickness must be > 0"):
            FuelPin([Layer(uniform_material(), thickness, 5)], length=1.0)

    def test_zero_cells_rejected(self) -> None:
        """A meshed layer needs at least one cell."""
        with pytest.raises(ValueError, match="cells must be >= 1"):
            FuelPin([Layer(uniform_material(), 0.01, 0)], length=1.0)

    def test_non_positive_gap_conductance_rejected(self) -> None:
        """A zero conductance is an infinite resistance, not a gap."""
        layer = Layer(uniform_material(), 0.01, 5)
        with pytest.raises(ValueError, match="gap conductance must be > 0"):
            FuelPin([layer, Gap(1e-4, 0.0), layer], length=1.0)

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"length": 0.0}, "length must be > 0"),
            ({"pin_count": 0}, "pin_count must be >= 1"),
            ({"atol": 0.0}, "atol must be > 0"),
            ({"rtol": -1.0}, "rtol must be >= 0"),
            ({"max_iterations": 0}, "max_iterations must be >= 1"),
            ({"surface_htc": 0.0}, "surface_htc must be > 0"),
        ],
    )
    def test_bad_settings_rejected(self, kwargs, match) -> None:
        """Each solver setting reports itself by name."""
        settings = {"length": 1.0}
        settings.update(kwargs)
        with pytest.raises(ValueError, match=match):
            FuelPin([Layer(uniform_material(), 0.01, 5)], **settings)

    def test_htc_callable_returning_zero_rejected(self) -> None:
        """A correlation returning zero is caught at solve time."""
        pin = solid_pin(5, surface_htc=lambda power: 0.0)
        with pytest.raises(ValueError, match="surface_htc returned"):
            pin.solve(POWER)


# A refused bool names what it was given as, says it is not a number, and
# ends with what to do (rule 3): give a number there instead.
NOT_A_NUMBER = re.compile(
    r"^(?P<what>.+) is (?P<value>\S+), a bool, not a number\. "
    r"(?P<fix>(?:Pass|Publish) .+ as a (?:whole )?number[^.]*\.)$"
)

# What each FuelPin setting is advised to be when given a bool: the unit it
# is read in, and a whole number where the pin rounds it.
PIN_ADVICE = {
    "length": "Pass the active length as a number, in m.",
    "coolant_temperature": (
        "Pass the bulk coolant temperature as a number, in K."
    ),
    "surface_htc": (
        "Pass the coefficient as a number, in W/m^2/K, or a callable of the "
        "total power."
    ),
    "pin_count": "Pass the number of pins as a whole number.",
    "atol": "Pass the absolute tolerance as a number, in K.",
    "rtol": "Pass the relative tolerance as a number.",
    "max_iterations": "Pass the sweep limit as a whole number.",
}

# What each argument of a FuelPin method is advised to be when given a bool.
# A surface_htc given to a method overrides the pin's own for that call, so
# it is a number, never a callable.
METHOD_ADVICE = {
    "power": "Pass the total power as a number, in W.",
    "dt": "Pass the step size as a number, in s.",
    "surface_htc": "Pass the coefficient as a number, in W/m^2/K.",
}

# A number each FuelPin method argument accepts, for following the advice.
METHOD_NUMBERS = {"power": 1.0e5, "dt": 1.0, "surface_htc": 800.0}

# Each FuelPin method that reads a number, with the argument a bool is given
# as.  "profile" stands for a solved profile, filled in by the test.
METHOD_CASES = [
    ("solve", {"power": None}, "power"),
    ("solve", {"power": 1.0e5, "previous": "profile", "dt": None}, "dt"),
    ("solve", {"power": 1.0e5, "surface_htc": None}, "surface_htc"),
    ("surface_heat_flow", {"temperature": "profile", "power": None},
     "power"),
    ("surface_heat_flow",
     {"temperature": "profile", "surface_htc": None}, "surface_htc"),
    ("wall_temperature", {"temperature": "profile", "power": None},
     "power"),
    ("wall_temperature",
     {"temperature": "profile", "surface_htc": None}, "surface_htc"),
    ("volumetric_source", {"power": None}, "power"),
]

# What each FuelTemperature context value is advised to be, as quantity
# and unit.
CONTEXT_ADVICE = {
    "power": ("the total power", "W"),
    "htc": ("the surface heat transfer coefficient", "W/m^2/K"),
    "dt": ("the step size", "s"),
    "pool": ("the bulk coolant temperature", "K"),
}

# A number each FuelPin setting accepts, for following the advice.
PIN_NUMBERS = {
    "length": 1.0,
    "coolant_temperature": 300.0,
    "surface_htc": 1000.0,
    "pin_count": 2,
    "atol": 1e-6,
    "rtol": 1e-10,
    "max_iterations": 50,
}


def not_a_number(error: pytest.ExceptionInfo) -> re.Match:
    """The parts of a refused bool's message, checked against its pattern."""
    match = NOT_A_NUMBER.match(str(error.value))
    assert match, str(error.value)
    return match


class TestBoolIsNotANumber:
    """``True`` and ``False`` are refused wherever a number is read (rule 4,
    #153)."""

    @pytest.mark.parametrize("argument", sorted(PIN_NUMBERS))
    def test_each_pin_setting_refuses_a_bool(self, argument: str) -> None:
        """Each setting is checked as it was given, not as float() reads it.

        Following the advice, a number in the same place builds.
        """
        settings = {"length": 1.0, argument: True}
        with pytest.raises(TypeError) as caught:
            FuelPin([Layer(uniform_material(), 0.01, 5)], **settings)
        match = not_a_number(caught)
        assert match["what"] == argument
        assert match["value"] == "True"
        assert match["fix"] == PIN_ADVICE[argument]

        settings[match["what"]] = PIN_NUMBERS[match["what"]]
        pin = FuelPin([Layer(uniform_material(), 0.01, 5)], **settings)
        assert getattr(pin, argument) == PIN_NUMBERS[argument]

    @pytest.mark.parametrize("value", [False, np.True_, np.False_])
    def test_a_pin_refuses_false_and_numpy_bools(self, value) -> None:
        """Not just ``True``: any bool, numpy's included."""
        with pytest.raises(TypeError) as caught:
            solid_pin(5, coolant_temperature=value)
        match = not_a_number(caught)
        assert match["what"] == "coolant_temperature"
        assert match["value"] == repr(value)

    @pytest.mark.parametrize("value", [True, np.False_])
    @pytest.mark.parametrize(
        "method,arguments,argument", METHOD_CASES,
        ids=[f"{case[0]}-{case[2]}" for case in METHOD_CASES],
    )
    def test_each_pin_method_refuses_a_bool(
        self, method: str, arguments: dict, argument: str, value
    ) -> None:
        """A power, a step size or a coefficient given to a pin's method is
        refused as a bool, as the same number given to its constructor is.

        Following the advice, a number in the same place is read.
        """
        pin = triga_pin()
        profile = pin.solve(1.0e5)
        given = {
            name: profile if given_value == "profile" else given_value
            for name, given_value in arguments.items()
        }
        given[argument] = value
        with pytest.raises(TypeError) as caught:
            getattr(pin, method)(**given)
        match = not_a_number(caught)
        assert match["what"] == argument
        assert match["value"] == repr(value)
        assert match["fix"] == METHOD_ADVICE[argument]

        given[match["what"]] = METHOD_NUMBERS[match["what"]]
        assert np.all(np.isfinite(getattr(pin, method)(**given)))

    def test_solve_refuses_a_bool_power_before_reading_it(self) -> None:
        """The power is checked as it was given, so a callable coefficient
        is never evaluated at a bool."""
        seen: list = []
        pin = triga_pin(surface_htc=lambda power: seen.append(power) or 800.0)
        with pytest.raises(TypeError) as caught:
            pin.solve(True)
        assert not_a_number(caught)["what"] == "power"
        assert not seen

    @pytest.mark.parametrize("value", [True, False, np.True_])
    def test_the_coolant_setter_refuses_a_bool(self, value) -> None:
        """A refused coolant leaves the pin as it was, and the advised
        number is then accepted."""
        pin = triga_pin()
        before = pin.solve(1.0e5)
        with pytest.raises(TypeError) as caught:
            pin.coolant_temperature = value
        match = not_a_number(caught)
        assert match["what"] == "coolant_temperature"
        assert match["fix"] == PIN_ADVICE["coolant_temperature"]
        assert pin.coolant_temperature == 293.15
        np.testing.assert_array_equal(pin.solve(1.0e5), before)

        setattr(pin, match["what"], 303.15)
        assert pin.coolant_temperature == 303.15

    @pytest.mark.parametrize("key", ["power", "htc", "dt", "pool"])
    def test_each_context_value_refuses_a_bool(self, key: str) -> None:
        """A flag in the context is not a power, a coefficient, a step or
        a coolant temperature, and is refused before the pin sees it.

        Following the advice, a number under the same key solves.
        """
        component = FuelTemperature(triga_pin(), htc_key="htc",
                                    coolant_key="pool")
        good = {"power": 1.0e5, "htc": 800.0, "dt": 1.0, "pool": 303.15}
        ctx = {**good, key: True}
        with pytest.raises(TypeError) as caught:
            component.execute(ctx)
        match = not_a_number(caught)
        assert match["what"] == f"the value under {key!r}"
        quantity, unit = CONTEXT_ADVICE[key]
        assert match["fix"] == (
            f"Publish {quantity} under {key!r} as a number, in {unit}."
        )
        assert component.pin.coolant_temperature == 293.15

        advised = re.search(r" under '(\w+)' ", match["fix"])
        assert advised, match["fix"]
        ctx[advised[1]] = good[advised[1]]
        component.execute(ctx)
        assert component.pin.coolant_temperature == 303.15
        assert "fuel_temp" in ctx

    @pytest.mark.parametrize("value", [False, np.True_])
    def test_a_component_refuses_false_and_numpy_bools(self, value) -> None:
        """Not just ``True``: any bool, numpy's included."""
        component = FuelTemperature(triga_pin(), steady_state=True)
        with pytest.raises(TypeError) as caught:
            component.execute({"power": value})
        match = not_a_number(caught)
        assert match["what"] == "the value under 'power'"
        assert match["value"] == repr(value)

    @pytest.mark.parametrize("value", [True, False, np.True_])
    def test_the_coefficient_component_refuses_a_bool(self, value) -> None:
        """A flag is not a core power to evaluate a correlation at.

        Following the advice, a number under the same key is evaluated.
        """
        component = SurfaceHTC(triga_surface_htc, power_key="core_power")
        ctx = {"core_power": value}
        with pytest.raises(TypeError) as caught:
            component.execute(ctx)
        match = not_a_number(caught)
        assert match["what"] == "the value under 'core_power'"
        assert match["fix"] == (
            "Publish the total core power under 'core_power' as a number, "
            "in W."
        )
        assert "surface_htc" not in ctx

        advised = re.search(r" under '(\w+)' ", match["fix"])
        assert advised, match["fix"]
        ctx[advised[1]] = 1.0e5
        component.execute(ctx)
        assert ctx["surface_htc"] == pytest.approx(triga_surface_htc(1.0e5))


class TestSolveArguments:
    """The steady/transient signature."""

    def test_previous_without_dt_rejected(self) -> None:
        """Half a transient specification is ambiguous, so it raises."""
        pin = solid_pin(5)
        with pytest.raises(ValueError, match="needs both previous and dt"):
            pin.solve(POWER, np.full(5, T_COOL))

    def test_dt_without_previous_rejected(self) -> None:
        """The same the other way round."""
        pin = solid_pin(5)
        with pytest.raises(ValueError, match="needs both previous and dt"):
            pin.solve(POWER, dt=1.0)

    @pytest.mark.parametrize("dt", [0.0, -1.0])
    def test_non_positive_dt_rejected(self, dt: float) -> None:
        """A step must advance time."""
        pin = solid_pin(5)
        with pytest.raises(ValueError, match="dt must be > 0"):
            pin.solve(POWER, np.full(5, T_COOL), dt)

    def test_mismatched_previous_rejected(self) -> None:
        """The old profile must match the mesh it came from."""
        pin = solid_pin(5)
        with pytest.raises(ValueError, match="previous has 3 entries"):
            pin.solve(POWER, np.full(3, T_COOL), 1.0)

    def test_mismatched_guess_rejected(self) -> None:
        """So must a starting guess."""
        pin = solid_pin(5)
        with pytest.raises(ValueError, match="guess has 3 entries"):
            pin.solve(POWER, guess=np.full(3, T_COOL))

    def test_guess_does_not_change_the_answer(self) -> None:
        """Only the iteration count should depend on the guess."""
        pin = triga_pin()
        cold = pin.solve(1.0e5, guess=np.full(pin.cells, 300.0))
        hot = pin.solve(1.0e5, guess=np.full(pin.cells, 900.0))
        assert cold == pytest.approx(hot, rel=1e-8)


class TestSurfaceCoefficient:
    """The film coefficient a pin is solved with.

    A pin standing for the whole core is heated by, and cooled according to,
    the same number.  One pin of an ensemble is not: it makes its own power,
    but it shares a coolant channel with every other element, so the film is
    set by the core total.
    """

    def test_an_explicit_coefficient_matches_the_correlation(self) -> None:
        """Passing what the pin would have derived changes nothing."""
        pin = triga_pin()
        assert pin.solve(1.0e5) == pytest.approx(
            pin.solve(1.0e5, surface_htc=triga_surface_htc(1.0e5)), rel=1e-12
        )

    def test_changes_the_answer_when_it_differs(self) -> None:
        """A pin cooled by the core's film runs cooler than one cooled by
        the film its own small power would raise."""
        pin = triga_pin(pin_count=1)
        alone = pin.solve(9.0e5 / 114)
        in_core = pin.solve(9.0e5 / 114, surface_htc=triga_surface_htc(9.0e5))
        assert in_core.max() < alone.max()

    def test_an_ensemble_member_matches_the_averaged_pin(self) -> None:
        """The identity that pins the split.

        Fed a flat power distribution, 114 single-pin solves at the core's
        film and one 114-pin solve are the same problem, and must agree to
        the last bit rather than approximately.
        """
        count, power = 114, 9.0e5
        shared = triga_pin().solve(power)
        member = triga_pin(pin_count=1).solve(
            power / count, surface_htc=triga_surface_htc(power)
        )
        assert member == pytest.approx(shared, rel=1e-12)

    def test_transient_member_matches_too(self) -> None:
        """Not just the steady state: the marched profiles agree as well."""
        count, power, dt = 114, 9.0e5, 0.5
        htc = triga_surface_htc(power)
        shared = triga_pin().solve(power)
        member = triga_pin(pin_count=1).solve(power / count, surface_htc=htc)
        for _ in range(5):
            shared = triga_pin().solve(power, shared, dt)
            member = triga_pin(pin_count=1).solve(
                power / count, member, dt, surface_htc=htc
            )
        assert member == pytest.approx(shared, rel=1e-12)

    def test_a_non_positive_coefficient_is_refused(self) -> None:
        """A film that is not a sink would run heat the wrong way."""
        with pytest.raises(ValueError, match="must be > 0"):
            triga_pin().solve(1.0e5, surface_htc=0.0)


class TestCoefficientReachesEveryCallSite:
    """Every method that touches the film must use the same one.

    These are regression tests: threading a *power* through the solve left
    ``wall_temperature`` and ``surface_heat_flow`` deriving their own film
    from the pin's own power, which silently broke the energy balance for an
    ensemble member by 46%.
    """

    def test_surface_heat_flow_closes_the_energy_balance(self) -> None:
        """At steady state the surface must carry the pin's whole share."""
        count, power = 114, 9.0e5
        htc = triga_surface_htc(power)
        pin = triga_pin(pin_count=1)
        profile = pin.solve(power / count, surface_htc=htc)

        assert pin.surface_heat_flow(profile, surface_htc=htc) == pytest.approx(
            power / count, rel=1e-9
        )

    def test_wall_temperature_matches_the_averaged_pin(self) -> None:
        """The same problem must give the same wall, not one 0.128 K off."""
        count, power = 114, 9.0e5
        htc = triga_surface_htc(power)
        shared = triga_pin()
        member = triga_pin(pin_count=1)

        t_shared = shared.solve(power)
        t_member = member.solve(power / count, surface_htc=htc)

        assert member.wall_temperature(
            t_member, surface_htc=htc
        ) == pytest.approx(shared.wall_temperature(t_shared, power), rel=1e-12)

    def test_the_component_publishes_a_matching_wall(self) -> None:
        """FuelTemperature must hand its coefficient to the wall as well."""
        count, power = 114, 9.0e5
        htc = triga_surface_htc(power)

        shared: dict = {"power": power}
        FuelTemperature(triga_pin(), steady_state=True).execute(shared)

        member: dict = {"pin_power": power / count, "surface_htc": htc}
        FuelTemperature(
            triga_pin(pin_count=1),
            power_key="pin_power",
            htc_key="surface_htc",
            steady_state=True,
        ).execute(member)

        assert member["clad_surface_temp"] == pytest.approx(
            shared["clad_surface_temp"], rel=1e-12
        )


class TestSurfaceHTCComponent:
    """The coefficient as a context key of its own."""

    def test_publishes_the_correlation(self) -> None:
        """It evaluates at the core power and writes the coefficient."""
        component = SurfaceHTC(triga_surface_htc)
        ctx: dict = {"power": 9.0e5}
        component.execute(ctx)

        assert component.requires == {"power"}
        assert component.provides == {"surface_htc"}
        assert ctx["surface_htc"] == pytest.approx(triga_surface_htc(9.0e5))

    def test_keys_are_configurable(self) -> None:
        """Two coolant channels can coexist under different keys."""
        component = SurfaceHTC(
            triga_surface_htc, power_key="core_power", htc_key="bypass_htc"
        )
        ctx: dict = {"core_power": 1.0e5}
        component.execute(ctx)

        assert component.name == "bypass_htc"
        assert ctx["bypass_htc"] == pytest.approx(triga_surface_htc(1.0e5))

    def test_a_non_callable_correlation_is_refused(self) -> None:
        """A constant belongs on the pin, not in a component."""
        with pytest.raises(TypeError, match="must be callable"):
            SurfaceHTC(800.0)

    def test_a_non_positive_coefficient_is_refused(self) -> None:
        """A correlation walked out of its range must be caught here."""
        component = SurfaceHTC(lambda _power: -5.0)
        with pytest.raises(ValueError, match="must be > 0"):
            component.execute({"power": 1.0e5})


class TestSurfaceCoefficientComponent:
    """``htc_key`` on FuelTemperature."""

    def test_absent_key_leaves_requires_alone(self) -> None:
        """Without it the pin resolves its own, as it always has."""
        component = FuelTemperature(triga_pin())
        assert component.requires == {"power", "dt"}
        assert component.htc_key is None

    def test_declared_key_is_required(self) -> None:
        """It is read in execute, so it belongs in requires."""
        component = FuelTemperature(
            triga_pin(pin_count=1),
            power_key="pin_power",
            htc_key="surface_htc",
        )
        assert component.requires == {"pin_power", "surface_htc", "dt"}

    def test_the_cache_distinguishes_the_coefficient(self) -> None:
        """A sweep that changes only the coefficient must re-solve."""
        component = FuelTemperature(
            triga_pin(pin_count=1),
            power_key="pin_power",
            htc_key="surface_htc",
            steady_state=True,
        )
        first: dict = {"pin_power": 8.0e3, "surface_htc": 1437.0}
        second: dict = {"pin_power": 8.0e3, "surface_htc": 800.0}
        component.execute(first)
        component.execute(second)
        assert second["fuel_temp"] != first["fuel_temp"]

    def test_initialise_takes_the_coefficient(self) -> None:
        """Otherwise a member starts at the wrong temperature and the
        transient has to walk it back."""
        count, power = 114, 9.0e5
        shared = FuelTemperature(triga_pin()).initialise(power)
        member = FuelTemperature(
            triga_pin(pin_count=1),
            power_key="pin_power",
            htc_key="surface_htc",
        ).initialise(power / count, triga_surface_htc(power))
        assert member.profile == pytest.approx(shared.profile, rel=1e-12)


class TestEnsembleThroughTheContext:
    """The case the whole split exists for, wired up as a twin.

    ``SurfaceHTC`` publishes the film once; every member of the ensemble
    reads it straight from shared context, since only scattered keys vary.
    No member is handed a core power, and none derives its own film.
    """

    COUNT, CORE = 114, 9.0e5

    def _twin(self) -> Twin:
        count, core = self.COUNT, self.CORE

        class CorePower(Component):
            """A flat power distribution, so the identity is checkable."""

            name = "core_power"
            requires: set = set()
            provides = {"power", "pin_power"}

            def execute(self, ctx) -> None:
                ctx["power"] = core
                ctx["pin_power"] = tuple([core / count] * count)

        twin = Twin()
        twin.add(CorePower())
        twin.add(SurfaceHTC(triga_surface_htc))
        twin.add(FuelTemperature(triga_pin(), steady_state=True))
        twin.add(
            Mapped(
                lambda _index: FuelTemperature(
                    triga_pin(pin_count=1),
                    power_key="pin_power",
                    htc_key="surface_htc",
                    steady_state=True,
                ),
                count,
                scatter={"pin_power": "pin_power"},
                prefix="pin_",
            )
        )
        return twin

    def test_the_film_is_shared_not_scattered(self) -> None:
        """One coefficient reaches 114 members without being scattered."""
        ctx = self._twin().step({"dt": 0.1})
        assert ctx["surface_htc"] == pytest.approx(
            triga_surface_htc(self.CORE)
        )

    def test_a_flat_distribution_reproduces_the_averaged_pin(self) -> None:
        """Every member must land on the averaged pin, not near it."""
        ctx = self._twin().step({"dt": 0.1})
        temps = ctx["pin_fuel_temp"]

        assert len(temps) == self.COUNT
        assert max(temps) - min(temps) == pytest.approx(0.0, abs=1e-12)
        assert temps[0] == pytest.approx(ctx["fuel_temp"], rel=1e-12)

    def test_the_published_wall_matches_too(self) -> None:
        """The reduction that was wrong before this change."""
        ctx = self._twin().step({"dt": 0.1})
        assert ctx["pin_clad_surface_temp"][0] == pytest.approx(
            ctx["clad_surface_temp"], rel=1e-12
        )


class TestLiveCoolant:
    """A pool that warms is the sink the fuel sees, if asked for."""

    def test_coolant_key_is_required_and_moves_the_profile(self) -> None:
        """Ten kelvin on the pool is ten kelvin on the clad surface."""
        component = FuelTemperature(triga_pin(), steady_state=True,
                                    coolant_key="pool")
        assert "pool" in component.requires
        cold = {"power": 1.0e5, "pool": 293.15}
        warm = {"power": 1.0e5, "pool": 303.15}
        component.execute(cold)
        component.execute(warm)
        assert warm["clad_surface_temp"] - cold["clad_surface_temp"] == (
            pytest.approx(10.0, abs=0.05)
        )
        assert warm["fuel_temp"] > cold["fuel_temp"]

    def test_without_the_key_the_construction_value_holds(self) -> None:
        """The default is the pin's own coolant, and nothing is read."""
        component = FuelTemperature(triga_pin(), steady_state=True)
        assert "pool" not in component.requires
        ctx = {"power": 1.0e5}
        component.execute(ctx)
        assert component.pin.coolant_temperature == 293.15

    def test_a_change_to_the_pins_coolant_is_solved_again(self) -> None:
        """Without the key, the pin's own value is what the solve reads, so
        it is part of the cache's key."""
        component = FuelTemperature(triga_pin(), steady_state=True)
        cold: dict = {"power": 1.0e5}
        warm: dict = {"power": 1.0e5}
        component.execute(cold)
        component.pin.coolant_temperature += 20.0
        component.execute(warm)
        assert warm["fuel_temp"] > cold["fuel_temp"]


def counted(component: FuelTemperature) -> list:
    """The solves *component*'s pin runs from now on, one entry each."""
    calls: list = []
    solve = component.pin.solve

    def counting(*args, **kwargs):
        calls.append(None)
        return solve(*args, **kwargs)

    component.pin.solve = counting
    return calls


class TestLivePinSettings:
    """A pin setting changed between two sweeps of a step is solved again,
    and one left alone is not (#148)."""

    def test_the_key_holds_every_setting_a_checkpoint_keeps(self) -> None:
        """The pin's editable settings are the ones the solve reads, so a
        new one added to either list must join the other."""
        assert sorted(_PIN_SETTINGS) == sorted(FuelPin.configuration_attrs)

    @pytest.mark.parametrize("name, built, changed", [
        ("surface_htc", 1000.0, 2000.0),
        ("surface_htc", 1000.0, 500.0),
        ("pin_count", 1, 2),
        ("pin_count", 2, 1),
        ("atol", 1e-6, 1e-5),
        ("atol", 1e-6, 1e-7),
        ("rtol", 1e-10, 1e-9),
        ("rtol", 1e-10, 1e-11),
        ("max_iterations", 100, 200),
        ("max_iterations", 100, 50),
    ])
    def test_a_changed_setting_is_solved_again(self, name, built, changed) -> None:
        """Each way, since the key compares the new value with the old."""
        component = FuelTemperature(solid_pin(**{name: built}), steady_state=True)
        calls = counted(component)
        ctx: dict = {"power": POWER}
        component.execute(ctx)
        setattr(component.pin, name, changed)
        component.execute(ctx)
        assert len(calls) == 2

    @pytest.mark.parametrize("name, built, changed", [
        ("pin_count", 2.0, np.float64(2.0)),
        ("atol", np.zeros(1), np.zeros(1, dtype=np.int64)),
        ("atol", np.array([1e-6]), np.array([[1e-6]])),
    ], ids=["type", "dtype", "shape"])
    def test_the_same_bits_held_otherwise_are_solved_again(
        self, name, built, changed,
    ) -> None:
        """A new type, dtype or shape is a change, as the bits alone are
        not.  Each case changes that one and keeps the others."""
        component = FuelTemperature(solid_pin(), steady_state=True)
        setattr(component.pin, name, built)
        calls = counted(component)
        ctx: dict = {"power": POWER}
        component.execute(ctx)
        setattr(component.pin, name, changed)
        component.execute(ctx)
        assert len(calls) == 2

    def test_a_float_iteration_limit_is_refused_as_the_solve_refuses_it(
        self,
    ) -> None:
        """``range`` refuses 100.0, which a key comparing 100 as a number
        would answer with the stored solve."""
        component = FuelTemperature(solid_pin(), steady_state=True)
        ctx: dict = {"power": POWER}
        component.execute(ctx)
        component.pin.max_iterations = 100.0
        with pytest.raises(TypeError, match="integer"):
            component.execute(ctx)

    @pytest.mark.parametrize("name, changed", [
        ("surface_htc", 2000.0),
        ("pin_count", 2),
    ])
    def test_the_new_solve_is_the_one_built_with_it(self, name, changed) -> None:
        """Not the stored solve handed back."""
        component = FuelTemperature(solid_pin(), steady_state=True)
        component.execute({"power": POWER})
        setattr(component.pin, name, changed)
        edited: dict = {"power": POWER}
        component.execute(edited)
        fresh: dict = {"power": POWER}
        FuelTemperature(solid_pin(**{name: changed}),
                        steady_state=True).execute(fresh)
        assert edited["fuel_temp"] == pytest.approx(fresh["fuel_temp"],
                                                    rel=1e-12)

    @pytest.mark.parametrize("name", [
        "surface_htc", "pin_count", "atol", "rtol", "max_iterations",
    ])
    def test_a_setting_set_to_its_own_value_reuses(self, name) -> None:
        """Compared by value: a new object with the same bits is no change."""
        component = FuelTemperature(solid_pin(), steady_state=True)
        calls = counted(component)
        ctx: dict = {"power": POWER}
        component.execute(ctx)
        value = getattr(component.pin, name)
        setattr(component.pin, name, type(value)(str(value)))
        component.execute(ctx)
        assert len(calls) == 1

    def test_a_coefficient_switched_to_a_callable_and_back_is_solved_again(
        self,
    ) -> None:
        """Even to a callable returning the same number: a callable is
        keyed by identity, so it never matches a number."""
        component = FuelTemperature(solid_pin(), steady_state=True)
        calls = counted(component)
        ctx: dict = {"power": POWER}
        component.execute(ctx)
        component.pin.surface_htc = lambda _power: HTC
        component.execute(ctx)
        component.pin.surface_htc = HTC
        component.execute(ctx)
        assert len(calls) == 3

    def test_the_same_callable_coefficient_reuses(self) -> None:
        """Set again, it is still the object the solve was made with."""
        def correlation(_power):
            return HTC

        component = FuelTemperature(solid_pin(surface_htc=correlation),
                                    steady_state=True)
        calls = counted(component)
        ctx: dict = {"power": POWER}
        component.execute(ctx)
        component.pin.surface_htc = correlation
        component.execute(ctx)
        assert len(calls) == 1

    def test_an_equal_callable_coefficient_is_a_new_one(self) -> None:
        """Compared by identity: a correlation that says it equals the
        stored one may still return another coefficient."""

        class Film:
            """Equal to every other Film, whatever its coefficient."""

            def __init__(self, htc):
                self.htc = htc

            def __call__(self, _power):
                return self.htc

            def __eq__(self, other):
                return isinstance(other, Film)

            __hash__ = object.__hash__

        component = FuelTemperature(solid_pin(surface_htc=Film(HTC)),
                                    steady_state=True)
        first: dict = {"power": POWER}
        component.execute(first)
        component.pin.surface_htc = Film(2.0 * HTC)
        second: dict = {"power": POWER}
        component.execute(second)
        assert second["fuel_temp"] < first["fuel_temp"]

    def test_a_setting_with_no_plain_array_is_solved_every_time(self) -> None:
        """An int too large for any integer dtype is an object array, whose
        bytes are a pointer, so it is not keyed."""
        component = FuelTemperature(solid_pin(pin_count=10**20),
                                    steady_state=True)
        calls = counted(component)
        ctx: dict = {"power": POWER}
        component.execute(ctx)
        component.execute(ctx)
        assert len(calls) == 2

    def test_a_setting_numpy_refuses_is_solved_every_time(self) -> None:
        """Not keyed, and not refused either: the solve reads it as it
        likes."""

        class Halves:
            """A pin count of two that numpy cannot make an array of."""

            def __array__(self, *_args, **_kwargs):
                raise TypeError("no array for you")

            def __rtruediv__(self, other):
                return other / 2

        component = FuelTemperature(solid_pin(), steady_state=True)
        calls = counted(component)
        component.pin.pin_count = Halves()
        ctx: dict = {"power": POWER}
        for _ in range(2):
            component.execute(ctx)
        assert len(calls) == 2


class TestPropertyRangeGuards:
    """A correlation evaluated outside its range must be caught."""

    def test_negative_conductivity_is_reported(self) -> None:
        """The TRIGA fuel fit goes negative below about 75 K."""
        pin = triga_pin(coolant_temperature=10.0)
        with pytest.raises(ValueError, match="conductivity is .* W/m/K at"):
            pin.solve(0.0)

    def test_negative_heat_capacity_is_reported(self) -> None:
        """A capacity correlation out of range is caught too."""
        bad = Material("bad", 10.0, lambda t: t - 500.0)
        pin = FuelPin(
            [Layer(bad, 0.01, 5, generates_heat=True)],
            length=1.0,
            coolant_temperature=300.0,
        )
        with pytest.raises(ValueError, match="volumetric heat capacity is"):
            pin.solve(0.0, np.full(5, 300.0), 1.0)

    def test_non_convergence_reports_the_residual(self) -> None:
        """The error carries how far off it still was."""
        pin = triga_pin(max_iterations=1, atol=1e-30)
        with pytest.raises(ThermalConvergenceError) as info:
            pin.solve(5.0e5)
        assert info.value.iterations == 1
        assert info.value.residual > 0.0
        assert "after 1 sweeps" in str(info.value)

    def test_the_band_brackets_the_coolant(self) -> None:
        """Each layer's positive interval, found from its own correlations.

        The fuel fit has roots at 78 K and 1474 K and its heat capacity one
        at 175 K, so the band the properties are read on is 175 to 1473 K;
        the zirconium and clad fits are positive over the whole scan.
        """
        pin = triga_pin()
        bands = {
            (float(lo), float(hi))
            for lo, hi in zip(pin._band_lo, pin._band_hi)  # pylint: disable=protected-access
            if not np.isnan(lo)
        }
        assert bands == {(175.0, 1473.0), (1.0, 5999.0)}

    def test_a_trial_excursion_returns_rather_than_raising(self) -> None:
        """The power a coupled group actually handed the solver once.

        Committed at 252 kW and tracking, the group's next trial was
        -1.19e8 W.  A sweep must return something finite for the group to
        pull back from; only a committed profile is judged.
        """
        pin = triga_pin()
        previous = np.full(pin.cells, 273.15 + 77.5)
        profile = pin.solve(-1.189e8, previous, 0.1, strict=False)
        assert profile.shape == (pin.cells,)
        assert np.all(np.isfinite(profile))
        with pytest.raises(ValueError, match="conductivity is"):
            pin.solve(-1.189e8, previous, 0.1)

    def test_strict_refuses_a_converged_profile_outside_the_fit(self) -> None:
        """Reading properties at the band's edge does not widen the fit.

        At 20 kW per element the centreline sits inside the range and the
        solve is accepted; at 22.5 kW it converges to a centreline above
        the 1474 K root, which is not an answer, and strict says so.
        """
        pin = triga_pin(pin_count=1)
        inside = pin.solve(20.0e3)
        assert inside[0] < 1473.0
        with pytest.raises(ValueError, match="outside its valid range"):
            pin.solve(22.5e3)
        outside = pin.solve(22.5e3, strict=False)
        assert outside[0] > 1473.0

    def test_a_stalled_trial_returns_its_last_iterate(self) -> None:
        """Non-strict, an unconverged sweep hands back where it got to.

        Strict, the same call raises, which is what a commit does.
        """
        pin = triga_pin(max_iterations=1, atol=1e-30)
        profile = pin.solve(5.0e5, strict=False)
        assert profile.shape == (pin.cells,)
        assert np.all(np.isfinite(profile))
        with pytest.raises(ThermalConvergenceError):
            pin.solve(5.0e5)

    def test_fuel_temperature_judges_at_commit_not_in_a_sweep(self) -> None:
        """execute publishes whatever a trial gives; finalize_step refuses it.

        The same split PointKinetics makes for its step limit.
        """
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        garbage = {"power": -1.189e8, "dt": 0.1}
        component.execute(garbage)
        assert "fuel_temp" in garbage
        with pytest.raises(ValueError, match="conductivity is"):
            component.finalize_step(garbage)
        sane = {"power": 1.0e5, "dt": 0.1}
        component.execute(sane)
        component.finalize_step(sane)


class TestResistanceSplit:
    """Where the temperature drop sits, which the documentation claims.

    A prose claim about which resistance dominates is exactly the kind that
    drifts, so it is pinned here.  An earlier draft asserted the gap carried
    the largest drop -- true for an LWR pin, false for this one.
    """

    def _drops(self, power: float) -> dict[str, float]:
        """The four series resistances, as temperature drops in K."""
        pin = triga_pin()
        profile = pin.solve(power)
        wall = pin.wall_temperature(profile, power)
        fuel = np.flatnonzero(pin.heated)
        return {
            "fuel": profile[0] - profile[fuel[-1]],
            "gap": profile[fuel[-1]] - profile[fuel[-1] + 1],
            "clad": profile[fuel[-1] + 1] - wall,
            "film": wall - pin.coolant_temperature,
        }

    @pytest.mark.parametrize("power", [1.0e4, 1.0e5, 5.0e5, 1.0e6])
    def test_the_four_drops_account_for_the_whole_rise(self, power: float) -> None:
        """Nothing is unaccounted for, so the split is the whole budget."""
        pin = triga_pin()
        profile = pin.solve(power)
        total = profile[0] - pin.coolant_temperature
        assert sum(self._drops(power).values()) == pytest.approx(total, rel=1e-9)

    @pytest.mark.parametrize("power", [1.0e4, 1.0e5, 5.0e5, 1.0e6])
    def test_the_film_dominates_at_every_power(self, power: float) -> None:
        """Not the gap: this fuel conducts well behind a very thin gap."""
        drops = self._drops(power)
        assert max(drops, key=drops.get) == "film"

    @pytest.mark.parametrize("power", [1.0e4, 1.0e5, 5.0e5, 1.0e6])
    def test_the_ordering_is_film_fuel_gap_clad(self, power: float) -> None:
        """The exact ordering the module docstring states."""
        drops = self._drops(power)
        assert drops["film"] > drops["fuel"] > drops["gap"] > drops["clad"]

    def test_the_gap_is_the_worst_resistance_per_unit_thickness(self) -> None:
        """Which is the real reason it earns a contact conductance."""
        drops = self._drops(1.0e5)
        thickness = {
            "fuel": 0.018161 - 0.003175,
            "gap": 0.0182245 - 0.018161,
            "clad": 0.0187325 - 0.0182245,
        }
        per_mm = {
            name: drops[name] / (metres * 1e3)
            for name, metres in thickness.items()
        }
        assert max(per_mm, key=per_mm.get) == "gap"
        assert per_mm["gap"] > 50 * max(per_mm["fuel"], per_mm["clad"])

    def test_the_rise_is_not_proportional_to_power(self) -> None:
        """The other documented claim: a constant K/kW would be wrong."""
        pin = triga_pin()
        base = pin.average(pin.solve(1.0e5), heated_only=True) - pin.coolant_temperature
        tenfold = (
            pin.average(pin.solve(1.0e6), heated_only=True) - pin.coolant_temperature
        )
        # Ten times the power gives less than ten times the rise.
        assert tenfold < 10 * base

    def test_the_wall_passes_saturation_near_the_documented_power(self) -> None:
        """The single-phase caveat names 388 kW; hold the docs to it."""
        pin = triga_pin()
        below = pin.wall_temperature(pin.solve(3.7e5), 3.7e5)
        above = pin.wall_temperature(pin.solve(4.0e5), 4.0e5)
        assert below < 373.15 < above


class TestTrigaDefaults:
    """The shipped TRIGA configuration."""

    def test_layer_order_and_mesh(self) -> None:
        """Three meshed layers, so three times the cell count."""
        pin = triga_pin(cells=7)
        assert pin.cells == 21
        assert "zirconium" in repr(pin) and "ss_clad" in repr(pin)

    def test_outer_radius_matches_the_element(self) -> None:
        """The clad outer radius of a TRIGA element."""
        assert triga_pin().outer_radius == pytest.approx(0.0187325)

    def test_only_the_fuel_generates_heat(self) -> None:
        """Neither the centre rod nor the clad is a source."""
        pin = triga_pin(cells=4)
        assert pin.heated.sum() == 4
        assert not pin.heated[:4].any() and not pin.heated[-4:].any()

    def test_surface_htc_rises_with_power(self) -> None:
        """Natural circulation strengthens as power rises."""
        assert triga_surface_htc(0.0) == pytest.approx(770.0)
        assert triga_surface_htc(1.0e5) == pytest.approx(800.399)
        assert triga_surface_htc(5.0e5) > triga_surface_htc(1.0e5)

    def test_temperatures_are_physically_plausible_at_100kw(self) -> None:
        """Ordered centre outward, and in the right range for a TRIGA."""
        pin = triga_pin()
        profile = pin.solve(1.0e5)
        fuel = pin.average(profile, heated_only=True)
        assert 320.0 < fuel < 345.0
        assert profile[0] > fuel > pin.wall_temperature(profile, 1.0e5)
        assert pin.wall_temperature(profile, 1.0e5) > pin.coolant_temperature

    def test_mesh_converged_by_ten_cells(self) -> None:
        """The shipped default should not be resolution-limited."""
        coarse = triga_pin(cells=10)
        fine = triga_pin(cells=80)
        assert coarse.average(
            coarse.solve(1.0e5), heated_only=True
        ) == pytest.approx(
            fine.average(fine.solve(1.0e5), heated_only=True), abs=0.05
        )

    def test_materials_are_independent_instances(self) -> None:
        """Each call builds fresh materials, so mutating one is contained."""
        assert triga_fuel() is not triga_fuel()
        assert triga_clad().name == "ss_clad"
        assert triga_zirconium().name == "zirconium"


class TestComponent:
    """The dt_tools component wrapping a pin."""

    def test_declares_power_and_dt(self) -> None:
        """Both are read in execute, so both belong in requires."""
        component = FuelTemperature(triga_pin())
        assert component.requires == {"power", "dt"}
        assert "fuel_temp" in component.provides

    def test_steady_state_mode_does_not_need_dt(self) -> None:
        """There is no step to take, so no step size to declare."""
        component = FuelTemperature(triga_pin(), steady_state=True)
        assert component.requires == {"power"}

    def test_publishes_the_expected_reductions(self) -> None:
        """Exactly the scalars a reactor model consumes."""
        component = FuelTemperature(triga_pin())
        assert component.provides == {
            "fuel_temp",
            "fuel_centreline_temp",
            "fuel_surface_temp",
            "clad_temp",
            "clad_surface_temp",
        }

    def test_prefix_disambiguates_two_pins(self) -> None:
        """A prefix renames the component and all of its keys."""
        component = FuelTemperature(triga_pin(), prefix="inner_")
        assert component.name == "inner_fuel_temperature"
        assert "inner_fuel_temp" in component.provides

    def test_profile_key_publishes_the_array(self) -> None:
        """The whole profile is available on request."""
        component = FuelTemperature(triga_pin(), profile_key="pin_profile")
        assert "pin_profile" in component.provides
        ctx: dict = {"power": 1.0e5, "dt": 0.1}
        component.execute(ctx)
        assert ctx["pin_profile"].size == component.pin.cells

    def test_execute_is_repeatable(self) -> None:
        """Many sweeps must not advance the committed profile."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        before = component.profile
        ctx: dict = {"power": 4.0e5, "dt": 0.5}
        first = None
        for _ in range(20):
            component.execute(ctx)
            first = ctx["fuel_temp"] if first is None else first
            assert ctx["fuel_temp"] == pytest.approx(first)
        assert component.profile == pytest.approx(before)

    def test_a_sweep_at_a_new_power_is_solved_again(self) -> None:
        """Power is part of the cache's key: more power runs hotter."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        first: dict = {"power": 2.0e5, "dt": 1.0}
        second: dict = {"power": 3.0e5, "dt": 1.0}
        component.execute(first)
        component.execute(second)
        assert second["fuel_temp"] > first["fuel_temp"]

    def test_a_sweep_at_a_new_step_size_is_solved_again(self) -> None:
        """dt is part of the cache's key: a longer step heats further."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        first: dict = {"power": 2.0e5, "dt": 1.0}
        second: dict = {"power": 2.0e5, "dt": 2.0}
        component.execute(first)
        component.execute(second)
        assert second["fuel_temp"] > first["fuel_temp"]

    def test_finalize_commits(self) -> None:
        """Only finalize may advance the stored profile."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        before = component.profile
        ctx = {"power": 4.0e5, "dt": 0.5}
        component.execute(ctx)
        component.finalize_step(ctx)
        assert component.profile[0] > before[0]

    def test_ordering_of_the_reductions(self) -> None:
        """Heat flows outward, so the temperatures must fall outward."""
        component = FuelTemperature(triga_pin()).initialise(2.0e5)
        ctx: dict = {"power": 2.0e5, "dt": 0.1}
        component.execute(ctx)
        assert (
            ctx["fuel_centreline_temp"]
            >= ctx["fuel_temp"]
            >= ctx["fuel_surface_temp"]
            > ctx["clad_temp"]
            >= ctx["clad_surface_temp"]
        )

    def test_initialise_starts_at_steady_state(self) -> None:
        """initialise commits the steady profile at that power."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        assert component.profile == pytest.approx(
            component.pin.solve(1.0e5), rel=1e-8
        )

    def test_initialise_makes_the_first_step_a_fixed_point(self) -> None:
        """Nothing should move if the power does not change."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        twin = Twin().add(component)
        first = twin.step({"power": 1.0e5, "dt": 0.5})["fuel_temp"]
        for _ in range(20):
            latest = twin.step({"power": 1.0e5, "dt": 0.5})["fuel_temp"]
        assert latest == pytest.approx(first, rel=1e-9)

    def test_set_profile_replaces_and_chains(self) -> None:
        """set_profile replaces the state and returns self."""
        component = FuelTemperature(triga_pin())
        values = np.full(component.pin.cells, 500.0)
        assert component.set_profile(values) is component
        assert component.profile == pytest.approx(values)

    def test_set_profile_length_checked(self) -> None:
        """A restart profile must match the mesh."""
        component = FuelTemperature(triga_pin())
        with pytest.raises(ValueError, match="profile has 3 entries"):
            component.set_profile([1.0, 2.0, 3.0])

    def test_pin_without_heat_rejected(self) -> None:
        """There is no fuel temperature to report without fuel."""
        pin = FuelPin([Layer(uniform_material(), 0.01, 5)], length=1.0)
        with pytest.raises(ValueError, match="no heat-generating layer"):
            FuelTemperature(pin)


class TestTwinIntegration:
    """Behaviour inside a real twin."""

    def test_resolves_as_a_plain_step(self) -> None:
        """Alone it forms no cycle."""
        twin = Twin().add(FuelTemperature(triga_pin()))
        plan = twin.validate({"power": 1.0e5, "dt": 0.1})
        assert len(plan) == 1

    def test_transient_approaches_the_new_steady_state(self) -> None:
        """Stepped long enough, the twin arrives where the steady solve says."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        twin = Twin().add(component)
        for _ in range(2000):
            ctx = twin.step({"power": 3.0e5, "dt": 0.5})
        expected = component.pin.average(
            component.pin.solve(3.0e5), heated_only=True
        )
        assert ctx["fuel_temp"] == pytest.approx(expected, rel=1e-4)

    def test_steady_state_mode_tracks_power_immediately(self) -> None:
        """Quasi-static mode has no lag by construction."""
        component = FuelTemperature(triga_pin(), steady_state=True)
        twin = Twin().add(component)
        ctx = twin.step({"power": 3.0e5})
        expected = component.pin.average(
            component.pin.solve(3.0e5), heated_only=True
        )
        assert ctx["fuel_temp"] == pytest.approx(expected, rel=1e-6)

    def test_transient_lags_steady_state(self) -> None:
        """The whole point of the transient mode."""
        transient = FuelTemperature(triga_pin()).initialise(1.0e5)
        steady = FuelTemperature(triga_pin(), steady_state=True)
        inputs = {"power": 5.0e5, "dt": 0.1}

        ctx_t: dict = dict(inputs)
        transient.execute(ctx_t)
        ctx_s: dict = dict(inputs)
        steady.execute(ctx_s)
        assert ctx_t["fuel_temp"] < ctx_s["fuel_temp"]

    def test_run_does_not_advance_the_profile(self) -> None:
        """run evaluates without advancing, as it does for any component."""
        component = FuelTemperature(triga_pin()).initialise(1.0e5)
        twin = Twin().add(component)
        for _ in range(5):
            twin.run({"power": 5.0e5, "dt": 0.5})
        assert component.profile == pytest.approx(
            component.pin.solve(1.0e5), rel=1e-8
        )

    def test_couples_with_a_temperature_feedback(self) -> None:
        """The cycle the component exists to close."""

        class Feedback(Component):
            name = "feedback"
            requires = {"fuel_temp"}
            provides = {"power"}

            def execute(self, ctx):
                # Power falls as the fuel heats: a negative coefficient.
                ctx["power"] = max(
                    0.0, 5.0e5 - 2.0e3 * (ctx["fuel_temp"] - 293.15)
                )

        component = FuelTemperature(triga_pin(), steady_state=True)
        twin = Twin().add_all([component, Feedback()])
        plan = twin.validate({"power": 5.0e5})
        assert len(plan) == 1  # one coupled group
        ctx = twin.run({"power": 5.0e5})
        # Self-consistent: the power must match the feedback law at the
        # converged temperature.
        assert ctx["power"] == pytest.approx(
            5.0e5 - 2.0e3 * (ctx["fuel_temp"] - 293.15), rel=1e-6
        )


# --- Settings fixed when built (#147) --------------------------------


class TestFixedPin:
    """The mesh is built from the stack and the length once."""

    def test_a_new_stack_is_refused(self) -> None:
        """The pin keeps the mesh it was built with."""
        pin = solid_pin()
        stack = pin.stack
        refused(pin, "stack", stack + stack)
        assert pin.stack is stack
        np.testing.assert_array_equal(pin.solve(POWER), solid_pin().solve(POWER))

    def test_following_the_stack_advice_meshes_the_new_stack(self) -> None:
        """Building with the advised argument gives the new mesh (rule 2)."""
        new = (Layer(uniform_material(), R_OUTER, 5, generates_heat=True),)
        argument = refused(solid_pin(), "stack", new)
        pin = FuelPin(**{argument: new}, length=LENGTH)
        assert pin.stack == new
        assert pin.cells == 5

    def test_a_new_length_is_refused(self) -> None:
        """The heated volume and the surface keep to the same length."""
        pin = solid_pin()
        refused(pin, "length", 2.0 * LENGTH)
        assert pin.length == LENGTH
        assert pin.surface_heat_flow(pin.solve(POWER)) == pytest.approx(POWER)

    def test_following_the_length_advice_keeps_energy(self) -> None:
        """Building with the advised argument gives the new length (rule 2)."""
        argument = refused(solid_pin(), "length", 2.0 * LENGTH)
        pin = solid_pin(**{argument: 2.0 * LENGTH})
        assert pin.length == 2.0 * LENGTH
        assert pin.surface_heat_flow(pin.solve(POWER)) == pytest.approx(POWER)


class Counted:
    """A conductivity that counts its calls, so a test can see the band scan.

    ``(T - 350)(T - 450) / 1000``: positive below 350 K and above 450 K,
    so a coolant at 300 K and one at 600 K lie in different bands.
    """

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, temperature: np.ndarray) -> np.ndarray:
        """Count, then evaluate."""
        self.calls += 1
        return (temperature - 350.0) * (temperature - 450.0) / 1000.0


def two_band_pin(coolant_temperature: float, conductivity=None) -> FuelPin:
    """A pin whose conductivity has two positive runs."""
    material = Material("two_band", conductivity or Counted(), 2.0e6)
    return FuelPin(
        [Layer(material, R_OUTER, 10, generates_heat=True)],
        length=LENGTH,
        coolant_temperature=coolant_temperature,
        surface_htc=HTC,
    )


class TestCoolantBand:
    """The property band follows the coolant temperature (#147)."""

    @pytest.mark.parametrize("built,moved", [(300.0, 600.0), (600.0, 300.0)])
    def test_a_coolant_moved_across_a_root_gets_its_own_band(
        self, built, moved
    ) -> None:
        """It solves as a pin built at the new temperature does.

        Each direction is one side of the changed-value guard (rule 1). On
        the stale band the properties are read at the old run's edge, and
        the profile converges to the wrong answer without an error.
        """
        pin = two_band_pin(built)
        pin.coolant_temperature = moved
        np.testing.assert_array_equal(
            pin.solve(100.0), two_band_pin(moved).solve(100.0)
        )

    def test_the_same_coolant_does_not_scan_again(self) -> None:
        """Setting the value it already has costs nothing."""
        conductivity = Counted()
        pin = two_band_pin(300.0, conductivity)
        conductivity.calls = 0
        pin.coolant_temperature = 300.0
        assert conductivity.calls == 0
        pin.coolant_temperature = 301.0
        assert conductivity.calls > 0

    @pytest.mark.parametrize("value", [600, np.float32(600.0)])
    def test_the_setter_coerces_to_float(self, value) -> None:
        """As the constructor does."""
        pin = two_band_pin(300.0)
        pin.coolant_temperature = value
        assert type(pin.coolant_temperature) is float  # pylint: disable=unidiomatic-typecheck
        assert pin.coolant_temperature == 600.0

    def test_a_live_coolant_inside_one_band_solves_as_before(self) -> None:
        """The same profiles as a pin built at each coolant temperature.

        Inside one band the band does not change, so this is what master
        gave too.
        """
        component = FuelTemperature(
            triga_pin(), steady_state=True, coolant_key="pool",
            profile_key="profile",
        )
        guess = np.full(component.pin.cells, 293.15)
        for pool in (293.15, 303.15, 283.15):
            ctx = {"power": 1.0e5, "pool": pool}
            component.execute(ctx)
            fresh = triga_pin(coolant_temperature=pool)
            np.testing.assert_array_equal(
                ctx["profile"], fresh.solve(1.0e5, guess=guess)
            )

    def test_a_live_coolant_inside_one_band_steps_as_before(self) -> None:
        """The same transient profiles as a pin built at each temperature.

        Each step is compared with a fresh pin stepped from the profile the
        component had committed, so the comparison does not drift.
        """
        component = FuelTemperature(
            triga_pin(), coolant_key="pool", profile_key="profile",
        ).initialise(1.0e5)
        for k, pool in enumerate((293.15, 303.15, 303.15, 283.15)):
            ctx = {"power": 1.0e5 * (1.0 + 0.1 * k), "pool": pool, "dt": 0.5}
            previous = component.profile
            component.execute(ctx)
            component.finalize_step(ctx)
            fresh = triga_pin(coolant_temperature=pool)
            expected = fresh.solve(ctx["power"], previous, 0.5)
            np.testing.assert_array_equal(ctx["profile"], expected)
            np.testing.assert_array_equal(component.profile, expected)


class TestFixedMaterial:
    """The band is built from each material's correlations once."""

    @pytest.mark.parametrize(
        "field,value",
        [("name", "other"), ("conductivity", 5.0), ("heat_capacity", 1.0e6)],
    )
    def test_a_new_field_is_refused(self, field, value) -> None:
        """The material, and a pin built from it, are as they were."""
        material = uniform_material()
        before = getattr(material, field)
        pin = FuelPin(
            [Layer(material, R_OUTER, 20, generates_heat=True)],
            length=LENGTH, coolant_temperature=T_COOL, surface_htc=HTC,
        )
        refused(material, field, value)
        assert getattr(material, field) is before
        np.testing.assert_array_equal(pin.solve(POWER), solid_pin().solve(POWER))

    def test_an_attribute_that_is_not_a_field_is_set(self) -> None:
        """Only the fields are fixed; the advice could name no other."""
        material = uniform_material()
        material.note = "measured"  # pylint: disable=attribute-defined-outside-init
        assert material.note == "measured"
        del material.note
        assert not hasattr(material, "note")

    @pytest.mark.parametrize("undo", ["delete", "reset"])
    def test_the_lock_cannot_be_undone(self, undo) -> None:
        """Deleting or resetting what marks it built is refused too."""
        material = uniform_material()
        with pytest.raises(AttributeError) as caught:
            if undo == "delete":
                del material._built  # pylint: disable=protected-access
            else:
                material._built = False  # pylint: disable=protected-access
        assert str(caught.value).endswith(
            "Build a new Material with the values you want."
        )
        refused(material, "conductivity", 5.0)

    def test_deleting_a_field_is_refused(self) -> None:
        """A deletion is refused as a reassignment is, and changes nothing."""
        material = uniform_material()
        refused_deletion(material, "conductivity")
        assert material.conductivity(np.array([300.0])) == [K]

    def test_the_advice_says_to_build_a_new_pin_too(self) -> None:
        """A pin built from the old material keeps the old band."""
        with pytest.raises(
            AttributeError, match=r", and a new pin from it\.$"
        ):
            uniform_material().conductivity = 5.0

    def test_following_the_advice_conducts_with_the_new_value(self) -> None:
        """Building with the advised argument gives the new value (rule 2)."""
        argument = refused(uniform_material(), "conductivity", 2.0 * K)
        material = Material(
            "uniform", **{"heat_capacity": 2.0e6, argument: 2.0 * K}
        )
        assert material.conductivity(np.array([300.0])) == [2.0 * K]
        pin = FuelPin(
            [Layer(material, R_OUTER, 20, generates_heat=True)], length=LENGTH
        )
        assert pin.conductivity(np.full(20, 300.0)) == pytest.approx(2.0 * K)

    def test_from_density_still_builds(self) -> None:
        """Its properties are set before the material is fixed."""
        material = Material.from_density("x", 10.0, density=2.0, specific_heat=3.0)
        refused(material, "heat_capacity", 1.0)
        assert material.heat_capacity(np.array([500.0])) == pytest.approx([6.0])


class TestFixedProperties:
    """A property's data are read only, and its attributes fixed."""

    @pytest.mark.parametrize(
        "prop,attribute,value",
        [
            (Polynomial([1.0, 2.0]), "coefficients", [5.0]),
            (Tabulated([300.0, 400.0], [1.0, 2.0]), "temperatures", [1.0, 2.0]),
            (Tabulated([300.0, 400.0], [1.0, 2.0]), "values", [5.0, 6.0]),
            (Function(np.sqrt), "func", np.exp),
        ],
        ids=["coefficients", "temperatures", "values", "func"],
    )
    def test_a_new_attribute_is_refused(self, prop, attribute, value) -> None:
        """The property evaluates as it did."""
        temperature = np.array([350.0])
        before = prop(temperature)
        refused(prop, attribute, value)
        np.testing.assert_array_equal(prop(temperature), before)

    @pytest.mark.parametrize(
        "prop,attribute",
        [
            (Polynomial([1.0, 2.0]), "coefficients"),
            (Tabulated([300.0, 400.0], [1.0, 2.0]), "temperatures"),
            (Tabulated([300.0, 400.0], [1.0, 2.0]), "values"),
        ],
        ids=["coefficients", "temperatures", "values"],
    )
    def test_an_edit_in_place_is_refused(self, prop, attribute) -> None:
        """Also in a copy and an unpickled property."""
        for each in (prop, copy.deepcopy(prop), pickle.loads(pickle.dumps(prop))):
            with pytest.raises(ValueError, match="read-only"):
                getattr(each, attribute)[0] = 1.0

    @pytest.mark.parametrize(
        "prop,attribute",
        [
            (Polynomial([1.0, 2.0]), "coefficients"),
            (Tabulated([300.0, 400.0], [1.0, 2.0]), "temperatures"),
            (Tabulated([300.0, 400.0], [1.0, 2.0]), "values"),
        ],
        ids=["coefficients", "temperatures", "values"],
    )
    def test_no_writable_array_lies_behind_the_data(self, prop, attribute) -> None:
        """The array owns its data, so no writable base is one step away."""
        assert getattr(prop, attribute).base is None

    def test_the_data_are_copied_when_built(self) -> None:
        """An edit to the caller's array does not reach the property."""
        coefficients = np.array([1.0, 2.0])
        temperatures, values = np.array([300.0, 400.0]), np.array([1.0, 2.0])
        polynomial = Polynomial(coefficients)
        tabulated = Tabulated(temperatures, values)
        coefficients[0] = temperatures[0] = values[0] = 100.0
        assert polynomial(np.array([0.0])) == [1.0]
        assert tabulated(np.array([300.0])) == [1.0]

    @pytest.mark.parametrize(
        "prop,attribute,value,others,temperature,expected",
        [
            (Polynomial([1.0]), "coefficients", [2.0], {}, 300.0, 2.0),
            (Tabulated([300.0], [1.0]), "values", [3.0],
             {"temperatures": [300.0]}, 300.0, 3.0),
            (Tabulated([300.0], [1.0]), "temperatures", [300.0, 400.0],
             {"values": [1.0, 2.0]}, 350.0, 1.5),
            (Function(np.sqrt), "func", lambda t: 4.0 + 0.0 * t, {}, 300.0,
             4.0),
        ],
        ids=["coefficients", "values", "temperatures", "func"],
    )
    def test_following_the_advice_evaluates_the_new_value(  # pylint: disable=too-many-arguments
        self, prop, attribute, value, others, temperature, expected
    ) -> None:
        """Building with the advised argument gives the new value (rule 2)."""
        argument = refused(prop, attribute, value)
        rebuilt = type(prop)(**others, **{argument: value})
        assert rebuilt(np.array([temperature])) == [expected]


class TestFixedScaled:
    """The scaled specific heat from_density builds is fixed too."""

    @pytest.mark.parametrize("attribute,value", [("factor", 4.0), ("prop", 1.0)])
    def test_a_new_factor_or_prop_is_refused(self, attribute, value) -> None:
        """The material's heat capacity stays what its band was found from.

        The advice is to build a new material, as the user built this one.
        """
        material = Material.from_density("fuel", 10.0, 6000.0, 300.0)
        refused(material.heat_capacity.func, attribute, value, build="Material")
        assert material.heat_capacity(np.array([400.0])) == [1.8e6]

    def test_the_advice_names_from_density_and_a_new_pin(self) -> None:
        """The user built it through from_density, so that is the way back."""
        scaled = Material.from_density("fuel", 10.0, 6000.0, 300.0).heat_capacity.func
        with pytest.raises(
            AttributeError,
            match=r"Build a new Material with the density you want, through "
            r"from_density, and a new pin from it\.$",
        ):
            scaled.factor = 4.0

    @pytest.mark.parametrize(
        "attribute,value,expected", [("factor", 4.0, 1200.0), ("prop", 1.0, 6000.0)]
    )
    def test_following_the_advice_scales_the_new_value(
        self, attribute, value, expected
    ) -> None:
        """from_density with the advised argument gives the new value (rule 2)."""
        material = Material.from_density("fuel", 10.0, 6000.0, 300.0)
        argument = refused(
            material.heat_capacity.func, attribute, value, build="Material"
        )
        rebuilt = Material.from_density(
            **{"name": "fuel", "conductivity": 10.0, "density": 6000.0,
               "specific_heat": 300.0, argument: value}
        )
        assert rebuilt.heat_capacity(np.array([400.0])) == [expected]


class TestFixedFuelTemperature:
    """The committed profile is sized from the pin once."""

    def test_a_new_pin_is_refused(self) -> None:
        """The component keeps solving the pin it was built with."""
        pin = triga_pin()
        component = FuelTemperature(pin, steady_state=True)
        refused(component, "pin", solid_pin())
        assert component.pin is pin
        ctx = {"power": 1.0e5}
        component.execute(ctx)
        fresh = {"power": 1.0e5}
        FuelTemperature(triga_pin(), steady_state=True).execute(fresh)
        assert ctx == fresh

    def test_following_the_advice_solves_the_new_pin(self) -> None:
        """Building with the advised argument gives the new pin (rule 2)."""
        new = solid_pin()
        argument = refused(FuelTemperature(triga_pin()), "pin", new)
        component = FuelTemperature(**{argument: new})
        assert component.pin is new
        assert component.profile.shape == (new.cells,)
