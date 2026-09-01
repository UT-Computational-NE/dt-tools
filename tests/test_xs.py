"""Tests for state-dependent cross sections."""

import pytest

from dt_tools import Twin
from dt_tools.components import (
    ChainBatemanComponent,
    Constant,
    DecayChain,
    Function,
    Interpolated,
    Nuclide,
    Transition,
    as_cross_section,
)
from dt_tools.core.resolve import MissingFinalizeKeysError


class TestConstant:
    def test_returns_its_value_and_reads_nothing(self) -> None:
        """A constant evaluates to its value and declares no dependencies."""
        xs = Constant(2.5e-18)
        assert xs({}) == pytest.approx(2.5e-18)
        assert xs.depends_on == frozenset()

    def test_negative_rejected(self) -> None:
        """A negative cross section is rejected at construction."""
        with pytest.raises(ValueError, match="must be >= 0"):
            Constant(-1.0)

    def test_zero_allowed(self) -> None:
        """Zero is a legitimate cross section, unlike a negative one."""
        assert Constant(0.0)({}) == 0.0


class TestInterpolated:
    def _table(self, **kw) -> Interpolated:
        return Interpolated("burnup", [0.0, 10.0, 30.0], [1.0, 2.0, 4.0], **kw)

    def test_declares_its_key(self) -> None:
        """The table declares the key it is indexed on."""
        assert self._table().depends_on == frozenset({"burnup"})

    def test_interpolates_linearly(self) -> None:
        """Values between table points are linearly interpolated."""
        assert self._table()({"burnup": 5.0}) == pytest.approx(1.5)
        assert self._table()({"burnup": 20.0}) == pytest.approx(3.0)

    def test_hits_table_points_exactly(self) -> None:
        """At a tabulated point the table returns that point's value."""
        table = self._table()
        for x, y in ((0.0, 1.0), (10.0, 2.0), (30.0, 4.0)):
            assert table({"burnup": x}) == pytest.approx(y)

    def test_holds_end_values_outside_the_range(self) -> None:
        """Extrapolating a cross section can reach zero or go negative."""
        table = self._table()
        assert table({"burnup": -100.0}) == pytest.approx(1.0)
        assert table({"burnup": 1e6}) == pytest.approx(4.0)

    def test_strict_rejects_out_of_range(self) -> None:
        """With strict=True an out-of-range lookup raises instead of holding."""
        table = self._table(strict=True)
        assert table({"burnup": 15.0}) == pytest.approx(2.5)
        with pytest.raises(ValueError, match="outside the tabulated range"):
            table({"burnup": 31.0})

    def test_empty_table_rejected(self) -> None:
        """An empty table has nothing to interpolate."""
        with pytest.raises(ValueError, match="table is empty"):
            Interpolated("burnup", [], [])

    def test_length_mismatch_rejected(self) -> None:
        """Points and values must correspond one to one."""
        with pytest.raises(ValueError, match="3 points but 2 values"):
            Interpolated("burnup", [0.0, 1.0, 2.0], [1.0, 2.0])

    @pytest.mark.parametrize("points", [[1.0, 0.0], [0.0, 0.0, 1.0]])
    def test_non_increasing_points_rejected(self, points: list) -> None:
        """Interpolation needs a strictly increasing abscissa."""
        with pytest.raises(ValueError, match="strictly increasing"):
            Interpolated("burnup", points, [1.0] * len(points))

    def test_negative_values_rejected(self) -> None:
        """A table of cross sections cannot contain a negative one."""
        with pytest.raises(ValueError, match="must be >= 0"):
            Interpolated("burnup", [0.0, 1.0], [1.0, -1.0])

    def test_single_point_table_is_constant(self) -> None:
        """A one-point table holds that value everywhere."""
        table = Interpolated("burnup", [5.0], [2.0])
        assert table({"burnup": 0.0}) == pytest.approx(2.0)
        assert table({"burnup": 100.0}) == pytest.approx(2.0)


class TestFunction:
    def test_evaluates_and_declares(self) -> None:
        """A Function evaluates its callable and reports its declared keys."""
        xs = Function(lambda ctx: 2.0 * ctx["t"], depends_on={"t"})
        assert xs({"t": 3.0}) == pytest.approx(6.0)
        assert xs.depends_on == frozenset({"t"})

    def test_defaults_to_no_dependencies(self) -> None:
        """Dependencies default to empty when none are given."""
        assert Function(lambda ctx: 1.0).depends_on == frozenset()

    def test_negative_result_rejected(self) -> None:
        """A negative cross section would break the positivity guarantee."""
        xs = Function(lambda ctx: -1.0)
        with pytest.raises(ValueError, match="negative"):
            xs({})

    def test_non_callable_rejected(self) -> None:
        """A non-callable cannot be evaluated, so it is rejected early."""
        with pytest.raises(TypeError, match="must be callable"):
            Function(42)  # type: ignore[arg-type]

    def test_doppler_broadening_falls_with_temperature(self) -> None:
        """A 1/sqrt(T) correlation halves the cross section at four times the temperature."""
        xs = Function(
            lambda ctx: 2.65e-18 * (293.0 / ctx["fuel_temp"]) ** 0.5,
            depends_on={"fuel_temp"},
        )
        assert xs({"fuel_temp": 293.0}) == pytest.approx(2.65e-18)
        assert xs({"fuel_temp": 1172.0}) == pytest.approx(2.65e-18 / 2)


class TestAsCrossSection:
    def test_wraps_numbers(self) -> None:
        """Plain numbers are wrapped, so a chain can be written with floats."""
        assert as_cross_section(2.0)({}) == pytest.approx(2.0)
        assert as_cross_section(2)({}) == pytest.approx(2.0)

    def test_passes_cross_sections_through(self) -> None:
        """An existing CrossSection is returned unchanged, not re-wrapped."""
        xs = Constant(1.0)
        assert as_cross_section(xs) is xs

    def test_rejects_other_types(self) -> None:
        """Anything that is neither a number nor a CrossSection is rejected."""
        with pytest.raises(TypeError, match="expected a number or CrossSection"):
            as_cross_section("2.0")


class TestDependencyPropagation:
    """The point of the whole design: declared keys reach the resolver."""

    def _chain(self) -> DecayChain:
        return DecayChain(
            [
                Nuclide("a", decay_constant=1e-3),
                Nuclide(
                    "b",
                    decay_constant=1e-4,
                    absorption_xs=Function(
                        lambda ctx: 1e-18 * (300.0 / ctx["fuel_temp"]) ** 0.5,
                        depends_on={"fuel_temp"},
                    ),
                ),
            ],
            [Transition("a", "b")],
            fission_xs=Interpolated("burnup", [0.0, 30.0], [0.13, 0.11]),
        )

    def test_chain_unions_dependencies(self) -> None:
        """The chain collects the keys of every cross section it holds."""
        assert self._chain().depends_on == frozenset({"fuel_temp", "burnup"})

    def test_constant_chain_depends_on_nothing(self) -> None:
        """A chain of constants reads nothing from the state."""
        chain = DecayChain([Nuclide("a", absorption_xs=1e-18)], fission_xs=0.13)
        assert chain.depends_on == frozenset()

    def test_component_folds_them_into_finalizes_from(self) -> None:
        """Nobody restates the keys -- they arrive on their own."""

        class Poison(ChainBatemanComponent):
            name = "poison"

        comp = Poison(self._chain())
        assert comp.finalizes_from == {"dt", "flux", "fuel_temp", "burnup"}

    def test_missing_key_fails_at_resolve_time(self) -> None:
        """The payoff: a forgotten driver is caught before executing."""

        class Poison(ChainBatemanComponent):
            name = "poison"

        twin = Twin().add(Poison(self._chain()))
        with pytest.raises(MissingFinalizeKeysError, match="burnup"):
            twin.validate({"dt": 1.0, "flux": 1e13, "fuel_temp": 600.0})

        plan = twin.validate(
            {"dt": 1.0, "flux": 1e13, "fuel_temp": 600.0, "burnup": 0.0}
        )
        assert len(plan) == 1

    def test_state_dependence_does_not_create_a_cycle(self) -> None:
        """Read at finalize time, so it cannot constrain execution order."""

        class Poison(ChainBatemanComponent):
            name = "poison"

        comp = Poison(self._chain())
        assert comp.requires == set()
        assert "fuel_temp" not in comp.requires

    def test_matrix_without_required_state_raises_clearly(self) -> None:
        """A missing key names the chain's requirement rather than surfacing bare."""
        with pytest.raises(KeyError, match="need.*burnup"):
            self._chain().matrix(1e13, {"fuel_temp": 600.0})

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(lambda c, s: c.matrix(1e13, s), id="matrix"),
            pytest.param(lambda c, s: c.source(1e13, s), id="source"),
            pytest.param(lambda c, s: c.equilibrium(1e13, s), id="equilibrium"),
            pytest.param(lambda c, s: c.absorption_rate(1, 1e13, s), id="absorption_rate"),
            pytest.param(lambda c, s: c.removal_rate(1, 1e13, s), id="removal_rate"),
            pytest.param(
                lambda c, s: c.macroscopic_absorption([1.0, 2.0], s),
                id="macroscopic_absorption",
            ),
        ],
    )
    def test_every_public_method_reports_a_missing_key(self, call) -> None:
        """Each entry point that evaluates a cross section raises the same way.

        Documented on all of them, so it is worth holding them to it: a
        method that let a bare KeyError through would name the cross
        section's key rather than the chain's requirement.
        """
        with pytest.raises(KeyError, match="need.*burnup"):
            call(self._chain(), {"fuel_temp": 600.0})

    def test_cross_section_actually_varies_the_matrix(self) -> None:
        """The declared state genuinely reaches the assembled matrix."""
        chain = self._chain()
        cold = chain.matrix(1e13, {"fuel_temp": 300.0, "burnup": 0.0})
        hot = chain.matrix(1e13, {"fuel_temp": 1200.0, "burnup": 0.0})
        # Doppler halves the absorption, so removal of 'b' falls.
        assert abs(hot[1, 1]) < abs(cold[1, 1])

    def test_burnup_varies_the_source(self) -> None:
        """A burnup-dependent fission cross section scales the source with it."""
        chain = DecayChain(
            [Nuclide("a", decay_constant=1e-3, fission_yield=0.06)],
            fission_xs=Interpolated("burnup", [0.0, 30.0], [0.13, 0.11]),
        )
        fresh = chain.source(1e13, {"burnup": 0.0})[0]
        spent = chain.source(1e13, {"burnup": 30.0})[0]
        assert spent == pytest.approx(fresh * 0.11 / 0.13)

    def test_inventory_responds_to_the_state(self) -> None:
        """End to end: a hotter core must reach a different equilibrium."""

        class Poison(ChainBatemanComponent):
            name = "poison"

        def build() -> DecayChain:
            return DecayChain(
                [
                    Nuclide(
                        "p",
                        decay_constant=1e-5,
                        fission_yield=0.06,
                        absorption_xs=Function(
                            lambda ctx: 1e-18 * (300.0 / ctx["fuel_temp"]) ** 0.5,
                            depends_on={"fuel_temp"},
                        ),
                    )
                ],
                fission_xs=0.13,
            )

        # Removal is 1e-5 + sigma(T) * phi, so the time constant is under
        # 1e5 s. Integrate to 2e6 s to actually arrive.
        settled = {}
        for temp in (300.0, 1200.0):
            comp = Poison(build())
            for _ in range(2000):
                comp.finalize_step({"dt": 1000.0, "flux": 1e13, "fuel_temp": temp})
            settled[temp] = comp.inventory_of("p")

        # Doppler lowers the absorption when hot, so more poison survives.
        assert settled[1200.0] > settled[300.0]
        # And it must agree with the closed-form equilibrium at that state.
        state = {"fuel_temp": 1200.0}
        assert settled[1200.0] == pytest.approx(
            build().equilibrium(1e13, state)[0], rel=1e-6
        )
