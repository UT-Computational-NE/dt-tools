"""Tests for the reactivity layer.

The rod bank is checked against the arithmetic of the production
``rod_worth`` it replaces, transcribed independently here; the rest against
their own closed forms and against the hand-written components they retire.
"""

import numpy as np
import pytest

from dt_tools import Component, Twin
from dt_tools.components.kinetics import (
    U235_THERMAL_6GROUP,
    KineticsParameters,
    PointKinetics,
)
from dt_tools.components.parameters import (
    FromKey,
    Function,
    Interpolated,
    Polynomial,
)
from dt_tools.components.reactivity import (
    ControlRod,
    ReactivityFeedback,
    ReactivitySum,
    RodBank,
    in_dollars,
)

BETA = 0.0070
ROD_SPAN = (0.0, 960.0)

#: Measured integral worth curves for the UT TRIGA rods, in dollars, as
#: cubics in fractional withdrawal. Taken from the production twin, not
#: invented -- but they describe one particular core.
ROD_CURVES = {
    "TR": [-0.0258, 1.3626, 9.2035, -6.8994],
    "S1": [-0.0117, 1.0963, 7.3016, -5.3285],
    "RR": [0.0391, 0.0312, 10.3560, -7.1108],
    "S2": [0.0015, 0.6858, 10.3300, -7.3828],
}


def reference_rod_worth(positions):
    """``dt_rom.rod_worth``, transcribed independently, in dollars.

    Deliberately written out longhand rather than driven from ROD_CURVES, so
    that a typo in the table cannot cancel against itself.
    """
    x = np.array([positions[r] for r in ("TR", "S1", "RR", "S2")]) / 960.0
    tr = -6.8994 * x[0] ** 3 + 9.2035 * x[0] ** 2 + 1.3626 * x[0] - 0.0258
    s1 = -5.3285 * x[1] ** 3 + 7.3016 * x[1] ** 2 + 1.0963 * x[1] - 0.0117
    rr = -7.1108 * x[2] ** 3 + 10.3560 * x[2] ** 2 + 0.0312 * x[2] + 0.0391
    s2 = -7.3828 * x[3] ** 3 + 10.3300 * x[3] ** 2 + 0.6858 * x[3] + 0.0015
    return tr + s1 + rr + s2


def triga_rods(beta_eff=BETA):
    """The four rods, converted from dollars to absolute Δk/k."""
    return [
        ControlRod(
            name,
            in_dollars(
                Polynomial(f"rod_{name}", coefficients, span=ROD_SPAN),
                beta_eff,
            ),
        )
        for name, coefficients in ROD_CURVES.items()
    ]


def all_at(position):
    """Context with every rod at *position*."""
    return {f"rod_{name}": float(position) for name in ROD_CURVES}


class TestInDollars:
    """The one place the factor of 1/beta lives."""

    def test_multiplies_by_beta(self) -> None:
        """A dollar is beta_eff of absolute reactivity."""
        worth = in_dollars(1.0, BETA)
        assert worth({}) == pytest.approx(BETA)

    def test_round_trips_a_curve(self) -> None:
        """The published number comes back out when divided again."""
        worth = in_dollars(
            Polynomial("rod_TR", ROD_CURVES["TR"], span=ROD_SPAN), BETA
        )
        value = worth({"rod_TR": 960.0})
        assert value / BETA == pytest.approx(3.6409, rel=1e-9)

    def test_declares_both_sides(self) -> None:
        """Either the worth or the delayed fraction may read the state."""
        worth = in_dollars(
            Polynomial("rod_TR", [1.0], span=ROD_SPAN),
            Interpolated("burnup", [0.0, 30.0], [0.0070, 0.0050]),
        )
        assert worth.depends_on == frozenset({"rod_TR", "burnup"})

    def test_a_state_dependent_beta_is_applied(self) -> None:
        """A worth in dollars is worth less as beta falls with burnup."""
        worth = in_dollars(
            1.0, Interpolated("burnup", [0.0, 30.0], [0.0070, 0.0050])
        )
        assert worth({"burnup": 0.0}) == pytest.approx(0.0070)
        assert worth({"burnup": 30.0}) == pytest.approx(0.0050)

    def test_repr_says_it_is_a_conversion(self) -> None:
        """So a units mistake is visible in a repr."""
        assert "in_dollars" in repr(in_dollars(1.0, BETA))


class TestControlRod:
    """One rod, deliberately thin."""

    def test_evaluates_its_curve(self) -> None:
        """The worth at the current position."""
        rod = ControlRod("TR", in_dollars(
            Polynomial("rod_TR", ROD_CURVES["TR"], span=ROD_SPAN), BETA))
        assert rod({"rod_TR": 960.0}) / BETA == pytest.approx(3.6409)

    def test_inherits_the_curve_dependencies(self) -> None:
        """It adds a name, and nothing else."""
        rod = ControlRod("TR", Polynomial("rod_TR", [1.0]))
        assert rod.depends_on == frozenset({"rod_TR"})

    def test_a_constant_rod_reads_nothing(self) -> None:
        """A parked rod is a legitimate degenerate case."""
        assert ControlRod("parked", 0.0).depends_on == frozenset()

    def test_a_nameless_rod_is_rejected(self) -> None:
        """The name is the one thing it contributes."""
        with pytest.raises(ValueError, match="needs a name"):
            ControlRod("", 0.0)

    def test_repr_names_the_rod_and_its_key(self) -> None:
        """Both are needed to read a resolver failure."""
        text = repr(ControlRod("TR", Polynomial("rod_TR", [1.0])))
        assert "TR" in text and "rod_TR" in text


class TestRodBank:
    """Against the production rod_worth it replaces."""

    @pytest.mark.parametrize("position", [1e-9, 120.0, 240.0, 480.0, 720.0, 960.0])
    def test_matches_the_production_curve(self, position) -> None:
        """Exactly, over the whole travel."""
        bank = RodBank(triga_rods())
        ctx = Twin().add(bank).step(all_at(position))
        expected = reference_rod_worth({r: position for r in ROD_CURVES})
        assert ctx["rho_rods"] / BETA == pytest.approx(expected, rel=1e-12)

    def test_matches_with_the_rods_at_different_positions(self) -> None:
        """Not just the uniform case, which could hide a rod mix-up."""
        positions = {"TR": 960.0, "S1": 300.0, "RR": 615.0, "S2": 0.0}
        bank = RodBank(triga_rods())
        ctx = Twin().add(bank).step(
            {f"rod_{r}": v for r, v in positions.items()}
        )
        assert ctx["rho_rods"] / BETA == pytest.approx(
            reference_rod_worth(positions), rel=1e-12
        )

    def test_it_is_continuous_at_full_insertion(self) -> None:
        """A deliberate difference from the original.

        ``rod_worth`` special-cases all rods at exactly zero and returns 0.0,
        while the curves themselves give the sum of their constant terms.
        That is a 0.0031 dollar step -- 2.2 pcm -- at the origin. Nothing here
        reproduces it: a discontinuity in a reactivity is a numerical hazard
        in a solver that may differentiate through it, and the constant terms
        are fit residuals rather than physics.
        """
        bank = RodBank(triga_rods())
        twin = Twin().add(bank)
        at_zero = twin.step(all_at(0.0))["rho_rods"]
        just_above = twin.step(all_at(1e-9))["rho_rods"]
        assert at_zero == pytest.approx(just_above, abs=1e-12)
        assert at_zero / BETA == pytest.approx(
            sum(c[0] for c in ROD_CURVES.values())
        )

    def test_requires_every_rod_position(self) -> None:
        """So the resolver checks them rather than a KeyError at runtime."""
        bank = RodBank(triga_rods())
        assert bank.requires == {f"rod_{r}" for r in ROD_CURVES}
        assert bank.provides == {"rho_rods"}

    def test_the_reference_is_subtracted(self) -> None:
        """Publishing the excess over critical, which is what kinetics wants."""
        bank = RodBank(triga_rods(), reference=0.02)
        ctx = Twin().add(bank).step(all_at(480.0))
        plain = RodBank(triga_rods())
        expected = Twin().add(plain).step(all_at(480.0))["rho_rods"] - 0.02
        assert ctx["rho_rods"] == pytest.approx(expected)

    def test_the_reference_may_come_from_the_state(self) -> None:
        """The critical position drifts, so it is not a constant."""
        bank = RodBank(
            triga_rods(),
            reference=Function(
                lambda ctx: ctx["rho_critical"], depends_on={"rho_critical"}
            ),
        )
        assert "rho_critical" in bank.requires
        ctx = Twin().add(bank).step({**all_at(480.0), "rho_critical": 0.05})
        bare = Twin().add(RodBank(triga_rods())).step(all_at(480.0))
        assert ctx["rho_rods"] == pytest.approx(bare["rho_rods"] - 0.05)

    def test_per_rod_contributions_can_be_published(self) -> None:
        """For attributing a reactivity trace to the rod that caused it."""
        bank = RodBank(triga_rods(), per_rod_prefix="rho_rod_")
        assert bank.provides == {"rho_rods"} | {
            f"rho_rod_{r}" for r in ROD_CURVES
        }
        ctx = Twin().add(bank).step(all_at(480.0))
        parts = [ctx[f"rho_rod_{r}"] for r in ROD_CURVES]
        assert sum(parts) == pytest.approx(ctx["rho_rods"])
        half = 0.5
        expected_tr = (
            -6.8994 * half ** 3 + 9.2035 * half ** 2 + 1.3626 * half - 0.0258
        )
        assert ctx["rho_rod_TR"] / BETA == pytest.approx(
            expected_tr, rel=1e-12
        )

    def test_execute_is_repeatable(self) -> None:
        """Stateless: rod positions are inputs, not state."""
        bank = RodBank(triga_rods())
        twin = Twin().add(bank)
        first = twin.step(all_at(480.0))["rho_rods"]
        assert twin.step(all_at(480.0))["rho_rods"] == pytest.approx(first)

    def test_a_bank_needs_rods(self) -> None:
        """An empty bank publishes a meaningless zero."""
        with pytest.raises(ValueError, match="at least one rod"):
            RodBank([])

    def test_duplicate_names_are_rejected(self) -> None:
        """They would silently collide in the per-rod output."""
        with pytest.raises(ValueError, match="unique"):
            RodBank([ControlRod("TR", 0.0), ControlRod("TR", 0.0)])

    def test_a_per_rod_key_may_not_shadow_the_total(self) -> None:
        """One would overwrite the other, order-dependently."""
        with pytest.raises(ValueError, match="collides with the total"):
            RodBank(
                [ControlRod("rods", 0.0)],
                reactivity_key="rho_rods",
                per_rod_prefix="rho_",
            )

    def test_repr_lists_the_rods(self) -> None:
        """Enough to identify the bank in a plan."""
        assert "TR" in repr(RodBank(triga_rods()))


class TestReactivityFeedback:
    """A coefficient acting on a state quantity."""

    def test_the_linear_law(self) -> None:
        """alpha * (x - x_ref), and nothing else."""
        feedback = ReactivityFeedback(
            value_key="fuel_temp", coefficient=-1.05e-4, reference=293.15,
            reactivity_key="rho_temp",
        )
        ctx = Twin().add(feedback).step({"fuel_temp": 393.15})
        assert ctx["rho_temp"] == pytest.approx(-1.05e-4 * 100.0)

    def test_it_is_zero_at_the_reference(self) -> None:
        """By construction, so a model can start with no feedback."""
        feedback = ReactivityFeedback(
            value_key="fuel_temp", coefficient=-1.05e-4, reference=293.15,
            reactivity_key="rho_temp",
        )
        ctx = Twin().add(feedback).step({"fuel_temp": 293.15})
        assert ctx["rho_temp"] == pytest.approx(0.0)

    def test_the_sign_lives_in_the_coefficient(self) -> None:
        """Heating a core with a negative coefficient loses reactivity."""
        negative = ReactivityFeedback(
            value_key="T", coefficient=-1.0e-4, reactivity_key="rho",
        )
        positive = ReactivityFeedback(
            value_key="T", coefficient=+1.0e-4, reactivity_key="rho",
        )
        assert Twin().add(negative).step({"T": 10.0})["rho"] < 0.0
        assert Twin().add(positive).step({"T": 10.0})["rho"] > 0.0

    def test_the_coefficient_may_depend_on_the_state(self) -> None:
        """Doppler is not linear, and a tabulated coefficient says so."""
        feedback = ReactivityFeedback(
            value_key="fuel_temp",
            coefficient=Interpolated(
                "fuel_temp", [300.0, 900.0], [-1.2e-4, -0.7e-4]
            ),
            reference=300.0,
            reactivity_key="rho_temp",
        )
        assert feedback.requires == {"fuel_temp"}
        twin = Twin().add(feedback)
        cool = twin.step({"fuel_temp": 400.0})["rho_temp"]
        hot = twin.step({"fuel_temp": 900.0})["rho_temp"]
        # Weaker coefficient, but far more temperature: still more negative.
        assert hot < cool < 0.0
        assert hot == pytest.approx(-0.7e-4 * 600.0)

    def test_the_reference_may_depend_on_the_state(self) -> None:
        """A coolant temperature is itself a solved quantity."""
        feedback = ReactivityFeedback(
            value_key="fuel_temp",
            coefficient=-1.0e-4,
            reference=Function(
                lambda ctx: ctx["coolant_temp"], depends_on={"coolant_temp"}
            ),
            reactivity_key="rho_temp",
        )
        assert feedback.requires == {"fuel_temp", "coolant_temp"}
        ctx = Twin().add(feedback).step(
            {"fuel_temp": 400.0, "coolant_temp": 350.0}
        )
        assert ctx["rho_temp"] == pytest.approx(-1.0e-4 * 50.0)

    def test_execute_is_repeatable(self) -> None:
        """Stateless, which matters because this sits inside the loop."""
        feedback = ReactivityFeedback(
            value_key="T", coefficient=-1.0e-4, reactivity_key="rho"
        )
        twin = Twin().add(feedback)
        first = twin.step({"T": 55.0})["rho"]
        assert twin.step({"T": 55.0})["rho"] == pytest.approx(first)

    def test_repr_names_both_keys(self) -> None:
        """What it reads and what it writes."""
        text = repr(ReactivityFeedback(
            value_key="fuel_temp", coefficient=-1.0e-4,
            reactivity_key="rho_temp",
        ))
        assert "fuel_temp" in text and "rho_temp" in text


class TestReactivitySum:
    """The hub, and the sign convention it enforces."""

    def test_adds_its_terms(self) -> None:
        """Unweighted, because each term carries its own sign."""
        total = ReactivitySum(["a", "b", "c"])
        assert total.requires == {"a", "b", "c"}
        assert total.provides == {"rho_total"}
        ctx = Twin().add(total).step({"a": 1.0, "b": -0.25, "c": 0.5})
        assert ctx["rho_total"] == pytest.approx(1.25)

    def test_weights_scale_the_terms(self) -> None:
        """The escape hatch for a source signed the other way."""
        total = ReactivitySum({"a": 1.0, "b": -1.0, "c": 0.5})
        ctx = Twin().add(total).step({"a": 1.0, "b": 0.25, "c": 2.0})
        assert ctx["rho_total"] == pytest.approx(1.0 - 0.25 + 1.0)

    def test_a_single_term_is_allowed(self) -> None:
        """A model with only rods still wants the key renamed."""
        ctx = Twin().add(ReactivitySum(["rho_rods"])).step({"rho_rods": 0.01})
        assert ctx["rho_total"] == pytest.approx(0.01)

    def test_the_total_key_is_configurable(self) -> None:
        """Two cores in one twin."""
        total = ReactivitySum(["a"], total_key="rho_b", name="sum_b")
        assert total.provides == {"rho_b"}
        assert total.name == "sum_b"

    def test_it_needs_terms(self) -> None:
        """An empty sum is a zero nobody asked for."""
        with pytest.raises(ValueError, match="at least one term"):
            ReactivitySum([])

    def test_the_total_may_not_be_a_term(self) -> None:
        """That would make it depend on its own output."""
        with pytest.raises(ValueError, match="depend on its own output"):
            ReactivitySum(["rho_total", "rho_temp"])

    def test_execute_is_repeatable(self) -> None:
        """Stateless."""
        twin = Twin().add(ReactivitySum(["a", "b"]))
        first = twin.step({"a": 1.0, "b": 2.0})["rho_total"]
        assert twin.step({"a": 1.0, "b": 2.0})["rho_total"] == pytest.approx(
            first
        )

    def test_repr_lists_the_terms(self) -> None:
        """Enough to see a missing contribution."""
        text = repr(ReactivitySum(["rho_rods", "rho_temp"]))
        assert "rho_rods" in text and "rho_total" in text


class TestTheWholeChain:
    """Rods and feedback driving the kinetics, which is the point."""

    def test_it_replaces_the_hand_written_components(self) -> None:
        """Reproducing example 02's arithmetic exactly.

        Its ReactivityBalance and TemperatureFeedback were four lines each;
        these must give the same numbers or the replacement is not one.
        """
        alpha, t_coolant = -1.05e-4, 293.15
        state = {"rho_ext": 3.0e-3, "rho_xenon": -1.2e-3, "fuel_temp": 400.0}

        expected_temp = alpha * (state["fuel_temp"] - t_coolant)
        expected_total = state["rho_ext"] + expected_temp + state["rho_xenon"]

        twin = (
            Twin()
            .add(ReactivityFeedback(
                value_key="fuel_temp", coefficient=alpha,
                reference=t_coolant, reactivity_key="rho_temp",
            ))
            .add(ReactivitySum(["rho_ext", "rho_temp", "rho_xenon"]))
        )
        ctx = twin.step(state)
        assert ctx["rho_temp"] == pytest.approx(expected_temp)
        assert ctx["rho_total"] == pytest.approx(expected_total)

    def test_rods_drive_the_kinetics(self) -> None:
        """The gap this module closes: nothing else provides rho_total."""
        kinetics = PointKinetics(
            KineticsParameters(
                U235_THERMAL_6GROUP, beta_eff=BETA, generation_time=4.6e-5
            )
        ).initialise(power=1.0e5)
        twin = (
            Twin()
            .add(RodBank(triga_rods(), reference=FromKey("rho_critical")))
            .add(ReactivitySum(["rho_rods"]))
            .add(kinetics)
        )
        # Park the bank exactly at its own worth, so the core sits critical.
        critical = Twin().add(RodBank(triga_rods())).step(
            all_at(480.0)
        )["rho_rods"]
        for _ in range(200):
            ctx = twin.step({
                **all_at(480.0), "dt": 0.05, "rho_critical": critical,
            })
        assert ctx["rho_total"] == pytest.approx(0.0, abs=1e-15)
        assert ctx["power"] == pytest.approx(1.0e5, rel=1e-9)

    def test_withdrawing_a_rod_raises_the_power(self) -> None:
        """End to end, through the resolver."""
        kinetics = PointKinetics(
            KineticsParameters(
                U235_THERMAL_6GROUP, beta_eff=BETA, generation_time=4.6e-5
            )
        ).initialise(power=1.0e5)
        critical = Twin().add(RodBank(triga_rods())).step(
            all_at(480.0)
        )["rho_rods"]
        twin = (
            Twin()
            .add(RodBank(triga_rods(), reference=FromKey("rho_critical")))
            .add(ReactivitySum(["rho_rods"]))
            .add(kinetics)
        )
        positions = all_at(480.0)
        positions["rod_RR"] = 500.0
        for _ in range(200):
            ctx = twin.step({
                **positions, "dt": 0.05, "rho_critical": critical,
            })
        assert ctx["rho_total"] > 0.0
        assert ctx["power"] > 1.0e5

    def test_the_temperature_loop_closes(self) -> None:
        """Feedback, rods and kinetics form the cycle the resolver finds."""
        kinetics = PointKinetics(
            KineticsParameters(
                U235_THERMAL_6GROUP, beta_eff=BETA, generation_time=4.6e-5
            )
        ).initialise(power=1.0e5)

        class FakePin(Component):
            """A one-line stand-in for the conduction solve."""

            name = "pin"
            requires = {"power"}
            provides = {"fuel_temp"}

            def execute(self, ctx):
                ctx["fuel_temp"] = 293.15 + 1.0e-3 * ctx["power"]

        twin = (
            Twin()
            .add(RodBank(triga_rods(), reference=FromKey("rho_critical")))
            .add(FakePin())
            .add(ReactivityFeedback(
                value_key="fuel_temp", coefficient=-1.05e-4,
                reference=293.15, reactivity_key="rho_temp",
            ))
            .add(ReactivitySum(["rho_rods", "rho_temp"]))
            .add(kinetics)
            .set_initial("fuel_temp", 293.15)
        )
        plan = twin.validate({**all_at(480.0), "dt": 0.05, "rho_critical": 0.0})
        assert any(
            hasattr(step, "names") and "reactivity_sum" in step.names
            for step in plan
        ), "the feedback loop should resolve into a coupled group"
