"""Tests for solving backwards: what input puts an output on target.

The root finder is checked against functions with known roots, including the
cases that distinguish interpolation from bisection. The component is checked
through a real twin, on the case it exists for -- the rod position that makes
a core critical.
"""

import math
import re
from collections import Counter

import pytest

from dt_tools import Component, Twin
from dt_tools.components.control import (
    ControlSearch,
    SearchDidNotConvergeError,
    TargetUnreachableError,
    solve_scalar,
)
from dt_tools.components.multigroup import (
    MultigroupBalance,
    MultigroupCrossSections,
)
from dt_tools.components.parameters import (
    Function,
    Interpolated,
    Polynomial,
    as_parameter,
)
from dt_tools.core.resolve import MissingFinalizeKeysError

ROD_SPAN = (0.0, 960.0)

#: The four measured worth curves, in dollars, as cubics in fractional
#: withdrawal. Used here to reproduce the production uniform-position search.
ROD_CURVES = {
    "TR": [-0.0258, 1.3626, 9.2035, -6.8994],
    "S1": [-0.0117, 1.0963, 7.3016, -5.3285],
    "RR": [0.0391, 0.0312, 10.3560, -7.1108],
    "S2": [0.0015, 0.6858, 10.3300, -7.3828],
}


def uniform_worth(position, state=None):  # pylint: disable=unused-argument
    """Total worth in dollars with all four rods at *position*.

    Takes the state to match the evaluate= signature, and ignores it: the
    worth curves depend on nothing but the position.
    """
    x = position / 960.0
    return sum(
        c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3
        for c in ROD_CURVES.values()
    )


def core_twin(*, poisoned=False):
    """A two-group core whose buckling rises as the rods insert.

    With *poisoned*, the buckling also carries an external bias, so the
    critical position depends on a key the search must declare.
    """
    if poisoned:
        buckling = Function(
            lambda ctx: 8.0e-3
            - 6.0e-3 * (ctx["rod_position"] / 960.0)
            + ctx["poison_bias"],
            depends_on={"rod_position", "poison_bias"},
        )
    else:
        buckling = Polynomial(
            "rod_position", [8.0e-3, -6.0e-3], span=ROD_SPAN
        )
    cross_sections = MultigroupCrossSections(
        groups=2,
        total=[0.53, 1.20],
        scatter=[[0.50, 0.00], [0.02, 1.10]],
        nu_fission=[0.0052, 0.156],
        chi=[1.0, 0.0],
        diffusion=[1.4, 0.4],
        buckling=buckling,
    )
    return Twin().add(MultigroupBalance(cross_sections))


def critical_search(**kwargs):
    """A rod search for k_eff = 1, with overrides."""
    kwargs.setdefault("model", core_twin())
    kwargs.setdefault("target", 1.0)
    kwargs.setdefault("bounds", ROD_SPAN)
    return ControlSearch(
        "critical_position",
        knob_key="rod_position",
        gauge_key="k_eff",
        **kwargs,
    )


class Poison(Component):
    """Adds absorption every step, so the critical position drifts out."""

    name = "poison"
    requires = set()
    provides = {"poison_bias"}

    def __init__(self, rate=2.0e-5) -> None:
        self.rate = rate
        self.bias = 0.0

    def execute(self, ctx) -> None:
        ctx["poison_bias"] = self.bias

    def finalize_step(self, ctx) -> None:
        self.bias += self.rate


class TestSolveScalar:
    """The root finder, against known roots."""

    @pytest.mark.parametrize(
        "func,lower,upper,root",
        [
            (lambda x: 2.0 * x - 1.0, 0.0, 1.0, 0.5),
            (lambda x: x**3 - 0.3, 0.0, 1.0, 0.3 ** (1 / 3)),
            (lambda x: math.exp(10.0 * x) - 5.0, 0.0, 1.0, math.log(5.0) / 10),
            (lambda x: x**9 - 0.5, 0.0, 1.0, 0.5 ** (1 / 9)),
            (lambda x: x - 613.7, 0.0, 960.0, 613.7),
        ],
    )
    def test_it_finds_the_root(self, func, lower, upper, root) -> None:
        """To the requested tolerance, on smooth and steep functions alike."""
        found, _ = solve_scalar(func, lower, upper, tolerance=1e-12)
        assert found == pytest.approx(root, abs=1e-9)

    def test_the_bracket_may_be_given_either_way_round(self) -> None:
        """An upper-first bracket is a typo waiting to happen, not an error."""
        forwards, _ = solve_scalar(lambda x: x - 0.25, 0.0, 1.0)
        backwards, _ = solve_scalar(lambda x: x - 0.25, 1.0, 0.0)
        assert forwards == pytest.approx(backwards)

    @pytest.mark.parametrize("end", [0.0, 1.0])
    def test_a_root_exactly_at_an_end_is_returned(self, end) -> None:
        """Without iterating, and without needing a sign change."""
        found, calls = solve_scalar(lambda x: x - end, 0.0, 1.0)
        assert found == pytest.approx(end)
        assert calls == 2

    def test_an_empty_bracket_is_rejected(self) -> None:
        """Both ends the same is not an interval."""
        with pytest.raises(ValueError, match="bracket is empty"):
            solve_scalar(lambda x: x, 1.0, 1.0)

    def test_a_bracket_without_a_sign_change_is_rejected(self) -> None:
        """Reporting both end values, since that is what to widen against."""
        with pytest.raises(ValueError, match="does not contain a sign change"):
            solve_scalar(lambda x: x + 1.0, 0.0, 1.0)

    def test_it_beats_bisection_on_a_smooth_function(self) -> None:
        """The reason it is not simply bisection: evaluations are the cost.

        Bisection needs log2(range/tol) ~ 40 evaluations here.
        """
        _, calls = solve_scalar(
            lambda x: (x / 960.0) ** 3 - 0.3, 0.0, 960.0, tolerance=1e-9
        )
        assert calls < 25

    def test_a_flat_multiple_root_is_still_bounded(self) -> None:
        """Where interpolation crawls and only bisection makes progress.

        Unsafeguarded false position takes 138 evaluations on this; the
        forced bisection keeps it inside the default budget.
        """
        found, calls = solve_scalar(
            lambda x: (x - 0.4) ** 3 * 1e6, 0.0, 1.0, tolerance=1e-9
        )
        assert found == pytest.approx(0.4, abs=1e-6)
        assert calls < 100

    def test_it_reports_when_the_bracket_will_not_close(self) -> None:
        """Rather than returning whatever it happened to reach.

        Deliberately nonlinear: interpolation lands exactly on a linear
        root at the first step, so a linear function would never exhaust
        the budget however small it is.
        """
        with pytest.raises(SearchDidNotConvergeError) as info:
            solve_scalar(
                lambda x: math.exp(10.0 * x) - 5.0,
                0.0,
                1.0,
                tolerance=1e-30,
                max_iterations=3,
            )
        assert info.value.iterations >= 3
        assert info.value.tolerance == pytest.approx(1e-30)
        assert "noisy" in str(info.value)

    def test_a_linear_gauge_is_solved_in_one_step(self) -> None:
        """Interpolation is exact on a straight line, which is worth pinning."""
        _, calls = solve_scalar(lambda x: 2.0 * x - 1.0, 0.0, 1.0)
        assert calls == 3


class TestConstruction:
    """Wiring mistakes, caught where they are made."""

    def test_a_gauge_source_is_required(self) -> None:
        """Neither model nor evaluate leaves nothing to search on."""
        with pytest.raises(ValueError, match="exactly one of model="):
            ControlSearch(
                "s", knob_key="x", target=1.0, bounds=(0.0, 1.0)
            )

    def test_two_gauge_sources_are_rejected(self) -> None:
        """There is no sensible combination of both."""
        with pytest.raises(ValueError, match="exactly one of model="):
            ControlSearch(
                "s",
                knob_key="x",
                target=1.0,
                bounds=(0.0, 1.0),
                model=core_twin(),
                gauge_key="k_eff",
                evaluate=uniform_worth,
                depends_on=(),
            )

    def test_a_model_needs_a_gauge_key(self) -> None:
        """Otherwise there is no way to know what to read out of it."""
        with pytest.raises(ValueError, match="gauge_key= names the key"):
            ControlSearch(
                "s",
                knob_key="x",
                target=1.0,
                bounds=(0.0, 1.0),
                model=core_twin(),
            )

    def test_a_callable_must_declare_its_reads(self) -> None:
        """An undeclared key is never checked by the resolver."""
        with pytest.raises(ValueError, match="depends_on= is required"):
            ControlSearch(
                "s",
                knob_key="x",
                target=1.0,
                bounds=(0.0, 1.0),
                evaluate=uniform_worth,
            )

    @pytest.mark.parametrize("bounds", [(1.0, 0.0), (1.0, 1.0)])
    def test_degenerate_bounds_rejected(self, bounds) -> None:
        """A knob with no range to turn through."""
        with pytest.raises(ValueError, match="lower < upper"):
            critical_search(bounds=bounds)

    @pytest.mark.parametrize("tolerance", [0.0, -1.0])
    def test_a_non_positive_tolerance_is_rejected(self, tolerance) -> None:
        """It is a width, so zero can never be reached."""
        with pytest.raises(ValueError, match="tolerance must be > 0"):
            critical_search(tolerance=tolerance)

    @pytest.mark.parametrize("iterations", [0, -1])
    def test_a_non_positive_iteration_budget_is_rejected(
        self, iterations
    ) -> None:
        """Zero evaluations cannot find anything."""
        with pytest.raises(ValueError, match="max_iterations must be >= 1"):
            critical_search(max_iterations=iterations)

    @pytest.mark.parametrize("warm", [0.0, -0.1, 1.5])
    def test_an_out_of_range_warm_start_is_rejected(self, warm) -> None:
        """It is a fraction of the bound range."""
        with pytest.raises(ValueError, match="fraction of the bound range"):
            critical_search(warm_start=warm)

    def test_an_initial_outside_the_bounds_is_rejected(self) -> None:
        """It is published before the first solve, so it must be legal."""
        with pytest.raises(ValueError, match="outside the bounds"):
            critical_search(initial=2000.0)

    def test_following_the_initial_advice_constructs(self) -> None:
        """An initial within the bounds the message gives is accepted."""
        with pytest.raises(ValueError, match="Give an initial within") as caught:
            critical_search(initial=2000.0)
        bounds = re.search(r"bounds \(([^,]+), ([^)]+)\)", str(caught.value))
        lower, upper = (float(bound) for bound in bounds.groups())
        search = critical_search(initial=0.5 * (lower + upper))
        assert search.knob == pytest.approx(0.5 * (lower + upper))

    def test_the_initial_defaults_to_the_midpoint(self) -> None:
        """Something has to be published before the first finalize."""
        assert critical_search().knob == pytest.approx(480.0)


class TestContract:
    """What the component declares."""

    def test_it_requires_nothing(self) -> None:
        """The solve happens at finalize, which keeps it out of any cycle."""
        assert critical_search().requires == set()

    def test_it_provides_the_knob(self) -> None:
        """That is the point: the input becomes an output."""
        assert critical_search().provides == {"rod_position"}

    def test_the_saturation_flag_is_opt_in(self) -> None:
        """Worth wiring, but not forced into every context."""
        search = critical_search(saturation_key="rods_out")
        assert search.provides == {"rod_position", "rods_out"}

    def test_finalizes_from_is_inferred_from_the_model(self) -> None:
        """What the model needs but does not itself provide, less the knob."""
        search = critical_search(model=core_twin(poisoned=True))
        assert search.finalizes_from == {"poison_bias"}

    def test_a_self_contained_model_declares_nothing(self) -> None:
        """The knob is supplied by the search, so it is not a requirement."""
        assert critical_search().finalizes_from == set()

    def test_a_state_dependent_target_reaches_finalizes_from(self) -> None:
        """So the resolver checks the demand signal is produced."""
        search = critical_search(
            target=Interpolated("burnup", [0.0, 30.0], [1.0, 1.02])
        )
        assert search.finalizes_from == {"burnup"}

    def test_a_callable_declares_what_it_was_told(self) -> None:
        """Since its reads cannot be inspected."""
        search = ControlSearch(
            "uniform",
            knob_key="rod_position",
            target=9.45,
            bounds=ROD_SPAN,
            evaluate=uniform_worth,
            depends_on={"rho_critical"},
        )
        assert search.finalizes_from == {"rho_critical"}

    def test_an_unsatisfiable_model_read_fails_at_resolve(self) -> None:
        """The payoff of inferring finalizes_from rather than trusting it."""
        twin = Twin().add(critical_search(model=core_twin(poisoned=True)))
        with pytest.raises(MissingFinalizeKeysError, match="poison_bias"):
            twin.validate({})

    def test_repr_names_the_knob_and_gauge(self) -> None:
        """Both ends of the solve."""
        text = repr(critical_search())
        assert "rod_position" in text and "k_eff" in text


class TestCriticalSearch:
    """The case it exists for: what rod position makes k_eff = 1."""

    def test_it_finds_the_critical_position(self) -> None:
        """And the model really is critical there."""
        model = core_twin()
        search = critical_search(model=model)
        position = search.solve_now({})
        assert 0.0 < position < 960.0
        assert model.run({"rod_position": position})["k_eff"] == pytest.approx(
            1.0, abs=1e-9
        )

    def test_the_gauge_is_monotone_over_the_bounds(self) -> None:
        """The fixture has to be a well-posed search for the rest to mean anything."""
        model = core_twin()
        values = [
            model.run({"rod_position": p})["k_eff"]
            for p in (0.0, 240.0, 480.0, 720.0, 960.0)
        ]
        assert values == sorted(values)
        assert values[0] < 1.0 < values[-1]

    def test_a_different_target_gives_a_different_position(self) -> None:
        """Otherwise the target is decorative."""
        critical = critical_search().solve_now({})
        supercritical = critical_search(target=1.02).solve_now({})
        assert supercritical > critical

    def test_it_tracks_a_drifting_gauge(self) -> None:
        """Poison builds in, so the rods have to come out to stay critical."""
        model = core_twin(poisoned=True)
        search = critical_search(model=model, saturation_key="rods_out")
        twin = Twin().add(Poison()).add(search)
        positions = []
        for _ in range(6):
            positions.append(twin.step({})["rod_position"])
        # The first published value is the initial guess; the solves follow.
        assert positions[2:] == sorted(positions[2:])
        assert positions[-1] > positions[1]

    def test_the_tracked_position_is_critical_each_step(self) -> None:
        """Not merely increasing -- actually on target."""
        model = core_twin(poisoned=True)
        poison = Poison()
        search = critical_search(model=model)
        twin = Twin().add(poison).add(search)
        for _ in range(5):
            twin.step({})
        # The committed position solves against the bias at the last finalize.
        found = model.run(
            {"rod_position": search.knob, "poison_bias": poison.bias - poison.rate}
        )["k_eff"]
        assert found == pytest.approx(1.0, abs=1e-9)

    def test_it_reproduces_the_production_uniform_search(self) -> None:
        """The callable path, against the rod-worth curves it replaces."""
        search = ControlSearch(
            "uniform",
            knob_key="rod_position",
            target=9.45,
            bounds=ROD_SPAN,
            evaluate=uniform_worth,
            depends_on=(),
        )
        position = search.solve_now({})
        assert uniform_worth(position) == pytest.approx(9.45, abs=1e-9)


class TestTwoPhase:
    """execute publishes, finalize solves."""

    def test_execute_publishes_the_committed_knob(self) -> None:
        """Which before the first solve is the initial guess."""
        search = critical_search(initial=123.0)
        ctx = {}
        search.execute(ctx)
        assert ctx["rod_position"] == pytest.approx(123.0)

    def test_execute_is_repeatable(self) -> None:
        """It solves nothing, so a sweep cannot move it."""
        search = critical_search()
        search.solve_now({})
        committed = search.knob
        first, second = {}, {}
        search.execute(first)
        search.execute(second)
        assert first["rod_position"] == second["rod_position"] == committed

    def test_finalize_re_solves(self) -> None:
        """Once per step."""
        search = critical_search(initial=100.0)
        assert search.knob == pytest.approx(100.0)
        search.finalize_step({})
        assert search.knob != pytest.approx(100.0)

    def test_the_knob_lags_by_one_step(self) -> None:
        """The documented cost of keeping execute repeatable."""
        search = critical_search(initial=100.0)
        twin = Twin().add(search)
        assert twin.step({})["rod_position"] == pytest.approx(100.0)
        assert twin.step({})["rod_position"] != pytest.approx(100.0)

    def test_solve_now_seeds_a_consistent_start(self) -> None:
        """So a run need not begin from the midpoint."""
        search = critical_search()
        seeded = search.solve_now({})
        twin = Twin().add(search)
        assert twin.step({})["rod_position"] == pytest.approx(seeded)

    def test_it_stays_out_of_a_coupled_group(self) -> None:
        """Empty requires, so it cannot join a cycle."""
        model = core_twin(poisoned=True)
        twin = Twin().add(Poison()).add(critical_search(model=model))
        plan = twin.validate({})
        assert [step.name for step in plan] == ["critical_position", "poison"]


class TestSameStep:
    """same_step=True solves in execute, against the step's own state."""

    def test_it_requires_what_the_gauge_reads(self) -> None:
        """So the resolver orders it after them."""
        search = critical_search(model=core_twin(poisoned=True),
                                 same_step=True)
        assert search.requires == {"poison_bias"}
        assert search.finalizes_from == set()

    def test_a_state_dependent_target_is_required_too(self) -> None:
        """The target is read in execute as well."""
        target = Function(lambda ctx: ctx["demand"], depends_on={"demand"})
        search = critical_search(target=target, same_step=True)
        assert search.requires == {"demand"}

    def test_there_is_no_lag(self) -> None:
        """The first step already publishes a solved position."""
        search = critical_search(initial=100.0, same_step=True)
        solved = critical_search().solve_now({})
        twin = Twin().add(search)
        assert twin.step({})["rod_position"] == pytest.approx(solved)

    def test_each_step_is_critical_against_its_own_state(self) -> None:
        """A drifting poison is answered in the step it drifts."""
        model = core_twin(poisoned=True)
        search = critical_search(model=model, same_step=True,
                                 tolerance=1e-6)
        twin = Twin().add(Poison()).add(search)
        for _ in range(4):
            state = twin.step({})
            k = model.run({"rod_position": state["rod_position"],
                           "poison_bias": state["poison_bias"]})["k_eff"]
            assert k == pytest.approx(1.0, abs=1e-6)

    def test_execute_is_repeatable(self) -> None:
        """It reads only the context and the committed state."""
        search = critical_search(model=core_twin(poisoned=True),
                                 same_step=True)
        first = {"poison_bias": 1.0e-4}
        second = {"poison_bias": 1.0e-4}
        search.execute(first)
        search.execute(second)
        assert first["rod_position"] == second["rod_position"]
        assert search.knob == pytest.approx(480.0)  # nothing committed yet

    def test_finalize_commits_rather_than_re_solving(self) -> None:
        """The answer published is the one warm starts build on."""
        search = critical_search(same_step=True)
        ctx = {}
        search.execute(ctx)
        evaluations = search._pending[2]  # pylint: disable=protected-access
        search.finalize_step(ctx)
        assert search.knob == pytest.approx(ctx["rod_position"])
        assert search.evaluations == evaluations

    def test_it_is_ordered_after_what_it_reads(self) -> None:
        """No longer first in the plan, as the lagged search is."""
        model = core_twin(poisoned=True)
        twin = Twin().add(critical_search(model=model, same_step=True))
        twin.add(Poison())
        plan = twin.validate({})
        assert [step.name for step in plan] == ["poison", "critical_position"]

    def test_the_default_still_lags(self) -> None:
        """Opt-in, so a controller keeps its one step."""
        assert critical_search().same_step is False
        assert "same_step" not in repr(critical_search())
        assert "same_step" in repr(critical_search(same_step=True))


class TestSaturation:
    """A target the knob cannot reach is a real state, not an error."""

    def test_it_holds_at_the_nearer_bound(self) -> None:
        """Fully withdrawn and still short is the truthful answer."""
        search = critical_search(target=5.0, saturation_key="rods_out")
        assert search.solve_now({}) == pytest.approx(960.0)
        assert search.saturated is True

    def test_it_holds_at_the_low_bound_too(self) -> None:
        """The other direction: more negative than the rods can give."""
        search = critical_search(target=0.1)
        assert search.solve_now({}) == pytest.approx(0.0)
        assert search.saturated is True

    def test_the_flag_is_published(self) -> None:
        """So a downstream component can notice the target is not being met."""
        search = critical_search(target=5.0, saturation_key="rods_out")
        twin = Twin().add(search)
        twin.step({})
        assert twin.step({})["rods_out"] is True

    def test_the_flag_clears_when_the_target_returns(self) -> None:
        """Saturation is a state, not a latch."""
        search = critical_search(target=5.0)
        search.solve_now({})
        assert search.saturated is True
        search.target = critical_search().target  # back to 1.0
        search.solve_now({})
        assert search.saturated is False

    def test_strict_raises_instead(self) -> None:
        """For a model where an unreachable target means a bad setup."""
        search = critical_search(target=5.0, strict=True)
        with pytest.raises(TargetUnreachableError) as info:
            search.solve_now({})
        assert info.value.target == pytest.approx(5.0)
        assert info.value.bounds == ROD_SPAN

    def test_the_message_reports_the_achievable_span(self) -> None:
        """Which is what to widen the bounds against."""
        with pytest.raises(TargetUnreachableError) as info:
            critical_search(target=5.0, strict=True).solve_now({})
        assert "the gauge spans" in str(info.value)
        assert info.value.achieved[0] < info.value.achieved[1]


class TestWarmStart:
    """A narrow bracket around the last answer, with a safe fallback."""

    @staticmethod
    def _run(warm, steps=8):
        """Run a drifting search, returning (position, total evaluations)."""
        search = critical_search(
            model=core_twin(poisoned=True), warm_start=warm
        )
        twin = Twin().add(Poison()).add(search)
        total = 0
        for _ in range(steps):
            twin.step({})
            total += search.evaluations
        return search.knob, total

    def test_it_gives_the_same_answer(self) -> None:
        """An optimisation must not change the result."""
        warm, _ = self._run(0.05)
        cold, _ = self._run(None)
        assert warm == pytest.approx(cold, abs=1e-8)

    def test_it_costs_fewer_evaluations(self) -> None:
        """Measured, since evaluations are the expense."""
        _, warm_calls = self._run(0.05)
        _, cold_calls = self._run(None)
        assert warm_calls < cold_calls

    def test_it_falls_back_when_the_root_jumps_away(self) -> None:
        """Two wasted evaluations, then the full range -- not a wrong answer."""
        model = core_twin(poisoned=True)
        search = critical_search(model=model, warm_start=0.01)
        near = search.solve_now({"poison_bias": 0.0})
        # A large jump puts the root far outside the narrow bracket.
        far = search.solve_now({"poison_bias": 1.5e-3})
        assert abs(far - near) > 0.01 * 960.0
        assert model.run(
            {"rod_position": far, "poison_bias": 1.5e-3}
        )["k_eff"] == pytest.approx(1.0, abs=1e-9)

    def test_a_saturated_search_does_not_warm_start(self) -> None:
        """The last answer was a bound, which is no guide to the root."""
        search = critical_search(target=5.0, warm_start=0.05)
        search.solve_now({})
        assert search.saturated is True
        search.target = critical_search().target
        assert 0.0 < search.solve_now({}) < 960.0


class TestGaugeErrors:
    """When the model does not produce what was asked for."""

    def test_a_missing_gauge_key_is_reported(self) -> None:
        """Naming what the model did produce."""
        search = ControlSearch(
            "s",
            knob_key="rod_position",
            gauge_key="absent",
            target=1.0,
            bounds=ROD_SPAN,
            model=core_twin(),
        )
        with pytest.raises(KeyError, match="absent"):
            search.solve_now({})

    def test_trial_evaluations_do_not_advance_the_model(self) -> None:
        """The contract the whole approach rests on.

        The search runs the model many times per solve. If a trial run
        advanced state, every solve would corrupt the thing it is measuring.
        """
        stepped = []

        class FinalizeCounter(Component):
            """Counts finalize calls, which trial runs must not cause."""

            name = "counter"
            requires = {"rod_position"}
            provides = {"k_eff"}

            def execute(self, ctx) -> None:
                ctx["k_eff"] = 0.86 + 2.5e-4 * ctx["rod_position"]

            def finalize_step(self, ctx) -> None:
                stepped.append(1)

        search = ControlSearch(
            "s",
            knob_key="rod_position",
            gauge_key="k_eff",
            target=1.0,
            bounds=ROD_SPAN,
            model=Twin().add(FinalizeCounter()),
        )
        search.solve_now({})
        assert search.evaluations > 2
        assert stepped == []

    def test_a_target_met_exactly_at_a_bound_needs_no_search(self) -> None:
        """Both ends are checked before iterating, so this costs two calls."""
        for target, expected in ((0.0, 0.0), (1.0, 1.0)):
            search = ControlSearch(
                "s",
                knob_key="x",
                target=target,
                bounds=(0.0, 1.0),
                evaluate=lambda knob, state: knob,
                depends_on=(),
            )
            assert search.solve_now({}) == pytest.approx(expected)
            assert search.evaluations == 2
            assert search.saturated is False

    def test_a_warm_bracket_end_that_lands_exactly_is_taken(self) -> None:
        """The same two-call shortcut, inside the narrow bracket."""
        search = ControlSearch(
            "s",
            knob_key="x",
            target=0.5,
            bounds=(0.0, 1.0),
            evaluate=lambda knob, state: knob,
            depends_on=(),
            warm_start=0.1,
            initial=0.5,
        )
        # First solve lands on 0.5 exactly; the warm bracket is then
        # [0.4, 0.6] and the target is still 0.5, so it re-solves cheaply.
        assert search.solve_now({}) == pytest.approx(0.5)
        assert search.solve_now({}) == pytest.approx(0.5)
        assert search.evaluations <= 3

    @pytest.mark.parametrize("moved,expected", [(0.6, 0.6), (0.4, 0.4)])
    def test_a_warm_bracket_end_exactly_on_target_is_returned(
        self, moved, expected
    ) -> None:
        """When the root lands on either edge of the narrow bracket.

        Both edges are checked before iterating, so a target that moves by
        exactly the span costs two evaluations rather than a full solve.
        """
        search = ControlSearch(
            "s",
            knob_key="x",
            target=0.5,
            bounds=(0.0, 1.0),
            evaluate=lambda knob, state: knob,
            depends_on=(),
            warm_start=0.1,
            initial=0.5,
        )
        assert search.solve_now({}) == pytest.approx(0.5)
        search.target = as_parameter(moved)
        assert search.solve_now({}) == pytest.approx(expected)
        assert search.evaluations == 2


class TestEvaluationBudget:
    """Evaluations are the expense, so they are counted and not wasted."""

    @staticmethod
    def _counting(**kwargs):
        """A search over a counting gauge, plus the call log."""
        log = {"n": 0, "at": []}

        def gauge(knob, state):
            log["n"] += 1
            log["at"].append(round(knob, 9))
            return knob * 0.001 + state.get("bias", 0.0)

        kwargs.setdefault("warm_start", None)
        search = ControlSearch(
            "s", knob_key="k", target=0.5, bounds=(0.0, 1000.0),
            evaluate=gauge, depends_on=("bias",), **kwargs
        )
        return search, log

    def test_no_position_is_evaluated_twice(self) -> None:
        """The bounds were probed by the search and again by the solver.

        Two full model evaluations per solve, in a module whose whole reason
        for using Illinois over bisection is that evaluations are expensive.
        """
        search, log = self._counting()
        search.solve_now({"bias": 0.0})
        repeated = {
            position for position, count in Counter(log["at"]).items()
            if count > 1
        }
        assert repeated == set()

    def test_the_reported_count_is_the_real_one(self) -> None:
        """It is the documented handle for judging solve cost."""
        search, log = self._counting()
        search.solve_now({"bias": 0.0})
        assert search.evaluations == log["n"]

    def test_a_warm_hit_is_counted(self) -> None:
        """Including the two probes that established the narrow bracket."""
        search, log = self._counting(warm_start=0.05)
        search.solve_now({"bias": 0.0})
        log["n"] = 0
        search.solve_now({"bias": 0.0})
        assert search.evaluations == log["n"]

    def test_a_warm_miss_is_charged_for(self) -> None:
        """A miss wastes two probes, and the count must show them."""
        search, log = self._counting(warm_start=0.01)
        search.solve_now({"bias": 0.0})
        log["n"] = 0
        search.solve_now({"bias": 0.4})   # root jumps outside the span
        assert search.evaluations == log["n"]
        assert search.evaluations > 3     # the wasted probes are visible

    def test_supplied_endpoints_are_not_re_evaluated(self) -> None:
        """The mechanism the saving rests on."""
        seen = []

        def func(x):
            seen.append(x)
            return 2.0 * x - 1.0

        root, calls = solve_scalar(
            func, 0.0, 1.0, f_lower=-1.0, f_upper=1.0
        )
        assert root == pytest.approx(0.5)
        assert 0.0 not in seen and 1.0 not in seen
        assert calls == len(seen)

    def test_supplied_endpoints_give_the_same_root(self) -> None:
        """An optimisation must not change the answer."""
        plain, _ = solve_scalar(lambda x: x**3 - 0.3, 0.0, 1.0)
        supplied, _ = solve_scalar(
            lambda x: x**3 - 0.3, 0.0, 1.0, f_lower=-0.3, f_upper=0.7
        )
        assert plain == pytest.approx(supplied)

    def test_supplied_endpoints_survive_a_reversed_bracket(self) -> None:
        """The bracket may be given either way round, so the values swap too.

        Getting the swap wrong would pair f_lower with the upper end and
        report a spurious "no sign change".
        """
        root, _ = solve_scalar(
            lambda x: 2.0 * x - 1.0, 1.0, 0.0, f_lower=1.0, f_upper=-1.0
        )
        assert root == pytest.approx(0.5)

    def test_max_iterations_bounds_iterations_not_evaluations(self) -> None:
        """As documented: the two endpoints are extra."""
        with pytest.raises(SearchDidNotConvergeError) as info:
            solve_scalar(
                lambda x: math.exp(10.0 * x) - 5.0, 0.0, 1.0,
                tolerance=1e-30, max_iterations=3,
            )
        assert info.value.iterations == 5


class TestInferenceFollowsTheModel:
    """finalizes_from is derived on access, not snapshotted."""

    def test_a_component_added_later_is_still_declared(self) -> None:
        """A twin is built with chained add(), often after the search exists.

        Snapshotting at construction left finalizes_from stale, so the
        resolver stopped checking the new key and the failure moved to a
        MissingKeysError raised by the *inner* resolver inside a trial
        evaluation -- the late, misattributed failure the inference exists
        to prevent.
        """
        model = core_twin()
        search = critical_search(model=model)
        assert search.finalizes_from == set()

        class Needy(Component):
            """Wants a key from outside the model."""

            name = "needy"
            requires = {"coolant_temp"}
            provides = {"bias"}

            def execute(self, ctx) -> None:
                ctx["bias"] = ctx["coolant_temp"]

        model.add(Needy())
        assert search.finalizes_from == {"coolant_temp"}
        with pytest.raises(MissingFinalizeKeysError, match="coolant_temp"):
            Twin().add(search).validate({})

    def test_an_explicit_declaration_is_not_overridden(self) -> None:
        """A callable's declared keys are kept as given."""
        search = ControlSearch(
            "s", knob_key="k", target=1.0, bounds=(0.0, 1.0),
            evaluate=lambda knob, state: knob, depends_on={"rho_critical"},
        )
        assert search.finalizes_from == {"rho_critical"}
