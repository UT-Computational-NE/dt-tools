"""Tests for signal conditioning at the ends of a step.

The Kalman recursion is checked against a hand-worked two-step calculation and
against its own steady-state gain, rather than against itself. The framework
behaviour -- placement, ordering, and the two ways of getting it wrong -- is
checked through a real ``Twin``.
"""

import math
import random
from fractions import Fraction

import pytest

from dt_tools import (
    Component,
    Estimator,
    Filter,
    FilterCollisionError,
    FilterError,
    FilterKeyError,
    FilterReuseError,
    GapError,
    HoldLastGood,
    ScalarKalman,
    Twin,
)
from dt_tools.core.resolve import ConvergenceError, CoupledGroup


class Doubler(Component):
    """Consumes a seeded input, recording what it actually saw."""

    name = "doubler"
    requires = {"tc"}
    provides = {"scaled"}

    def __init__(self) -> None:
        self.seen: list[float] = []

    def execute(self, ctx) -> None:
        self.seen.append(ctx["tc"])
        ctx["scaled"] = 2.0 * ctx["tc"]


class Terminal(Component):
    """Produces a result nothing else consumes, recording what it finalized on."""

    name = "terminal"
    requires = {"scaled"}
    provides = {"power"}

    def __init__(self) -> None:
        self.finalized: list[float] = []

    def execute(self, ctx) -> None:
        ctx["power"] = 100.0 + ctx["scaled"]

    def finalize_step(self, ctx) -> None:
        self.finalized.append(ctx["power"])


class Producer(Component):
    """Publishes a key nothing consumes, for registration tests."""

    name = "producer"
    requires = set()
    provides = {"z"}

    def execute(self, ctx) -> None:
        ctx["z"] = 10.0


class Rom(Component):
    """One half of a feedback loop."""

    name = "rom"
    requires = {"feedback"}
    provides = {"power"}

    def execute(self, ctx) -> None:
        ctx["power"] = 1.0e6 * (1.0 + 0.3 * ctx["feedback"])


class Feedback(Component):
    """The other half."""

    name = "feedback"
    requires = {"power"}
    provides = {"feedback"}

    def execute(self, ctx) -> None:
        ctx["feedback"] = -1.0e-7 * (ctx["power"] - 1.0e6)


class Passthrough(Filter):
    """The value back, unchanged."""

    def estimate(self, value, ctx):
        return value


def feed(conditioner, samples):
    """Drive a filter through a step at a time, as the framework does.

    Condition the key, then commit once -- which is the whole lifecycle, and
    the only way to advance a filter now that conditioning is pure.
    """
    out = []
    for sample in samples:
        ctx = {conditioner.key: sample}
        conditioner.apply_to(ctx)
        out.append(ctx[conditioner.key])
        conditioner.commit_step()
    return out


def kalman_by_hand(measurements, *, process, measurement, initial):
    """The scalar recursion, written out longhand for comparison."""
    estimate, variance = None, initial
    out = []
    for z in measurements:
        if estimate is None:
            estimate = z
        else:
            predicted_variance = variance + process
            gain = predicted_variance / (predicted_variance + measurement)
            estimate = estimate + gain * (z - estimate)
            variance = (1.0 - gain) * predicted_variance
        out.append(estimate)
    return out


class TestScalarKalmanMath:
    """The recursion itself, against closed forms."""

    def test_first_sample_initialises_the_estimate(self) -> None:
        """There is nothing better to start from than the measurement."""
        kalman = ScalarKalman("x")
        assert feed(kalman, [7.5]) == pytest.approx([7.5])
        assert kalman.innovation == pytest.approx(0.0)

    def test_matches_a_hand_worked_sequence(self) -> None:
        """Longhand recursion, five samples, no shared code."""
        kalman = ScalarKalman(
            "x", process_variance=1e-2, measurement_variance=0.25,
            initial_variance=1.0,
        )
        samples = [10.0, 10.6, 9.4, 10.2, 9.9]
        got = feed(kalman, samples)
        want = kalman_by_hand(
            samples, process=1e-2, measurement=0.25, initial=1.0
        )
        assert got == pytest.approx(want, rel=1e-12)

    def test_the_gain_reaches_its_steady_state(self) -> None:
        """P converges to the fixed point of the Riccati recursion.

        For F = H = 1 the steady variance solves P = (P+Q)R/(P+Q+R), giving
        P = (-Q + sqrt(Q^2 + 4QR)) / 2.
        """
        process, measurement = 1e-2, 0.25
        kalman = ScalarKalman(
            "x", process_variance=process, measurement_variance=measurement
        )
        feed(kalman, [1.0] * 500)
        expected = (
            -process + (process**2 + 4.0 * process * measurement) ** 0.5
        ) / 2.0
        assert kalman.variance == pytest.approx(expected, rel=1e-9)

    def test_a_large_measurement_variance_smooths_harder(self) -> None:
        """Which is the knob, so it has to work in the stated direction."""
        trusting = ScalarKalman("x", measurement_variance=1e-4)
        sceptical = ScalarKalman("x", measurement_variance=1e4)
        for kalman in (trusting, sceptical):
            feed(kalman, [0.0])
        assert feed(trusting, [10.0])[0] > feed(sceptical, [10.0])[0]

    def test_it_rejects_noise(self) -> None:
        """The point of the exercise: variance down on a constant signal."""
        rng = random.Random(20260902)
        kalman = ScalarKalman(
            "x", process_variance=1e-5, measurement_variance=1.0
        )
        raw = [300.0 + rng.gauss(0.0, 2.0) for _ in range(500)]
        filtered = feed(kalman, raw)
        settled = slice(100, None)
        raw_spread = _spread(raw[settled])
        filtered_spread = _spread(filtered[settled])
        assert filtered_spread < 0.25 * raw_spread
        assert sum(filtered[settled]) / len(filtered[settled]) == pytest.approx(
            300.0, abs=0.5
        )

    def test_the_innovation_is_the_unpredicted_part(self) -> None:
        """z - H x^-, which is what tuning is read off."""
        kalman = ScalarKalman("x", process_variance=0.0, initial_variance=0.0)
        feed(kalman, [5.0, 8.0])
        assert kalman.innovation == pytest.approx(3.0)

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"process_variance": -1.0}, "process_variance must be >= 0"),
            ({"measurement_variance": 0.0}, "measurement_variance must be > 0"),
            ({"measurement_variance": -1.0}, "measurement_variance must be > 0"),
            ({"initial_variance": -1.0}, "initial_variance must be >= 0"),
        ],
    )
    def test_unusable_variances_rejected(self, kwargs, match) -> None:
        """A zero measurement variance is an infinite gain, not a strong prior."""
        with pytest.raises(ValueError, match=match):
            ScalarKalman("x", **kwargs)

    def test_a_filter_needs_a_key(self) -> None:
        """It conditions one, so it has to name it."""
        with pytest.raises(ValueError, match="needs a key"):
            ScalarKalman("")


def _spread(values):
    """Population standard deviation, without numpy."""
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


class TestPlacement:
    """Inferred from the provider map, never specified."""

    def test_inputs_go_before_and_computed_keys_at_their_producer(self) -> None:
        """The whole of the rule."""
        twin = (
            Twin()
            .add(Doubler())
            .add(Terminal())
            .add_filter(ScalarKalman("tc"))
            .add_filter(ScalarKalman("power"))
        )
        assert [f.key for f in twin.seeded_filters()] == ["tc"]
        # pylint: disable=protected-access
        by_provider = twin._filters_by_provider()
        assert {n: [f.key for f in fs] for n, fs in by_provider.items()} == {
            "terminal": ["power"]
        }

    def test_a_pre_filter_is_what_the_component_actually_saw(self) -> None:
        """Not merely cleaned on the way out -- consumed already conditioned."""
        doubler = Doubler()
        twin = (
            Twin().add(doubler).add(Terminal())
            .add_filter(ScalarKalman("tc", measurement_variance=4.0))
        )
        rng = random.Random(11)
        for _ in range(20):
            twin.step({"tc": 300.0 + rng.gauss(0.0, 5.0)})
        # The raw stream has a spread of about 5; the consumed one is smoother.
        assert _spread(doubler.seen[5:]) < 2.0
        assert sum(doubler.seen[5:]) / len(doubler.seen[5:]) == pytest.approx(
            300.0, abs=2.0
        )

    def test_a_computed_key_is_conditioned_where_it_is_produced(self) -> None:
        """And the caller sees the conditioned value."""
        twin = (
            Twin().add(Doubler()).add(Terminal())
            .add_filter(ScalarKalman("power", measurement_variance=4.0))
        )
        rng = random.Random(12)
        published = []
        for _ in range(30):
            published.append(twin.step({"tc": 300.0 + rng.gauss(0.0, 5.0)})["power"])
        assert _spread(published[10:]) < 4.0

    def test_registration_order_is_preserved(self) -> None:
        """Two filters on one key compose in the order given, not reversed."""

        class Add(Filter):
            """Adds a constant."""

            def __init__(self, key, amount):
                super().__init__(key)
                self.amount = amount

            def estimate(self, value, ctx):
                return value + self.amount

        class Scale(Filter):
            """Multiplies by a constant. Does not commute with Add."""

            def __init__(self, key, factor):
                super().__init__(key)
                self.factor = factor

            def estimate(self, value, ctx):
                return value * self.factor

        add_then_scale = (
            Twin().add(Doubler())
            .add_filter(Add("tc", 1.0)).add_filter(Scale("tc", 10.0))
        )
        scale_then_add = (
            Twin().add(Doubler())
            .add_filter(Scale("tc", 10.0)).add_filter(Add("tc", 1.0))
        )
        assert add_then_scale.step({"tc": 5.0})["tc"] == pytest.approx(60.0)
        assert scale_then_add.step({"tc": 5.0})["tc"] == pytest.approx(51.0)

    def test_diagnostics_are_published(self) -> None:
        """So the tuning can be watched."""
        twin = Twin().add(Doubler()).add_filter(ScalarKalman("tc"))
        ctx = twin.step({"tc": 300.0})
        assert "tc_variance" in ctx
        assert "tc_innovation" in ctx

    def test_declared_diagnostic_keys_match_what_is_written(self) -> None:
        """The declaration is what the collision check trusts."""
        kalman = ScalarKalman("tc")
        feed(kalman, [1.0])
        assert set(kalman.diagnostics()) == set(kalman.diagnostic_keys)


class TestOrderingWithinAStep:
    """Filters before finalize, and outside the iteration."""

    def test_finalize_sees_the_filtered_value(self) -> None:
        """Advancing state on the raw value would carry the noise forever."""
        terminal = Terminal()
        twin = (
            Twin().add(Doubler()).add(terminal)
            .add_filter(ScalarKalman("power", measurement_variance=4.0))
        )
        rng = random.Random(13)
        for _ in range(10):
            ctx = twin.step({"tc": 300.0 + rng.gauss(0.0, 5.0)})
        assert terminal.finalized[-1] == pytest.approx(ctx["power"])

    def test_run_conditions_but_does_not_advance(self) -> None:
        """A filter is part of the model, so run must apply it.

        A run that skipped conditioning would not be evaluating the model
        that was built -- an in-loop filter changes the fixed point a group
        settles on. What run must not do is *advance* the filter, and that
        holds because estimate() is pure.
        """
        kalman = ScalarKalman("tc", measurement_variance=0.5)
        twin = Twin().add(Doubler()).add_filter(kalman)
        twin.step({"tc": 300.0})            # commit an estimate of 300
        committed = kalman.variance

        ctx = twin.run({"tc": 900.0})
        assert ctx["tc"] != 900.0           # conditioned
        assert 300.0 < ctx["tc"] < 900.0    # towards the measurement
        assert kalman.variance == committed  # but not advanced

    def test_run_conditions_a_computed_key_too(self) -> None:
        """The asymmetry this replaces: seeded conditioned, computed not.

        An earlier revision applied only the seeded pass in run(), so a run
        returned a context where inputs were conditioned and results were
        raw. The test that was supposed to catch that used a seeded key, so
        it passed while the computed case did the opposite.
        """

        class Jumps(Component):
            """Emits 100, then 200 once a step has been taken."""

            name = "jumps"
            requires = set()
            provides = {"power"}

            def __init__(self):
                self.value = 100.0

            def execute(self, ctx):
                ctx["power"] = self.value

            def finalize_step(self, ctx):
                self.value = 200.0

        kalman = ScalarKalman("power", measurement_variance=0.5)
        twin = Twin().add(Jumps()).add_filter(kalman)
        twin.step({})
        committed = kalman.variance
        ctx = twin.run({})
        assert ctx["power"] != pytest.approx(200.0)
        assert kalman.variance == committed

    def test_filters_do_not_disturb_a_coupled_group(self) -> None:
        """Both passes are outside the loop, so the fixed point is unmoved."""
        plain = Twin().add(Rom()).add(Feedback()).set_initial("feedback", 0.0)
        expected = plain.step({})["power"]

        class Report(Component):
            """A terminal key, safe to filter."""

            name = "report"
            requires = {"power"}
            provides = {"report"}

            def execute(self, ctx) -> None:
                ctx["report"] = ctx["power"]

        filtered = (
            Twin().add(Rom()).add(Feedback()).add(Report())
            .set_initial("feedback", 0.0)
            .add_filter(ScalarKalman("report"))
        )
        assert filtered.step({})["power"] == expected

    def test_a_twin_with_no_filters_is_unchanged(self) -> None:
        """The passes are no-ops, so nothing pays for the feature."""
        twin = Twin().add(Doubler()).add(Terminal())
        assert twin.seeded_filters() == []
        assert twin.step({"tc": 5.0})["power"] == pytest.approx(110.0)

    def test_clear_drops_the_filters_too(self) -> None:
        """Otherwise a cleared twin keeps conditioning keys it no longer has."""
        twin = Twin().add(Doubler()).add_filter(ScalarKalman("tc"))
        twin.clear()
        assert twin.filters == []


class TestWiringErrors:
    """The two silent failures, made loud."""

    def test_a_key_nothing_provides_or_seeds_is_rejected(self) -> None:
        """add_filter on a typo is otherwise a no-op that looks fine."""
        twin = Twin().add(Doubler()).add_filter(ScalarKalman("powr"))
        with pytest.raises(FilterKeyError, match="nothing to filter") as info:
            twin.step({"tc": 1.0})
        assert info.value.key == "powr"
        assert "spelling" in str(info.value)

    def test_a_seeded_key_is_accepted_from_inputs(self) -> None:
        """Seeding via step() counts, not just via set_initial."""
        twin = Twin().add(Doubler()).add_filter(ScalarKalman("tc"))
        twin.step({"tc": 1.0})

    def test_a_seeded_key_is_accepted_from_initial_data(self) -> None:
        """And the other way of seeding."""
        twin = (
            Twin().add(Doubler()).set_initial("tc", 1.0)
            .add_filter(ScalarKalman("tc"))
        )
        twin.step({})

    def test_a_finalize_only_consumer_is_fine(self) -> None:
        """finalize_step runs after the filter, so it sees the good value.

        The distinction matters: `requires` is too early, `finalizes_from` is
        not, and a check that conflated them would forbid the common case.
        """
        class Logger(Component):
            """Reads power only at finalize."""

            name = "logger"
            requires = set()
            provides = set()
            finalizes_from = {"power"}

            def __init__(self) -> None:
                self.seen: list[float] = []

            def execute(self, ctx) -> None:
                pass

            def finalize_step(self, ctx) -> None:
                self.seen.append(ctx["power"])

        logger = Logger()
        twin = (
            Twin().add(Doubler()).add(Terminal()).add(logger)
            .add_filter(ScalarKalman("power", measurement_variance=4.0))
        )
        rng = random.Random(14)
        for _ in range(10):
            ctx = twin.step({"tc": 300.0 + rng.gauss(0.0, 5.0)})
        assert logger.seen[-1] == pytest.approx(ctx["power"])

    def test_a_diagnostic_colliding_with_an_output_is_rejected(self) -> None:
        """One would silently overwrite the other."""
        class Clash(Component):
            """Provides the key ScalarKalman uses for its variance."""

            name = "clash"
            requires = set()
            provides = {"tc_variance"}

            def execute(self, ctx) -> None:
                ctx["tc_variance"] = 1.0

        twin = (
            Twin().add(Doubler()).add(Clash())
            .add_filter(ScalarKalman("tc"))
        )
        with pytest.raises(FilterCollisionError) as info:
            twin.step({"tc": 1.0})
        assert info.value.key == "tc_variance"
        assert "clash" in info.value.owner

    def test_validate_reports_the_same_errors(self) -> None:
        """Caught before anything runs, like every other wiring mistake."""
        twin = Twin().add(Doubler()).add_filter(ScalarKalman("powr"))
        with pytest.raises(FilterKeyError):
            twin.validate({"tc": 1.0})


class TestEstimator:
    """The component-shaped filter, for a key the plan consumes."""

    @staticmethod
    def _twin(**kwargs):
        """A noisy ROM whose power feeds back, with an estimator between."""

        class RawRom(Component):
            """Publishes a raw measurement nothing consumes directly."""

            name = "rom"
            requires = {"feedback"}
            provides = {"power_rom"}

            def execute(self, ctx) -> None:
                ctx["power_rom"] = 1.0e6 * (1.0 + 0.3 * ctx["feedback"])

        class Loop(Component):
            """Consumes the estimate, not the raw value."""

            name = "loop"
            requires = {"power"}
            provides = {"feedback"}

            def execute(self, ctx) -> None:
                ctx["feedback"] = -1.0e-7 * (ctx["power"] - 1.0e6)

        initial = kwargs.pop("initial", 1.0e6)
        kwargs.setdefault("measurement_variance", 0.5)
        estimator = Estimator(
            "kf",
            ScalarKalman("power_rom", **kwargs),
            estimate_key="power",
            initial=initial,
        )
        twin = (
            Twin().add(RawRom()).add(Loop()).add(estimator)
            .set_initial("feedback", 0.0)
        )
        return twin, estimator

    def test_it_declares_the_two_phase_split(self) -> None:
        """Nothing required; the measurement is read at finalize."""
        _, estimator = self._twin()
        assert estimator.requires == set()
        assert estimator.finalizes_from == {"power_rom"}
        assert "power" in estimator.provides

    def test_it_dissolves_the_cycle(self) -> None:
        """The real payoff: no coupled group survives.

        ``requires`` is empty and the measurement arrives through
        ``finalizes_from``, which creates no edge -- the same mechanism that
        keeps xenon out of the flux loop.
        """
        twin, _ = self._twin()
        plan = twin.validate({})
        assert not any(isinstance(step, CoupledGroup) for step in plan)
        assert [step.name for step in plan] == ["kf", "loop", "rom"]

    def test_execute_is_repeatable(self) -> None:
        """It publishes committed state and folds nothing in."""
        _, estimator = self._twin()
        first, second = {}, {}
        estimator.execute(first)
        estimator.execute(second)
        assert first["power"] == second["power"]
        assert estimator.conditioner.innovation == 0.0

    def test_only_finalize_folds_the_measurement_in(self) -> None:
        """Sweeps do not move the estimate; a finalize does.

        This is the property that makes it safe beside a cycle: however many
        times ``execute`` is called, the estimate is the committed one.
        """
        _, estimator = self._twin(measurement_variance=1.0)
        estimator.finalize_step({"power_rom": 1.0e6})   # initialises
        committed = estimator.estimate

        ctx = {}
        for _ in range(5):
            estimator.execute(ctx)
        assert estimator.estimate == committed
        assert ctx["power"] == committed

        estimator.finalize_step({"power_rom": 2.0e6})
        assert estimator.estimate != committed
        assert committed < estimator.estimate < 2.0e6

    def test_it_publishes_the_initial_estimate_first(self) -> None:
        """execute runs before any finalize, so something must be there."""
        _, estimator = self._twin(initial=1.234e6)
        ctx = {}
        estimator.execute(ctx)
        assert ctx["power"] == pytest.approx(1.234e6)

    def test_it_smooths_a_noisy_loop(self) -> None:
        """End to end, through the resolver."""
        twin, estimator = self._twin(
            process_variance=1e-4, measurement_variance=1.0
        )
        for _ in range(50):
            ctx = twin.step({})
        assert ctx["power"] == pytest.approx(1.0e6, rel=1e-3)
        assert estimator.conditioner.variance > 0.0

    def test_the_estimate_lags_by_one_step(self) -> None:
        """The documented cost of breaking the cycle."""
        _, estimator = self._twin(
            initial=0.0, measurement_variance=1.0
        )
        ctx = {}
        estimator.execute(ctx)
        assert ctx["power"] == 0.0
        estimator.finalize_step({"power_rom": 5.0})
        estimator.execute(ctx)
        assert ctx["power"] == pytest.approx(5.0)

    def test_diagnostics_are_published(self) -> None:
        """The filter's own, named after the key it reads.

        The filter names them, so wrapping it does not rename them -- which
        keeps a filter's diagnostics identical in either role.
        """
        _, estimator = self._twin()
        keys = estimator.conditioner.diagnostic_keys
        assert keys == {"power_rom_variance", "power_rom_innovation"}
        assert keys <= estimator.provides
        ctx = {}
        estimator.execute(ctx)
        assert set(ctx) == {"power"} | keys

    @pytest.mark.parametrize(
        "name,estimate_key,match",
        [
            ("", "x", "needs a name"),
            ("kf", "", "needs an estimate_key"),
            ("kf", "z", "publishes a different key"),
        ],
    )
    def test_bad_wiring_rejected(self, name, estimate_key, match) -> None:
        """Including the in-place case, which should be a plain filter."""
        with pytest.raises(ValueError, match=match):
            Estimator(name, ScalarKalman("z"), estimate_key=estimate_key)

    def test_it_must_be_given_a_filter(self) -> None:
        """It composes one rather than being subclassed, so this is the wiring."""
        with pytest.raises(TypeError, match="must be a Filter"):
            Estimator("kf", "not a filter", estimate_key="x")

    def test_the_measurement_key_comes_from_the_filter(self) -> None:
        """One place names it, so the two cannot disagree."""
        estimator = Estimator(
            "kf", ScalarKalman("power_rom"), estimate_key="power"
        )
        assert estimator.measurement_key == "power_rom"

    def test_repr_names_both_keys(self) -> None:
        """What it measures and what it publishes."""
        _, estimator = self._twin()
        assert "power_rom" in repr(estimator)
        assert "power" in repr(estimator)


class TestCustomFilter:
    """The base class is usable without the Kalman machinery."""

    def test_a_subclass_only_implements_estimate(self) -> None:
        """The template method, as elsewhere in the package."""

        class Clamp(Filter):
            """Holds a value inside a band."""

            def __init__(self, key, low, high):
                super().__init__(key)
                self.low, self.high = low, high

            def estimate(self, value, ctx):
                return max(self.low, min(self.high, value))

        twin = Twin().add(Doubler()).add_filter(Clamp("tc", 0.0, 350.0))
        assert twin.step({"tc": 900.0})["tc"] == pytest.approx(350.0)
        assert twin.step({"tc": -5.0})["tc"] == pytest.approx(0.0)

    def test_a_filter_may_read_the_rest_of_the_context(self) -> None:
        """update() is handed the whole state, not just the value."""

        class Scaled(Filter):
            """Scales by another key."""

            def estimate(self, value, ctx):
                return value * ctx["gain"]

        twin = Twin().add(Doubler()).add_filter(Scaled("tc"))
        assert twin.step({"tc": 3.0, "gain": 4.0})["tc"] == pytest.approx(12.0)

    @pytest.mark.parametrize(
        ("sample", "saved"),
        [
            (-10**400, -math.inf),
            (10**400, math.inf),
            (10**20, 1e20),
            (5, 5.0),
            (Fraction(1, 4), 0.25),
        ],
    )
    def test_a_real_last_input_is_saved_as_a_float(self, sample, saved) -> None:
        """±inf past a float's range, so a checkpoint can always hold it."""

        passthrough = Passthrough("tc")
        Twin().add_filter(passthrough).step({"tc": sample})
        last_input = passthrough.state_dict()["last_input"]
        assert type(last_input) is float  # pylint: disable=unidiomatic-typecheck
        assert last_input == saved

    def test_a_bool_last_input_is_saved_as_a_bool(self) -> None:
        """A bool is a Real to Python, but not a number to save as one."""

        passthrough = Passthrough("flag")
        Twin().add_filter(passthrough).step({"flag": True})
        assert passthrough.state_dict()["last_input"] is True

    def test_the_base_class_cannot_be_instantiated(self) -> None:
        """estimate is abstract."""
        with pytest.raises(TypeError):
            Filter("x")  # pylint: disable=abstract-class-instantiated

    def test_any_filter_works_as_an_estimator(self) -> None:
        """The point of composing rather than subclassing.

        A filter written for in-place use needs no extra work, no second
        class and no duplicated state to serve as a component too.
        """

        class RunningMean(Filter):
            """The smallest useful stateful filter."""

            def __init__(self, key):
                super().__init__(key)
                self.total, self.count = 0.0, 0

            def estimate(self, value, ctx):
                total, count = self.total + float(value), self.count + 1
                return total / count

            def commit(self, value):
                self.total += float(value)
                self.count += 1

        mean = Estimator("mean", RunningMean("z"), estimate_key="x")
        assert mean.provides == {"x"}          # no diagnostics declared
        assert mean.conditioner.diagnostics() == {}

        class Noisy(Component):
            """Publishes something to average."""

            name = "noisy"
            requires = set()
            provides = {"z"}

            def __init__(self):
                self.n = 0

            def execute(self, ctx):
                ctx["z"] = float(self.n)

            def finalize_step(self, ctx):
                self.n += 1

        twin = Twin().add(Noisy()).add(mean)
        for _ in range(4):
            ctx = twin.step({})
        assert mean.estimate == pytest.approx(1.5)   # mean of 0,1,2,3
        assert ctx["x"] == pytest.approx(1.0)        # lagged by one step

    def test_the_same_filter_object_serves_both_roles(self) -> None:
        """In place via add_filter, or as a component via Estimator."""
        in_place = ScalarKalman("z", measurement_variance=0.5)
        assert isinstance(in_place, Filter)
        wrapped = Estimator("kf", in_place, estimate_key="x")
        assert wrapped.conditioner is in_place

    def test_filter_repr_names_the_key(self) -> None:
        """Enough to identify it in a traceback."""
        assert repr(ScalarKalman("detector")) == "ScalarKalman('detector')"


class NoisyRom(Component):
    """Power from reactivity, with noise that changes once per step.

    The loop gain works out to -0.315, so the cycle contracts unaided: any
    convergence trouble is the filter's doing, not the model's.
    """

    name = "rom"
    requires = {"rho"}
    provides = {"power"}

    def __init__(self, seed=4, sigma=3.0e4) -> None:
        self.rng = random.Random(seed)
        self.sigma = sigma
        self.noise = 0.0
        self.sweeps = 0

    def execute(self, ctx) -> None:
        self.sweeps += 1
        ctx["power"] = 1.0e6 * (1.0 + 3.0 * ctx["rho"]) + self.noise

    def finalize_step(self, ctx) -> None:
        self.noise = self.rng.gauss(0.0, self.sigma)


class Conduction(Component):
    """Temperature from power -- the consumer inside the loop."""

    name = "conduction"
    requires = {"power"}
    provides = {"temp"}

    def __init__(self) -> None:
        self.seen: list[float] = []

    def execute(self, ctx) -> None:
        self.seen.append(ctx["power"])
        ctx["temp"] = 293.15 + 1.0e-3 * ctx["power"]


class Doppler(Component):
    """Reactivity from temperature, closing the cycle."""

    name = "doppler"
    requires = {"temp"}
    provides = {"rho"}

    def execute(self, ctx) -> None:
        ctx["rho"] = -1.05e-4 * (ctx["temp"] - 293.15)


class TestFilteringInsideALoop:
    """A key produced *and* consumed inside the plan.

    The case that matters in practice: a noisy reconstructed power that a
    thermal solve reads and whose feedback returns to the power. Conditioning
    it after the plan would be pointless, so it is conditioned where it is
    produced -- on every sweep -- and the group converges on the filtered
    value.
    """

    @staticmethod
    def _twin(filtered, **kwargs):
        """The cycle, optionally with a filter on the mid-loop key."""
        rom, conduction = NoisyRom(), Conduction()
        twin = (
            Twin().add(rom).add(conduction).add(Doppler())
            .set_initial_data({"rho": 0.0, "temp": 293.15})
        )
        if filtered:
            kwargs.setdefault("process_variance", 1e-3)
            kwargs.setdefault("measurement_variance", 0.5)
            twin.add_filter(ScalarKalman("power", **kwargs))
        return twin, rom, conduction

    def test_the_key_really_is_inside_a_cycle(self) -> None:
        """The premise: without it, none of the rest means anything."""
        twin, _, _ = self._twin(filtered=True)
        plan = twin.validate({})
        assert len(plan) == 1
        assert isinstance(plan[0], CoupledGroup)
        assert set(plan[0].names) == {"rom", "conduction", "doppler"}
        assert "power" in {
            key for c in plan[0].components for key in c.provides
        }

    def test_the_group_converges(self) -> None:
        """No ConvergenceError, which is the thing I had assumed impossible."""
        twin, _, _ = self._twin(filtered=True)
        for _ in range(20):
            twin.step({})

    def test_it_converges_no_slower_than_unfiltered(self) -> None:
        """It is in fact faster: a gain below one damps the feedback.

        Sweeps are counted by the producer, which runs once per sweep.
        """
        plain_twin, plain_rom, _ = self._twin(filtered=False)
        filtered_twin, filtered_rom, _ = self._twin(filtered=True)
        for _ in range(20):
            plain_twin.step({})
            filtered_twin.step({})
        assert filtered_rom.sweeps < plain_rom.sweeps

    def test_the_consumer_sees_the_filtered_value(self) -> None:
        """Not the raw one -- which is the whole point of being in-loop."""
        twin, _, conduction = self._twin(filtered=True)
        for _ in range(30):
            ctx = twin.step({})
        assert conduction.seen[-1] == pytest.approx(ctx["power"])

    def test_it_actually_reduces_the_noise(self) -> None:
        """A filter that converges but does not filter would be worthless."""
        plain_twin, _, _ = self._twin(filtered=False)
        filtered_twin, _, _ = self._twin(filtered=True)
        plain, filtered = [], []
        for _ in range(40):
            plain.append(plain_twin.step({})["power"])
            filtered.append(filtered_twin.step({})["power"])
        assert _spread(filtered[10:]) < 0.4 * _spread(plain[10:])

    def test_the_filter_is_frozen_during_the_sweeps(self) -> None:
        """Which is what makes a fixed point exist.

        estimate() runs once per sweep and must give the same answer each
        time for the same input; commit() runs once per step.
        """
        commits = []

        class Counting(ScalarKalman):
            """Records every commit."""

            def commit(self, value):
                commits.append(value)
                super().commit(value)

        rom, conduction = NoisyRom(), Conduction()
        twin = (
            Twin().add(rom).add(conduction).add(Doppler())
            .set_initial_data({"rho": 0.0, "temp": 293.15})
            .add_filter(Counting("power", measurement_variance=0.5))
        )
        twin.step({})
        assert rom.sweeps > 1          # the group really did iterate
        assert len(commits) == 1       # and the filter advanced once

    def test_a_stateless_filter_needs_no_commit(self) -> None:
        """A clamp or a unit change is safe in-loop with no extra work."""

        class Cap(Filter):
            """Holds the value below a ceiling."""

            def __init__(self, key, ceiling):
                super().__init__(key)
                self.ceiling = ceiling

            def estimate(self, value, ctx):
                return min(self.ceiling, value)

        rom, conduction = NoisyRom(sigma=0.0), Conduction()
        twin = (
            Twin().add(rom).add(conduction).add(Doppler())
            .set_initial_data({"rho": 0.0, "temp": 293.15})
            .add_filter(Cap("power", 5.0e5))
        )
        ctx = twin.step({})
        assert ctx["power"] == pytest.approx(5.0e5)
        assert conduction.seen[-1] == pytest.approx(5.0e5)


class TestRegistrationHazards:
    """Silent overwrites and double advances, made loud."""

    def test_one_filter_in_two_roles_is_rejected(self) -> None:
        """It would be advanced twice per step, halving its time constant.

        Caught by identity, so two separate instances of the same class are
        fine -- it is sharing one object's state between roles that means
        nothing.
        """

        class Counting(Filter):
            """Stateful with no diagnostics, so no collision to trip on."""

            def __init__(self, key):
                super().__init__(key)
                self.commits = 0

            def estimate(self, value, ctx):
                return value

            def commit(self, value):
                self.commits += 1

        shared = Counting("z")
        twin = (
            Twin().add(Producer())
            .add(Estimator("est", shared, estimate_key="x"))
            .add_filter(shared)
        )
        with pytest.raises(FilterReuseError) as info:
            twin.step({})
        assert info.value.key == "z"
        assert info.value.component == "est"
        assert shared.commits == 0

    def test_two_instances_in_the_two_roles_are_fine(self) -> None:
        """The legitimate shape, which the identity check must not forbid."""
        twin = (
            Twin().add(Producer())
            .add(Estimator("est", ScalarKalman("z"), estimate_key="x"))
            .add_filter(ScalarKalman("z"))
        )
        with pytest.raises(FilterCollisionError):
            twin.step({})   # their diagnostics collide, which is a real clash

    def test_two_instances_with_distinct_diagnostics_coexist(self) -> None:
        """Distinct names, so nothing overwrites anything."""

        class Quiet(Filter):
            """No diagnostics at all."""

            def estimate(self, value, ctx):
                return value

        twin = (
            Twin().add(Producer())
            .add(Estimator("est", Quiet("z"), estimate_key="x"))
            .add_filter(Quiet("z"))
        )
        twin.step({})

    def test_a_diagnostic_colliding_with_a_seeded_input_is_rejected(self) -> None:
        """The check looked only at component outputs before."""
        twin = (
            Twin().add(Doubler())
            .set_initial_data({"tc": 5.0, "tc_variance": 99.0})
            .add_filter(ScalarKalman("tc"))
        )
        with pytest.raises(FilterCollisionError) as info:
            twin.step({})
        assert info.value.key == "tc_variance"
        assert "seeded inputs" in info.value.owner

    def test_two_filters_sharing_a_diagnostic_are_rejected(self) -> None:
        """Two Kalmans on one key name their diagnostics identically."""
        twin = (
            Twin().add(Doubler()).set_initial("tc", 5.0)
            .add_filter(ScalarKalman("tc", measurement_variance=0.1))
            .add_filter(ScalarKalman("tc", measurement_variance=100.0))
        )
        with pytest.raises(FilterCollisionError) as info:
            twin.step({})
        assert "the filter on 'tc'" in info.value.owner

    def test_stateless_filters_still_compose_on_one_key(self) -> None:
        """Chaining a clamp and a scale is legitimate and must stay so."""

        class Add(Filter):
            """Adds a constant, publishing nothing."""

            def __init__(self, key, amount):
                super().__init__(key)
                self.amount = amount

            def estimate(self, value, ctx):
                return value + self.amount

        twin = (
            Twin().add(Doubler()).set_initial("tc", 5.0)
            .add_filter(Add("tc", 1.0)).add_filter(Add("tc", 10.0))
        )
        assert twin.step({})["tc"] == pytest.approx(16.0)

    def test_run_validates_filters_too(self) -> None:
        """It applies them now, so it must check them."""
        twin = Twin().add(Doubler()).add_filter(ScalarKalman("powr"))
        with pytest.raises(FilterKeyError):
            twin.run({"tc": 1.0})

    def test_an_amplifying_filter_can_break_convergence(self) -> None:
        """The documented caveat, pinned so the claim stays honest.

        The gain the loop sees is P'H/(H^2 P' + R). At the default H = 1 it is
        below one and damps. With H small and R small it exceeds one -- 9.1 at
        H = 0.1, R = 1e-3 -- and amplifies, which can stop a group converging
        that converged unaided.
        """
        amplifying = ScalarKalman(
            "power", observation=0.1, measurement_variance=1e-3,
            process_variance=1e-3,
        )
        amplifying.commit(1.0)
        gain = amplifying.estimate(2.0, {}) - amplifying.estimate(1.0, {})
        assert gain > 1.0

        rom, conduction = NoisyRom(sigma=0.0), Conduction()
        twin = (
            Twin().add(rom).add(conduction).add(Doppler())
            .set_initial_data({"rho": 0.0, "temp": 293.15})
            .add_filter(amplifying)
        )
        with pytest.raises(ConvergenceError):
            for _ in range(3):
                twin.step({})

    def test_the_default_observation_damps(self) -> None:
        """The other side of the caveat: H = 1 is safe in place."""
        damping = ScalarKalman("power", measurement_variance=0.5)
        damping.commit(1.0)
        gain = damping.estimate(2.0, {}) - damping.estimate(1.0, {})
        assert 0.0 < gain < 1.0


class TestHoldLastGood:
    """A bad sample replaced by the last good value of its key."""

    def test_a_bad_sample_takes_the_last_good_value(self) -> None:
        """The good samples on either side pass through untouched."""
        assert feed(HoldLastGood("power", above=0.0), [50.0, 0.0, 51.0]) == [
            50.0, 50.0, 51.0
        ]

    @pytest.mark.parametrize(
        "bad",
        [None, "", "   ", float("nan"), float("inf"), float("-inf"),
         -1.0, 0.0, 100.0, 120.0],
        ids=["none", "empty", "blank", "nan", "inf", "-inf", "negative",
             "equal-to-above", "equal-to-below", "past-below"],
    )
    def test_each_kind_of_bad_sample_is_held(self, bad) -> None:
        """Missing, not finite, or out of range -- and the bounds are strict."""
        hold = HoldLastGood("power", above=0.0, below=100.0)
        assert feed(hold, [50.0, bad]) == [50.0, 50.0]

    def test_an_int_too_large_for_a_float_is_held(self) -> None:
        """It has no finite float, so it is out of range like inf."""
        assert feed(HoldLastGood("power"), [50.0, 10**400]) == [50.0, 50.0]

    def test_a_good_sample_passes_through_as_a_float(self) -> None:
        """An int from a reader comes out as a float."""
        out = feed(HoldLastGood("power"), [50])
        assert out == [50.0]
        assert isinstance(out[0], float)

    @pytest.mark.parametrize(
        "wrong", ["NA", "50.0", True, [50.0]], ids=["NA", "numeric-string",
                                                    "bool", "list"]
    )
    def test_a_value_that_is_not_a_number_is_a_wiring_mistake(
        self, wrong
    ) -> None:
        """Not a gap: nothing about it is a missing measurement."""
        hold = HoldLastGood("power")
        feed(hold, [50.0])
        with pytest.raises(TypeError, match="'power'"):
            feed(hold, [wrong])

    @staticmethod
    def _held(hold, samples):
        """``{key}_held`` at each step, as the framework publishes it."""
        counts = []
        for sample in samples:
            ctx = {hold.key: sample}
            hold.apply_to(ctx)
            counts.append(ctx[f"{hold.key}_held"])
            hold.commit_step()
        return counts

    def test_the_held_count_is_for_the_current_step(self) -> None:
        """0 for a good sample, then 1, 2, 3 across a gap, then back to 0."""
        nan = float("nan")
        hold = HoldLastGood("power", above=0.0)
        assert self._held(hold, [50.0, nan, None, 0.0, 51.0, 52.0]) == [
            0, 1, 2, 3, 0, 0
        ]
        assert hold.diagnostic_keys == {"power_held"}

    def test_a_gap_longer_than_max_held_raises(self) -> None:
        """Two held, and the third raises, naming what it saw."""
        nan = float("nan")
        hold = HoldLastGood("power", above=0.0, max_held=2)
        assert feed(hold, [50.0, nan, None]) == [50.0, 50.0, 50.0]
        with pytest.raises(GapError, match="more than 2") as info:
            feed(hold, [-1.0])
        assert info.value.max_held == 2
        assert info.value.key == "power"
        assert info.value.value == -1.0
        assert info.value.held == 2

    def test_a_limit_of_one_says_sample(self) -> None:
        """Singular, for the one sample it would have held."""
        hold = HoldLastGood("power", max_held=1)
        feed(hold, [50.0, None])
        with pytest.raises(GapError, match="more than 1 consecutive sample "):
            feed(hold, [None])

    def test_a_bound_too_large_for_a_float_is_infinite(self) -> None:
        """No OverflowError: ±10**400 bounds like ±inf."""
        hold = HoldLastGood("power", above=-10**400, below=10**400)
        assert feed(hold, [-1e308, 1e308, float("inf")]) == [
            -1e308, 1e308, 1e308
        ]

    def test_a_good_sample_resets_the_limit(self) -> None:
        """The limit is on consecutive bad samples, not on all of them."""
        nan = float("nan")
        hold = HoldLastGood("power", max_held=1)
        assert feed(hold, [50.0, nan, 51.0, nan]) == [50.0, 50.0, 51.0, 51.0]

    def test_no_limit_by_default(self) -> None:
        """max_held=None holds for as long as the gap lasts."""
        samples = [50.0] + [None] * 1000
        assert feed(HoldLastGood("power"), samples) == [50.0] * 1001

    def test_a_bad_first_sample_raises(self) -> None:
        """There is nothing to hold, and no fallback by design."""
        with pytest.raises(GapError, match="no last good value") as info:
            feed(HoldLastGood("power", above=0.0, max_held=3), [0.0])
        assert info.value.key == "power"
        assert info.value.value == 0.0
        assert info.value.held == 0
        assert info.value.max_held is None

    def test_a_gap_error_is_a_filter_error(self) -> None:
        """So one except clause catches every filter failure."""
        assert issubclass(GapError, FilterError)

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"max_held": 0}, "max_held"),
            ({"above": 1.0, "below": 0.0}, "above"),
            ({"above": 1.0, "below": 1.0}, "above"),
            ({"above": float("nan")}, "NaN"),
            ({"below": float("nan")}, "NaN"),
            ({"max_held": 2.5}, "max_held"),
            ({"max_held": True}, "max_held"),
            ({"max_held": float("inf")}, "max_held"),
        ],
    )
    def test_unusable_settings_rejected(self, kwargs, match) -> None:
        """At construction, not at the first sample."""
        with pytest.raises(ValueError, match=match):
            HoldLastGood("power", **kwargs)


class TestHoldLastGoodLifecycle:
    """When a hold advances: only a committed step, in either role."""

    @pytest.mark.parametrize("sample", [None, 51.0], ids=["bad", "good"])
    def test_estimate_does_not_advance_the_filter(self, sample) -> None:
        """The Filter contract: the same answer on every sweep."""
        hold = HoldLastGood("power")
        feed(hold, [50.0, None])
        before = hold.state_dict()
        answers = {hold.estimate(sample, {}) for _ in range(5)}
        assert len(answers) == 1
        assert hold.state_dict() == before

    def test_loading_a_state_drops_an_uncommitted_count(self) -> None:
        """A count estimated but never committed is not the loaded state's."""
        hold = HoldLastGood("power")
        feed(hold, [50.0])
        saved = hold.state_dict()
        hold.estimate(None, {})
        hold.load_state_dict(saved)
        assert hold.diagnostics() == {"power_held": 0}

    def test_a_commit_drops_the_estimated_count(self) -> None:
        """Driven by hand, the count published is the committed one."""
        hold = HoldLastGood("power")
        feed(hold, [50.0])
        hold.estimate(None, {})
        hold.commit(51.0)
        assert hold.diagnostics() == {"power_held": 0}

    def test_a_gap_error_in_a_twin_carries_the_raw_sample(self) -> None:
        """The bad sample as it arrived, not as it would be saved."""
        twin = Twin().add(Doubler()).add_filter(HoldLastGood("tc"))
        with pytest.raises(GapError) as info:
            twin.step({"tc": 10**400})
        assert info.value.value == 10**400
        assert isinstance(info.value.value, int)

    def test_an_estimator_holds_an_int_too_large_for_a_float(self) -> None:
        """Decision 2 in the Estimator role, which skips apply_to."""
        estimator = Estimator(
            "hold", HoldLastGood("power", above=0.0), estimate_key="p_est",
        )
        estimator.finalize_step({"power": 50.0})
        estimator.finalize_step({"power": 10**400})
        ctx = {}
        estimator.execute(ctx)
        assert (ctx["p_est"], ctx["power_held"]) == (50.0, 1)

    def test_a_good_sample_seen_only_by_run_is_not_held(self) -> None:
        """Only a step commits one, and the error says so."""
        twin = Twin().add(Doubler()).add_filter(HoldLastGood("tc"))
        twin.run({"tc": 10.0})
        with pytest.raises(GapError, match="no step has committed"):
            twin.step({"tc": None})

    def test_run_conditions_but_only_step_advances(self) -> None:
        """Repeated runs hold the same value and count; steps count on."""
        twin = Twin().add(Doubler()).add_filter(HoldLastGood("tc"))
        twin.step({"tc": 10.0})
        for _ in range(3):
            ctx = twin.run({"tc": None})
            assert (ctx["tc"], ctx["tc_held"]) == (10.0, 1)
        assert twin.step({"tc": None})["tc_held"] == 1
        assert twin.step({"tc": None})["tc_held"] == 2

    def test_inside_an_estimator_it_publishes_at_finalize(self) -> None:
        """The held value, one step late, like any estimator."""
        estimator = Estimator(
            "hold", HoldLastGood("power_rom"), estimate_key="power",
            initial=0.0,
        )
        published = []
        for measurement in [50.0, None, None, 51.0]:
            ctx = {}
            estimator.execute(ctx)
            published.append((ctx["power"], ctx["power_rom_held"]))
            estimator.finalize_step({"power_rom": measurement})
        ctx = {}
        estimator.execute(ctx)
        published.append((ctx["power"], ctx["power_rom_held"]))
        assert published == [
            (0.0, 0), (50.0, 0), (50.0, 1), (50.0, 2), (51.0, 0)
        ]

    def test_a_held_count_colliding_with_an_output_is_rejected(self) -> None:
        """{key}_held is declared, so the existing check covers it."""
        class Clash(Component):
            """Provides the key HoldLastGood uses for its count."""

            name = "clash"
            requires = set()
            provides = {"tc_held"}

            def execute(self, ctx) -> None:
                ctx["tc_held"] = 0

        twin = Twin().add(Doubler()).add(Clash()).add_filter(HoldLastGood("tc"))
        with pytest.raises(FilterCollisionError) as info:
            twin.step({"tc": 1.0})
        assert info.value.key == "tc_held"
        assert "clash" in info.value.owner

    def test_repr_names_the_key(self) -> None:
        """As every filter does."""
        assert repr(HoldLastGood("power")) == "HoldLastGood('power')"
