"""Tests for signal conditioning at the ends of a step.

The Kalman recursion is checked against a hand-worked two-step calculation and
against its own steady-state gain, rather than against itself. The framework
behaviour -- placement, ordering, and the two ways of getting it wrong -- is
checked through a real ``Twin``.
"""

import random

import pytest

from dt_tools import (
    Component,
    Estimator,
    Filter,
    FilterCollisionError,
    FilterKeyError,
    FilterPlacementError,
    KalmanEstimator,
    ScalarKalman,
    Twin,
)
from dt_tools.core.resolve import CoupledGroup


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
        assert kalman.update(7.5, {}) == pytest.approx(7.5)
        assert kalman.innovation == pytest.approx(0.0)

    def test_matches_a_hand_worked_sequence(self) -> None:
        """Longhand recursion, five samples, no shared code."""
        kalman = ScalarKalman(
            "x", process_variance=1e-2, measurement_variance=0.25,
            initial_variance=1.0,
        )
        samples = [10.0, 10.6, 9.4, 10.2, 9.9]
        got = [kalman.update(z, {}) for z in samples]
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
        for _ in range(500):
            kalman.update(1.0, {})
        expected = (
            -process + (process**2 + 4.0 * process * measurement) ** 0.5
        ) / 2.0
        assert kalman.variance == pytest.approx(expected, rel=1e-9)

    def test_a_large_measurement_variance_smooths_harder(self) -> None:
        """Which is the knob, so it has to work in the stated direction."""
        trusting = ScalarKalman("x", measurement_variance=1e-4)
        sceptical = ScalarKalman("x", measurement_variance=1e4)
        for kalman in (trusting, sceptical):
            kalman.update(0.0, {})
        assert trusting.update(10.0, {}) > sceptical.update(10.0, {})

    def test_it_rejects_noise(self) -> None:
        """The point of the exercise: variance down on a constant signal."""
        rng = random.Random(20260902)
        kalman = ScalarKalman(
            "x", process_variance=1e-5, measurement_variance=1.0
        )
        raw, filtered = [], []
        for _ in range(500):
            sample = 300.0 + rng.gauss(0.0, 2.0)
            raw.append(sample)
            filtered.append(kalman.update(sample, {}))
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
        kalman.update(5.0, {})
        kalman.update(8.0, {})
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

    def test_inputs_go_before_and_results_after(self) -> None:
        """The whole of the rule."""
        twin = (
            Twin()
            .add(Doubler())
            .add(Terminal())
            .add_filter(ScalarKalman("tc"))
            .add_filter(ScalarKalman("power"))
        )
        before, after = twin.filter_placement()
        assert [f.key for f in before] == ["tc"]
        assert [f.key for f in after] == ["power"]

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

    def test_a_post_filter_conditions_the_result(self) -> None:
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

            def update(self, value, ctx):
                return value + self.amount

        class Scale(Filter):
            """Multiplies by a constant. Does not commute with Add."""

            def __init__(self, key, factor):
                super().__init__(key)
                self.factor = factor

            def update(self, value, ctx):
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
        kalman.update(1.0, {})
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

    def test_run_does_not_filter(self) -> None:
        """A filter carries state, and run promises not to advance any."""
        kalman = ScalarKalman("tc")
        twin = Twin().add(Doubler()).add_filter(kalman)
        ctx = twin.run({"tc": 999.0})
        assert ctx["tc"] == 999.0
        assert kalman.innovation == 0.0
        assert "tc_variance" not in ctx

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
        assert twin.filter_placement() == ([], [])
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

    def test_a_consumed_key_is_rejected(self) -> None:
        """The post pass runs after its consumer already read the raw value."""
        twin = (
            Twin().add(Rom()).add(Feedback()).set_initial("feedback", 0.0)
            .add_filter(ScalarKalman("power"))
        )
        with pytest.raises(FilterPlacementError) as info:
            twin.step({})
        assert info.value.key == "power"
        assert info.value.provider == "rom"
        assert info.value.consumers == ["feedback"]
        assert "Estimator" in str(info.value)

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
        assert info.value.provider == "clash"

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

        class NoisyRom(Component):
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

        kwargs.setdefault("initial_estimate", 1.0e6)
        estimator = KalmanEstimator(
            "kf", measurement_key="power_rom", estimate_key="power", **kwargs
        )
        twin = (
            Twin().add(NoisyRom()).add(Loop()).add(estimator)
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
        assert estimator.innovation == 0.0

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
        _, estimator = self._twin(initial_estimate=1.234e6)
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
        assert estimator.variance > 0.0

    def test_the_estimate_lags_by_one_step(self) -> None:
        """The documented cost of breaking the cycle."""
        _, estimator = self._twin(
            initial_estimate=0.0, measurement_variance=1.0
        )
        ctx = {}
        estimator.execute(ctx)
        assert ctx["power"] == 0.0
        estimator.finalize_step({"power_rom": 5.0})
        estimator.execute(ctx)
        assert ctx["power"] == pytest.approx(5.0)

    def test_diagnostics_are_published(self) -> None:
        """Named after the estimate, not the measurement."""
        _, estimator = self._twin()
        assert estimator.diagnostic_keys == {
            "power_variance", "power_innovation"
        }
        assert set(estimator.diagnostics()) == set(estimator.diagnostic_keys)
        assert estimator.diagnostic_keys <= estimator.provides

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"name": ""}, "needs a name"),
            ({"measurement_key": ""}, "needs both of its keys"),
            ({"estimate_key": ""}, "needs both of its keys"),
            ({"measurement_key": "same", "estimate_key": "same"},
             "depend on itself"),
        ],
    )
    def test_bad_wiring_rejected(self, kwargs, match) -> None:
        """Including the self-referential case."""
        settings = {
            "name": "kf", "measurement_key": "z", "estimate_key": "x",
        }
        settings.update(kwargs)
        with pytest.raises(ValueError, match=match):
            KalmanEstimator(**settings)

    def test_repr_names_both_keys(self) -> None:
        """What it measures and what it publishes."""
        _, estimator = self._twin()
        assert "power_rom" in repr(estimator)
        assert "power" in repr(estimator)


class TestCustomFilter:
    """The base class is usable without the Kalman machinery."""

    def test_a_subclass_only_implements_update(self) -> None:
        """The template method, as elsewhere in the package."""

        class Clamp(Filter):
            """Holds a value inside a band."""

            def __init__(self, key, low, high):
                super().__init__(key)
                self.low, self.high = low, high

            def update(self, value, ctx):
                return max(self.low, min(self.high, value))

        twin = Twin().add(Doubler()).add_filter(Clamp("tc", 0.0, 350.0))
        assert twin.step({"tc": 900.0})["tc"] == pytest.approx(350.0)
        assert twin.step({"tc": -5.0})["tc"] == pytest.approx(0.0)

    def test_a_filter_may_read_the_rest_of_the_context(self) -> None:
        """update() is handed the whole state, not just the value."""

        class Scaled(Filter):
            """Scales by another key."""

            def update(self, value, ctx):
                return value * ctx["gain"]

        twin = Twin().add(Doubler()).add_filter(Scaled("tc"))
        assert twin.step({"tc": 3.0, "gain": 4.0})["tc"] == pytest.approx(12.0)

    def test_the_base_class_cannot_be_instantiated(self) -> None:
        """update is abstract."""
        with pytest.raises(TypeError):
            Filter("x")  # pylint: disable=abstract-class-instantiated

    def test_the_estimator_base_cannot_be_instantiated(self) -> None:
        """estimate and advance are abstract."""
        with pytest.raises(TypeError):
            Estimator(  # pylint: disable=abstract-class-instantiated
                "e", measurement_key="z", estimate_key="x"
            )

    def test_a_plain_estimator_needs_no_diagnostics(self) -> None:
        """The base defaults: no extra keys, nothing published.

        KalmanEstimator overrides both, so this is what a minimal subclass
        gets -- and it must be a working component.
        """

        class Mean(Estimator):
            """A running mean, the smallest useful estimator."""

            def __init__(self, name, **keys):
                super().__init__(name, **keys)
                self.total, self.count = 0.0, 0

            @property
            def estimate(self):
                return self.total / self.count if self.count else 0.0

            def advance(self, measurement, ctx):
                self.total += float(measurement)
                self.count += 1

        mean = Mean("mean", measurement_key="z", estimate_key="x")
        assert mean.diagnostic_keys == frozenset()
        assert mean.diagnostics() == {}
        assert mean.provides == {"x"}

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

    def test_filter_repr_names_the_key(self) -> None:
        """Enough to identify it in a traceback."""
        assert repr(ScalarKalman("detector")) == "ScalarKalman('detector')"
