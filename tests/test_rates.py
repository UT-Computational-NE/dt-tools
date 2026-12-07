"""Tests for components running at their own cadence."""

import pytest

from dt_tools import Component, HoldLastGood, ScalarKalman, Twin
from dt_tools.core.filters import Filter
from dt_tools.core.rates import Rate
from tests.components import SampledPower


class Counter(Component):
    """Publishes a running total, advancing at its own timestep."""

    def __init__(self, name, dt_key="dt", provides=None):
        self._name = name
        self._provides = provides or {f"{name}_total"}
        self.dt_key = dt_key
        self.total = 0.0
        self.runs = 0
        self.steps_seen = []

    name = property(lambda self: self._name)
    requires = property(lambda self: set())
    provides = property(lambda self: set(self._provides))
    finalizes_from = property(lambda self: {self.dt_key})

    def execute(self, ctx):
        """Publish the committed total."""
        self.runs += 1
        for key in self._provides:
            ctx[key] = self.total

    def finalize_step(self, ctx):
        """Add the time since this component last ran."""
        step = float(ctx[self.dt_key])
        self.steps_seen.append(step)
        self.total += step


class TestCadence:
    """When a component runs."""

    def test_a_component_without_a_rate_runs_every_step(self) -> None:
        """Which is what every component did before rates existed."""
        counter = Counter("plain")
        twin = Twin().add(counter)
        for _ in range(10):
            twin.step({"dt": 0.5})
        assert counter.runs == 10

    def test_every_counts_steps(self) -> None:
        """One run in four, measured from the last one.

        Steps 1, 5 and 9 of twelve: four steps *since it last ran*, not a
        grid of multiples of four, which would make the first gap short.
        """
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, every=4, dt_key="dt_slow")
        for _ in range(12):
            twin.step({"dt": 0.5})
        assert counter.runs == 3

    def test_interval_counts_model_time(self) -> None:
        """Six minutes of burn, not a number of steps."""
        counter = Counter("xenon", dt_key="dt_xenon")
        twin = Twin().add(counter, interval=360.0, dt_key="dt_xenon")
        for _ in range(7200):  # one hour at 2 Hz
            twin.step({"dt": 0.5})
        # It runs on the first step, which spends half a second of the
        # hour; the remaining 3599.5 s hold nine more intervals.
        assert counter.runs == 10
        assert counter.total == pytest.approx(0.5 + 9 * 360.0)

    def test_it_follows_the_clock_when_dt_changes(self) -> None:
        """A source deriving dt from timestamps makes steps uneven."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=10.0, dt_key="dt_slow")
        for step_dt in (1.0, 1.0, 8.0, 1.0, 20.0, 1.0):
            twin.step({"dt": step_dt})
        assert counter.runs == 3

    def test_the_first_step_always_runs(self) -> None:
        """There is nothing held to stand in for it."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=1e6, dt_key="dt_slow")
        twin.step({"dt": 0.5})
        assert counter.runs == 1


class TestTheTimestepItSees:
    """A slow component integrates the time it was away for."""

    def test_it_is_the_time_since_it_last_ran(self) -> None:
        """Not the twin's dt, which is the whole point."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=1.0, dt_key="dt_slow")
        for _ in range(41):
            twin.step({"dt": 0.05})
        # The first outing covers one step; the rest cover a second each.
        assert counter.steps_seen[0] == pytest.approx(0.05)
        assert counter.steps_seen[1:] == pytest.approx([1.0] * 2)
        assert counter.total == pytest.approx(2.05)

    def test_the_total_time_is_the_time_that_passed(self) -> None:
        """Nothing is lost or double-counted between the rates."""
        slow = Counter("slow", dt_key="dt_slow")
        fast = Counter("fast")
        twin = Twin().add(fast).add(slow, interval=2.0, dt_key="dt_slow")
        for _ in range(101):
            twin.step({"dt": 0.1})
        assert fast.total == pytest.approx(10.1)
        assert slow.total == pytest.approx(sum(slow.steps_seen))
        assert slow.total == pytest.approx(10.1, abs=2.0)

    def test_the_key_is_published_even_when_it_is_not_due(self) -> None:
        """The plan is resolved over every component, every step."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=5.0, dt_key="dt_slow")
        twin.step({"dt": 1.0})
        context = twin.step({"dt": 1.0})
        assert counter.runs == 1
        assert context["dt_slow"] == pytest.approx(1.0)

    def test_a_dt_key_the_component_ignores_is_rejected(self) -> None:
        """It would look like it worked, and quietly do nothing."""
        with pytest.raises(ValueError, match="does not read"):
            Twin().add(Counter("slow"), interval=1.0, dt_key="dt_slow")

    def test_it_cannot_take_the_twin_s_own_timestep(self) -> None:
        """It would hand its interval to every other component.

        A component reading plain "dt" is the normal case, so this passes
        the does-it-read-the-key check and then overwrites the timestep
        every other component is integrating over.
        """
        with pytest.raises(ValueError, match="the twin's own timestep"):
            Twin().add(Counter("slow", dt_key="dt"), interval=2.0, dt_key="dt")

    def test_two_components_cannot_share_one(self) -> None:
        """The later one wins the key, and the other integrates its step.

        Two components on different intervals publishing to one key means
        whichever ran last decides what both of them integrate: a 1 s
        component was seen taking 3 s steps.
        """
        twin = Twin().add(
            Counter("a", dt_key="dt_shared"), interval=1.0, dt_key="dt_shared"
        )
        with pytest.raises(ValueError, match="already publishes"):
            twin.add(
                Counter("b", dt_key="dt_shared"),
                interval=3.0,
                dt_key="dt_shared",
            )


class TestWhenTheStepsDoNotAlign:
    """An interval that is not a multiple of the timestep."""

    def march(self, interval, step_dts):
        """Run a component on *interval* through a sequence of timesteps."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=interval, dt_key="dt_slow")
        clock, ran_at = 0.0, []
        for step_dt in step_dts:
            clock += step_dt
            twin.step({"dt": step_dt})
            if len(counter.steps_seen) > len(ran_at):
                ran_at.append(clock)
        return counter, ran_at, clock

    def test_the_cadence_holds_on_average(self) -> None:
        """The failure this is written against.

        A run is always served a little late, because it can only happen
        on a step boundary.  Measuring the next deadline from when it ran
        rather than when it was due makes that lateness permanent: a 0.3 s
        interval on a 0.2 s step ran every 0.4 s, a third slower than
        asked, for the whole run.
        """
        _, ran_at, clock = self.march(0.3, [0.2] * 100)
        gaps = [b - a for a, b in zip(ran_at, ran_at[1:])]
        assert sum(gaps) / len(gaps) == pytest.approx(0.3, rel=0.02)
        assert len(ran_at) == pytest.approx(clock / 0.3, rel=0.02)

    def test_it_recovers_the_average_without_ever_running_early(self) -> None:
        """A short gap after a late run is how the average comes back.

        Individual gaps swing by up to a timestep either side -- 1.2 then
        0.9 on a 0.3 s step -- but no run ever happens before the deadline
        it was scheduled for, which is the invariant that matters.
        """
        _, ran_at, _ = self.march(1.0, [0.3] * 100)
        gaps = [b - a for a, b in zip(ran_at, ran_at[1:])]
        assert max(abs(gap - 1.0) for gap in gaps) <= 0.3 + 1e-9
        for index, when in enumerate(ran_at):
            assert when >= ran_at[0] + index * 1.0 - 1e-9

    def test_it_holds_when_the_timestep_is_ragged(self) -> None:
        """Which is what a source deriving dt from timestamps produces."""
        _, ran_at, _ = self.march(1.0, [0.2, 0.35, 0.15, 0.4, 0.3] * 20)
        gaps = [b - a for a, b in zip(ran_at, ran_at[1:])]
        assert sum(gaps) / len(gaps) == pytest.approx(1.0, rel=0.02)

    def test_the_time_it_integrates_is_the_time_that_passed(self) -> None:
        """However ragged the cadence, none of it is lost or repeated."""
        counter, ran_at, _ = self.march(0.3, [0.2] * 100)
        assert sum(counter.steps_seen) == pytest.approx(ran_at[-1])

    def test_an_interval_shorter_than_a_step_runs_every_step(self) -> None:
        """And builds no backlog it would have to work off."""
        counter, _, _ = self.march(0.05, [0.2] * 20)
        assert counter.runs == 20

    def test_a_long_step_does_not_leave_a_debt(self) -> None:
        """The missed periods are gone, not owed.

        A source that skips an hour would otherwise make the component
        fire on every step until it had caught up.
        """
        _, ran_at, _ = self.march(1.0, [0.2] * 10 + [50.0] + [0.2] * 40)
        after = [t for t in ran_at if t > 52.0]
        gaps = [b - a for a, b in zip(after, after[1:])]
        assert gaps and max(gaps) <= 1.0 + 0.2 + 1e-9


class TestHolding:
    """What a component that did not run leaves behind."""

    def test_its_outputs_stay_in_the_context(self) -> None:
        """The context is rebuilt each step, so they have to be held."""

        class Reader(Component):
            """Reads the slow component every step."""

            name = "reader"
            requires = {"slow_total"}
            provides = {"seen"}

            def __init__(self):
                self.values = []

            def execute(self, ctx):
                """Record what was there."""
                self.values.append(ctx["slow_total"])
                ctx["seen"] = ctx["slow_total"]

        slow = Counter("slow", dt_key="dt_slow")
        reader = Reader()
        twin = Twin().add(reader).add(slow, interval=1.0, dt_key="dt_slow")
        for _ in range(25):
            twin.step({"dt": 0.1})
        assert len(reader.values) == 25
        # Ten steps of hold between each change, and it only ever goes up.
        assert reader.values == sorted(reader.values)
        assert len(set(reader.values)) == slow.runs

    def test_a_key_a_run_takes_away_keeps_its_held_value(self) -> None:
        """Only a filter's diagnostics are forgotten when they go missing."""

        class Retracting(Component):
            """Publishes power on its first run, and removes it on its second."""

            name = "rom"
            requires = set()
            provides = {"power"}
            state_attrs = ("runs",)

            def __init__(self):
                self.runs = 0

            def execute(self, ctx):
                """Publish, or take the key away."""
                if self.runs == 0:
                    ctx["power"] = 50.0
                else:
                    del ctx["power"]

            def finalize_step(self, ctx):
                """Count the run."""
                self.runs += 1

        twin = Twin().add(Retracting(), every=2)
        power = [twin.step().get("power") for _ in range(4)]
        assert power == [50.0, 50.0, None, 50.0]

    def test_an_input_still_wins_over_a_held_value(self) -> None:
        """A caller overriding a key by hand means it."""
        slow = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(slow, interval=100.0, dt_key="dt_slow")
        twin.step({"dt": 1.0})
        context = twin.step({"dt": 1.0, "slow_total": 42.0})
        assert context["slow_total"] == 42.0

    def test_a_component_that_did_not_run_does_not_finalize(self) -> None:
        """Advancing state it never computed would be incoherent."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=10.0, dt_key="dt_slow")
        for _ in range(5):
            twin.step({"dt": 1.0})
        assert counter.runs == len(counter.steps_seen) == 1


class TestHeldFilterDiagnostics:
    """What a filter on a held key leaves behind."""

    def test_a_hold_count_is_there_on_every_step(self) -> None:
        """A skipped step repeats the count, so a reader sees no hole."""
        twin = (
            Twin()
            .add(SampledPower([50.0, None]), every=2)
            .add_filter(HoldLastGood("power"))
        )
        held = [twin.step()["power_held"] for _ in range(4)]
        assert held == [0, 0, 1, 1]

    def test_a_kalman_filter_repeats_what_it_published(self) -> None:
        """Not what it would report now, which is a step further on."""
        kalman = ScalarKalman("power", measurement_variance=4.0)
        twin = (
            Twin()
            .add(SampledPower([10.0, 14.0]), every=2)
            .add_filter(kalman)
        )
        contexts = [twin.step() for _ in range(4)]
        for ran, skipped in (contexts[0:2], contexts[2:4]):
            for key in ("power_variance", "power_innovation"):
                assert skipped[key] == ran[key]
        # The commit after a run moves the filter on, so asking it again
        # would have published something the last real step did not.
        assert kalman.diagnostics()["power_variance"] != (
            contexts[3]["power_variance"]
        )

    def test_a_hold_mid_gap_does_not_count_the_skipped_step(self) -> None:
        """The skipped step measured nothing, so nothing more was held."""
        hold = HoldLastGood("power")
        twin = (
            Twin()
            .add(SampledPower([50.0, None, None]), every=2)
            .add_filter(hold)
        )
        held = [twin.step()["power_held"] for _ in range(5)]
        assert held == [0, 0, 1, 1, 2]
        assert hold.diagnostics() == {"power_held": 2}

    @pytest.mark.parametrize(
        "conditioner", [HoldLastGood("power"), ScalarKalman("power")],
        ids=repr,
    )
    def test_an_input_over_a_held_key_drops_its_diagnostics(
        self, conditioner
    ) -> None:
        """They describe the held value, not the one the caller passed.

        The filter is not applied to the caller's value, so a count or a
        variance beside it would describe something else.  Nor do they come
        back while the caller's value is the one held.
        """
        twin = (
            Twin()
            .add(SampledPower([50.0, 60.0]), every=3)
            .add_filter(conditioner)
        )
        diagnostics = sorted(conditioner.diagnostic_keys)
        contexts = [
            twin.step(inputs)
            for inputs in (None, {"power": 77.0}, None, None)
        ]
        assert [ctx["power"] for ctx in contexts[:3]] == [
            pytest.approx(50.0), 77.0, 77.0,
        ]
        for skipped in contexts[1:3]:
            assert not set(diagnostics) & skipped.keys()
        # The provider runs again, and so does the filter.
        assert set(diagnostics) <= contexts[3].keys()

    def test_a_filter_on_an_input_is_untouched(self) -> None:
        """It runs before the plan on every step, so it has nothing held."""
        twin = (
            Twin()
            .add(Counter("slow"), every=2)
            .add_filter(HoldLastGood("power"))
        )
        held = [
            twin.step({"dt": 1.0, "power": p})["power_held"]
            for p in (50.0, None, None, 51.0)
        ]
        assert held == [0, 1, 2, 0]


class TestInAPlan:
    """How a rate sits with the rest of the framework."""

    def test_run_ignores_rates(self) -> None:
        """It evaluates the model; a gauge wants all of it."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=1e6, dt_key="dt_slow")
        twin.step({"dt": 1.0})
        twin.run({"dt": 1.0, "dt_slow": 1.0})
        twin.run({"dt": 1.0, "dt_slow": 1.0})
        assert counter.runs == 3
        # ...and run() advances nothing, so it finalized only once.
        assert len(counter.steps_seen) == 1

    def test_a_slow_component_in_a_coupled_group(self) -> None:
        """Its output is frozen and the rest converge against it."""

        class Slow(Component):
            """Feeds the loop, on its own cadence."""

            name = "slow"
            requires = {"y"}
            provides = {"bias"}
            finalizes_from = {"dt_slow"}

            def __init__(self):
                self.value = 1.0
                self.sweeps = 0
                self.steps = 0

            def execute(self, ctx):
                """Publish the committed bias."""
                self.sweeps += 1
                ctx["bias"] = self.value

            def finalize_step(self, ctx):
                """Creep toward the loop's answer."""
                self.steps += 1
                self.value = 0.5 * (self.value + float(ctx["y"]))

        class Loop(Component):
            """The fast half of the cycle."""

            name = "loop"
            requires = {"bias"}
            provides = {"y"}

            def execute(self, ctx):
                """Contract toward bias + 1."""
                ctx["y"] = 0.5 * float(ctx["y"]) + float(ctx["bias"])

        slow = Slow()
        twin = (
            Twin()
            .add(Loop())
            .add(slow, interval=1.0, dt_key="dt_slow")
        )
        for _ in range(20):
            context = twin.step({"dt": 0.1, "y": 0.0, "bias": 1.0})
        # Two steps out of twenty, and many sweeps within those two: a
        # group calls execute once per sweep and finalize once per step.
        assert slow.steps == 2
        assert slow.sweeps > slow.steps
        # y converges to 2 * bias for whatever bias was held.
        assert context["y"] == pytest.approx(2.0 * context["bias"], rel=1e-6)

    def test_a_filter_does_not_commit_on_a_held_key(self) -> None:
        """It would learn from its own memory, not from a measurement."""

        class Recording(Filter):
            """Counts how often it is folded in."""

            def __init__(self, key):
                super().__init__(key)
                self.commits = 0

            def estimate(self, value, ctx):
                """Pass the value through."""
                return value

            def commit(self, value):
                """Count."""
                self.commits += 1

        counter = Counter("slow", dt_key="dt_slow")
        conditioner = Recording("slow_total")
        twin = Twin().add(counter, interval=10.0, dt_key="dt_slow")
        twin.add_filter(conditioner)
        for _ in range(20):
            twin.step({"dt": 1.0})
        assert counter.runs == 2
        assert conditioner.commits == counter.runs


class TestSettings:
    """What a rate accepts."""

    def test_one_cadence_or_the_other(self) -> None:
        """Both, or neither, would be a guess."""
        with pytest.raises(ValueError, match="not both"):
            Rate(every=2, interval=1.0)
        with pytest.raises(ValueError, match="not neither"):
            Rate()

    def test_the_cadence_must_be_positive(self) -> None:
        """Zero of either would mean nothing."""
        with pytest.raises(ValueError, match="every"):
            Rate(every=0)
        with pytest.raises(ValueError, match="interval"):
            Rate(interval=0.0)

    def test_an_interval_needs_a_dt(self) -> None:
        """There is no model time to measure it against otherwise."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, interval=1.0, dt_key="dt_slow")
        with pytest.raises(KeyError, match="'dt'"):
            twin.step({})

    def test_steps_can_be_counted_without_one(self) -> None:
        """A diagnostic that runs every tenth step needs no clock."""
        counter = Counter("slow", dt_key="dt_slow")
        twin = Twin().add(counter, every=2, dt_key="dt_slow")
        for _ in range(3):
            twin.step({"dt_slow": 1.0})
        assert counter.runs == 2

    def test_it_reads_as_what_it_is(self) -> None:
        """A plan listing has to say more than 'sometimes'."""
        assert str(Rate(every=20)) == "every 20 steps"
        assert str(Rate(interval=360.0)) == "every 360 s"


class TestNothingChangesWithoutRates:
    """A twin with no rates is the twin it was."""

    def test_the_step_path_is_untouched(self) -> None:
        """Same components, same finalization, same context."""
        counter = Counter("plain")
        twin = Twin().add(counter)
        context = twin.step({"dt": 0.25})
        assert counter.runs == 1 and counter.steps_seen == [0.25]
        assert context["plain_total"] == 0.0
        assert not twin.schedule
