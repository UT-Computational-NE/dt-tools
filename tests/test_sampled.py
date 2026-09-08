"""Tests for reporting a sample of the steps rather than all of them."""

import pytest

from dt_tools.io import MemoryReporter, Reporters, Sampled


class Recording(MemoryReporter):
    """A memory reporter that also counts closes."""

    def __init__(self):
        super().__init__()
        self.closes = 0

    def close(self):
        """Count, then close."""
        self.closes += 1
        super().close()


def feed(reporter, steps=10, step_dt=1.0, close=True):
    """Report *steps* states, numbered, and optionally close."""
    for index in range(steps):
        reporter.report({"i": index, "dt": step_dt})
    if close:
        reporter.close()


class TestCadence:
    """Which steps get through."""

    def test_every_counts_steps(self) -> None:
        """The first, then one in three, measured from the last kept."""
        inner = MemoryReporter()
        feed(Sampled(inner, every=3))
        assert [row["i"] for row in inner.history] == [0, 3, 6, 9]

    def test_interval_counts_model_time(self) -> None:
        """Accumulated from the dt in the state.

        2.5 s on a 1 s step cannot land on the interval, so the samples
        alternate three steps and two, averaging the 2.5 that was asked
        for rather than settling at 3.
        """
        inner = MemoryReporter()
        feed(Sampled(inner, interval=2.5))
        assert [row["i"] for row in inner.history] == [0, 3, 5, 8, 9]

    def test_an_unaligned_interval_keeps_its_average(self) -> None:
        """The archive of a variable-step run depends on it."""
        inner = MemoryReporter()
        feed(Sampled(inner, interval=0.3), steps=101, step_dt=0.2)
        kept = [row["i"] for row in inner.history]
        gaps = [(b - a) * 0.2 for a, b in zip(kept, kept[1:])]
        assert sum(gaps) / len(gaps) == pytest.approx(0.3, rel=0.02)

    def test_a_shorter_step_means_more_of_them_per_sample(self) -> None:
        """The cadence is time, not steps."""
        inner = MemoryReporter()
        feed(Sampled(inner, interval=1.0), steps=20, step_dt=0.25)
        assert [row["i"] for row in inner.history] == [0, 4, 8, 12, 16, 19]

    def test_the_first_step_is_always_kept(self) -> None:
        """An archive starting an interval in has lost the initial state."""
        inner = MemoryReporter()
        sampled = Sampled(inner, interval=1e6)
        sampled.report({"i": 0, "dt": 1.0})
        assert [row["i"] for row in inner.history] == [0]


class TestTheLastStep:
    """Where a run actually got to."""

    def test_it_is_reported_at_close(self) -> None:
        """A run ending between samples would otherwise stop short."""
        inner = MemoryReporter()
        sampled = Sampled(inner, every=100)
        feed(sampled, steps=5, close=False)
        assert len(inner) == 1
        sampled.close()
        assert [row["i"] for row in inner.history] == [0, 4]

    def test_it_is_not_reported_twice(self) -> None:
        """If the last step was a sample, close adds nothing."""
        inner = MemoryReporter()
        feed(Sampled(inner, every=2), steps=5)
        assert [row["i"] for row in inner.history] == [0, 2, 4]

    def test_final_can_be_turned_off(self) -> None:
        """For a reporter that must only ever see the cadence."""
        inner = MemoryReporter()
        feed(Sampled(inner, every=100, final=False), steps=5)
        assert [row["i"] for row in inner.history] == [0]


class TestTheFinalStateIsTheRunSOwn:
    """What close reports, through the runner that will call it."""

    def test_it_is_the_state_the_run_ended_on(self) -> None:
        """Held by reference, so this pins that nothing moves under it."""
        from dt_tools import Component, Twin  # pylint: disable=C0415
        from dt_tools.io import CsvSource, run  # pylint: disable=C0415

        class Double(Component):
            """One key out, so the archive has something to hold."""

            name = "double"
            requires = {"x"}
            provides = {"y"}

            def execute(self, ctx):
                """Double it."""
                ctx["y"] = 2.0 * float(ctx["x"])

        path = tmp_csv([(index, index) for index in range(7)])
        inner = MemoryReporter()
        with CsvSource(path, time_column="t") as source:
            run(Twin().add(Double()), source, Sampled(inner, every=100))
        assert [row["y"] for row in inner.history] == [0.0, 12.0]


def tmp_csv(rows):
    """Write a two-column csv and return its path."""
    import tempfile  # pylint: disable=import-outside-toplevel

    path = tempfile.mkstemp(suffix=".csv")[1]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("t,x\n")
        for time, value in rows:
            handle.write(f"{time},{value}\n")
    return path


class TestClosing:
    """A wrapper has to be transparent about it."""

    def test_it_closes_what_it_wraps(self) -> None:
        """Otherwise an archive is left open."""
        inner = Recording()
        feed(Sampled(inner, every=2), steps=3)
        assert inner.closes == 1

    def test_it_closes_even_if_the_final_report_fails(self) -> None:
        """A half-closed archive is a truncated file."""

        class Failing(Recording):
            """Refuses the final step."""

            def report(self, state):
                """Fail on anything after the first."""
                if len(self) >= 1:
                    raise OSError("disk full")
                super().report(state)

        inner = Failing()
        sampled = Sampled(inner, every=100)
        feed(sampled, steps=5, close=False)
        with pytest.raises(OSError, match="disk full"):
            sampled.close()
        assert inner.closes == 1

    def test_it_works_as_a_context_manager(self) -> None:
        """Which is how a reporter is normally used."""
        inner = Recording()
        with Sampled(inner, every=100) as sampled:
            sampled.report({"i": 0, "dt": 1.0})
            sampled.report({"i": 1, "dt": 1.0})
        assert [row["i"] for row in inner.history] == [0, 1]
        assert inner.closes == 1


class TestComposition:
    """It wraps anything, and anything wraps it."""

    def test_it_wraps_a_group(self) -> None:
        """One cadence for several destinations."""
        first, second = MemoryReporter(), MemoryReporter()
        feed(Sampled(Reporters([first, second]), every=4), steps=9)
        assert [row["i"] for row in first.history] == [0, 4, 8]
        assert [row["i"] for row in second.history] == [0, 4, 8]

    def test_a_group_holds_several_cadences(self) -> None:
        """The case it is for: an archive and a display, together."""
        archive, display = MemoryReporter(), MemoryReporter()
        group = Reporters([Sampled(archive, interval=3.0), display])
        feed(group, steps=7)
        assert [row["i"] for row in archive.history] == [0, 3, 6]
        assert len(display) == 7


class TestSettings:
    """What it accepts, and what it says when it cannot go on."""

    def test_an_interval_needs_a_dt(self) -> None:
        """There is no model time to measure it against otherwise."""
        sampled = Sampled(MemoryReporter(), interval=1.0)
        with pytest.raises(KeyError, match="'dt'"):
            sampled.report({"i": 0})

    def test_steps_need_no_dt(self) -> None:
        """A cadence in steps does not look at the clock."""
        inner = MemoryReporter()
        sampled = Sampled(inner, every=2)
        sampled.report({"i": 0})
        sampled.report({"i": 1})
        assert len(inner) == 1

    def test_the_cadence_is_checked(self) -> None:
        """Delegated to Rate, so it is checked the same way."""
        with pytest.raises(ValueError, match="not both"):
            Sampled(MemoryReporter(), every=2, interval=1.0)
        with pytest.raises(ValueError, match="not neither"):
            Sampled(MemoryReporter())

    def test_it_says_what_it_kept(self) -> None:
        """A repr worth printing at the end of a run."""
        inner = MemoryReporter()
        sampled = Sampled(inner, every=3)
        feed(sampled, steps=10, close=False)
        assert "kept 4 of 10" in repr(sampled)  # steps 1, 4, 7 and 10
        assert "every 3 steps" in repr(sampled)
