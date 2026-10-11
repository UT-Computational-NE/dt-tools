"""Tests for aligning two streams by time: a clock on a source, and the join.

The primary stream steps; the event stream is any source whose rows carry a
time.  Both a replayed file and a live source that has nothing yet are
exercised, since the join has to serve both.
"""

import math
from datetime import date, datetime, timedelta, timezone

import pytest

from dt_tools.io import (
    Averaged,
    ChainedCsvSource,
    CsvSource,
    Joined,
    LateEventError,
    Source,
    as_seconds,
)

#: 2026-08-11 00:00:00 UTC.
MIDNIGHT = datetime(2026, 8, 11, tzinfo=timezone.utc).timestamp()


class ListSource(Source):
    """Serves the rows it was given, in order."""

    def __init__(self, rows):
        self.rows = [dict(row) for row in rows]
        self.closed = False

    def read(self):
        """Pop the next row, or None once the rows are served."""
        return self.rows.pop(0) if self.rows else None

    def close(self):
        """Record that the source was closed."""
        self.closed = True


class LiveSource(Source):
    """A feed that has nothing until something is pushed onto it.

    ``poll`` never waits: it returns what has arrived, or None.  ``read``
    would block on a real socket, so here it refuses, to prove the join
    never calls it.
    """

    def __init__(self):
        self.queue = []
        self.closed = False

    def push(self, row):
        """Queue a row, as if it had just arrived."""
        self.queue.append(dict(row))

    def read(self):
        """Pop the next row, or None once the rows are served."""
        raise AssertionError("a live source must be polled, never read")

    def poll(self):
        """What has arrived, or None; never waits."""
        return self.queue.pop(0) if self.queue else None

    def close(self):
        """Record that the source was closed."""
        self.closed = True


def windows(count, dt=1800.0, start=MIDNIGHT):
    """A primary stream of *count* windows, each carrying its index."""
    return ListSource(
        {"time": start + i * dt, "dt": dt, "step": i} for i in range(count)
    )


def event(offset, **payload):
    """An event *offset* seconds after midnight."""
    return {"time": MIDNIGHT + offset, **payload}


def placed(source):
    """Each step's index, with the names of the events attached to it."""
    with source:
        return [
            (step["step"], [e["name"] for e in step["events"]])
            for step in source
        ]


class TestAsSeconds:
    """A moment as POSIX seconds, whatever form it arrives in."""

    def test_a_number_is_already_seconds(self) -> None:
        """Seconds pass through."""
        assert as_seconds(12.5) == 12.5

    def test_an_iso_stamp_without_a_zone_is_read_as_utc(self) -> None:
        """So two streams agree whatever zone the machine is set to."""
        assert as_seconds("2026-08-11 00:00:00") == MIDNIGHT

    def test_an_iso_stamp_with_a_zone_keeps_it(self) -> None:
        """An explicit zone is honoured."""
        assert as_seconds("2026-08-11T02:00:00+02:00") == MIDNIGHT

    def test_a_datetime_works_too(self) -> None:
        """A naive datetime is read as UTC, like a stamp."""
        assert as_seconds(datetime(2026, 8, 11)) == MIDNIGHT

    def test_a_bool_is_not_a_moment(self) -> None:
        """A flag is not a number of seconds."""
        with pytest.raises(TypeError):
            as_seconds(True)


class TestCsvTimeKey:
    """A CSV source can publish each row's own time."""

    def test_numeric_times_are_published_as_they_are(self, tmp_path) -> None:
        """Seconds in the file are seconds in the context."""
        path = tmp_path / "run.csv"
        path.write_text("t,x\n10,1\n40,2\n")
        with CsvSource(path, time_column="t", time_key="time") as source:
            rows = list(source)
        assert [r["time"] for r in rows] == [10.0, 40.0]
        assert [r["dt"] for r in rows] == [30.0, 30.0]

    def test_iso_stamps_become_posix_seconds(self, tmp_path) -> None:
        """And still difference into dt."""
        path = tmp_path / "run.csv"
        path.write_text("stamp,x\n2026-08-11 00:00:00,1\n2026-08-11 00:30:00,2\n")
        with CsvSource(path, time_column="stamp", time_key="time") as source:
            rows = list(source)
        assert rows[0]["time"] == MIDNIGHT
        assert rows[0]["dt"] == 1800.0
        assert "stamp" not in rows[0]

    def test_without_a_step_size_equal_times_are_allowed(self, tmp_path) -> None:
        """An event log can hold two records at the same moment."""
        path = tmp_path / "log.csv"
        path.write_text(
            "time,kind\n2026-08-11 08:30,insert\n2026-08-11 08:30,insert\n"
        )
        with CsvSource(path, time_column="time", time_key="time",
                       dt_key=None) as source:
            rows = list(source)
        assert [r["time"] for r in rows] == [MIDNIGHT + 8.5 * 3600] * 2
        assert all("dt" not in r for r in rows)

    def test_a_time_key_needs_a_time_column(self, tmp_path) -> None:
        """There is nothing to publish without one."""
        path = tmp_path / "run.csv"
        path.write_text("x\n1\n")
        with pytest.raises(ValueError, match="time_column"):
            CsvSource(path, time_key="time")


class TestChainedTimeKey:
    """A run split across files publishes absolute time, continuous across them."""

    @staticmethod
    def _write_day(directory, day: date):
        lines = ["Timestamp,LinPower,Tran,Shim1,Shim2,Reg,FuelTemp1,Mode"]
        for index in range(3):
            lines.append(f"{day:%Y-%m-%d} 00:00:0{index}.000,1,1,1,1,1,1,")
        (directory / f"{day:%Y_%m_%d}.csv").write_text("\n".join(lines) + "\n")

    def test_each_row_carries_its_own_stamp(self, tmp_path) -> None:
        """Absolute, and continuous into the next day's file."""
        first = date(2026, 8, 11)
        for offset in (0, 1):
            self._write_day(tmp_path, first + timedelta(days=offset))
        with ChainedCsvSource(str(tmp_path / "*.csv"), time_column="Timestamp",
                              time_key="time") as source:
            times = [row["time"] for row in source]
        assert times[:3] == [MIDNIGHT, MIDNIGHT + 1, MIDNIGHT + 2]
        assert times[3] == MIDNIGHT + 86400.0

    def test_without_a_time_key_nothing_changes(self, tmp_path) -> None:
        """Opt-in: existing readers see no new key."""
        self._write_day(tmp_path, date(2026, 8, 11))
        with ChainedCsvSource(str(tmp_path / "*.csv"),
                              time_column="Timestamp") as source:
            assert "time" not in next(iter(source))


class TestAveragedTimeKey:
    """An averaged window's time is its start, not its mean."""

    def test_the_window_starts_at_its_first_row(self) -> None:
        """So the window reads as [time, time + dt)."""
        rows = [{"time": MIDNIGHT + 60.0 * i, "dt": 60.0, "x": float(i)}
                for i in range(4)]
        with Averaged(ListSource(rows), interval=120.0,
                      time_key="time") as source:
            windows_ = list(source)
        assert [w["time"] for w in windows_] == [MIDNIGHT, MIDNIGHT + 120.0]
        assert windows_[0]["x"] == 0.5

    def test_without_one_the_time_is_averaged_like_anything_else(self) -> None:
        """The midpoint, which is why the option exists."""
        rows = [{"time": 0.0, "dt": 60.0}, {"time": 60.0, "dt": 60.0}]
        with Averaged(ListSource(rows), interval=120.0) as source:
            assert next(iter(source))["time"] == 30.0


class TestPoll:  # pylint: disable=too-few-public-methods
    """A non-blocking read."""

    def test_a_finite_source_polls_as_it_reads(self) -> None:
        """Everything in a file is available now."""
        source = ListSource([{"a": 1}, {"a": 2}])
        assert source.poll() == {"a": 1}
        assert source.read() == {"a": 2}
        assert source.poll() is None


class TestJoinedPlacement:
    """Each event lands in the window that contains its stamp."""

    def test_events_go_to_the_window_they_fall_in(self) -> None:
        """Including two in one window."""
        log = ListSource([event(100, name="a"), event(2000, name="b"),
                          event(2100, name="c"), event(5000, name="d")])
        assert placed(Joined(windows(3), log)) == [
            (0, ["a"]), (1, ["b", "c"]), (2, ["d"])]

    def test_a_window_with_nothing_has_an_empty_list(self) -> None:
        """So a component can always require the key."""
        steps = list(Joined(windows(2), ListSource([])))
        assert [s["events"] for s in steps] == [[], []]

    def test_a_window_is_closed_at_its_start_and_open_at_its_end(self) -> None:
        """An event exactly on a boundary belongs to the window it opens."""
        log =ListSource([event(0, name="start"), event(1800, name="end")])
        assert placed(Joined(windows(2), log)) == [
            (0, ["start"]), (1, ["end"])]

    def test_the_primary_row_is_passed_through(self) -> None:
        """The join only adds the events key."""
        step = next(iter(Joined(windows(1), ListSource([]))))
        assert (step["time"], step["dt"], step["step"]) == (MIDNIGHT, 1800.0, 0)

    def test_event_stamps_are_read_as_iso_too(self) -> None:
        """What a feed from another computer is likely to send."""
        log = ListSource([{"time": "2026-08-11 00:40:00", "name": "a"}])
        step = list(Joined(windows(2), log))[1]
        assert step["events"][0]["time"] == MIDNIGHT + 2400.0

    def test_equal_stamps_are_kept_in_order(self) -> None:
        """Two samples in at the same moment."""
        log = ListSource([event(10, name="a"), event(10, name="b")])
        assert placed(Joined(windows(1), log)) == [(0, ["a", "b"])]


class TestJoinedPolicies:
    """Late, out of order, offset clocks, and what is left at the end."""

    def test_a_late_event_is_applied_and_flagged(self) -> None:
        """Arrived a window late: attached, with late_by."""
        live = LiveSource()
        source = Joined(windows(3), live)
        steps = iter(source)
        assert next(steps)["events"] == []
        live.push(event(100, name="late"))  # stamped inside window 0
        with pytest.warns(UserWarning, match="late_by"):
            arrived = next(steps)["events"]
        assert arrived[0]["late_by"] == pytest.approx(1700.0)
        assert source.late == 1

    def test_late_can_refuse_instead(self) -> None:
        """For a model where lateness means a broken feed."""
        live = LiveSource()
        steps = iter(Joined(windows(2), live, late="raise"))
        next(steps)
        live.push(event(100, name="late"))
        with pytest.raises(LateEventError) as info:
            next(steps)
        assert info.value.late_by == pytest.approx(1700.0)

    def test_an_event_before_the_first_step_is_late(self) -> None:
        """In a replay, the only way to be late."""
        log = ListSource([event(-60, name="early")])
        with pytest.warns(UserWarning):
            step = next(iter(Joined(windows(1), log)))
        assert step["events"][0]["late_by"] == pytest.approx(60.0)

    def test_an_event_going_back_in_time_is_refused(self) -> None:
        """An out-of-order log is a data problem."""
        log = ListSource([event(100, name="a"), event(50, name="b")])
        with pytest.raises(ValueError, match="time order"):
            list(Joined(windows(2), log))

    def test_an_offset_moves_every_stamp(self) -> None:
        """A sender whose clock runs half an hour behind the console's."""
        log = ListSource([event(100, name="a")])
        assert placed(Joined(windows(2), log, offset=1800.0)) == [
            (0, []), (1, ["a"])]

    def test_an_event_without_a_time_is_refused(self) -> None:
        """It cannot be placed."""
        with pytest.raises(KeyError, match="time"):
            list(Joined(windows(1), ListSource([{"name": "a"}])))

    def test_events_after_the_last_step_are_reported(self) -> None:
        """Collected into unmatched, and warned about."""
        log = ListSource([event(100, name="in"), event(9000, name="after"),
                          event(9100, name="after too")])
        source = Joined(windows(2), log)
        with pytest.warns(UserWarning, match="2 event"):
            with source:
                list(source)
        assert [e["name"] for e in source.unmatched] == ["after", "after too"]

    def test_close_closes_both(self) -> None:
        """The primary and the events source."""
        primary, log = windows(1), ListSource([])
        with Joined(primary, log):
            pass
        assert primary.closed and log.closed

    def test_an_unknown_late_policy_is_refused(self) -> None:
        """Dropping silently is not on offer."""
        with pytest.raises(ValueError, match="late"):
            Joined(windows(1), ListSource([]), late="drop")


class TestJoinedLive:
    """A quiet live stream never stalls the twin."""

    def test_nothing_yet_does_not_block(self) -> None:
        """LiveSource.read raises; the join must only poll."""
        steps = list(Joined(windows(3), LiveSource()))
        assert len(steps) == 3

    def test_an_event_that_arrives_on_time_is_placed_normally(self) -> None:
        """Pushed before its window is read: not late."""
        live = LiveSource()
        steps = iter(Joined(windows(3), live))
        next(steps)
        live.push(event(2000, name="now"))  # inside window 1, pushed before it
        step = next(steps)
        assert [e["name"] for e in step["events"]] == ["now"]
        assert "late_by" not in step["events"][0]

    def test_an_event_ahead_of_the_stream_waits_for_its_window(self) -> None:
        """Held back, not attached early."""
        live = LiveSource()
        live.push(event(4000, name="future"))
        assert placed(Joined(windows(3), live)) == [
            (0, []), (1, []), (2, ["future"])]


class TestJoinedEndToEnd:  # pylint: disable=too-few-public-methods
    """A console recording and an experiment log, both from files."""

    def test_a_log_file_joins_a_recording(self, tmp_path) -> None:
        """Two files, joined on their stamps."""
        console = tmp_path / "console.csv"
        console.write_text("\n".join(
            ["Timestamp,LinPower"]
            + [f"2026-08-11 0{h}:00:00,{h}" for h in range(4)]) + "\n")
        log = tmp_path / "log.csv"
        log.write_text(
            "time,kind,sample\n"
            "2026-08-11 01:15,insert,Sm-A\n"
            "2026-08-11 01:15,insert,Sm-B\n"
            "2026-08-11 02:30,remove,Sm-B\n"
        )
        primary = CsvSource(console, time_column="Timestamp", time_key="time")
        events = CsvSource(log, time_column="time", time_key="time",
                           dt_key=None)
        with Joined(primary, events) as source:
            steps = list(source)
        kinds = [[(e["kind"], e["sample"]) for e in s["events"]] for s in steps]
        assert kinds == [
            [], [("insert", "Sm-A"), ("insert", "Sm-B")],
            [("remove", "Sm-B")], []]
        assert math.isclose(steps[1]["events"][0]["time"],
                            MIDNIGHT + 4500.0)
