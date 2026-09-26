"""Tests for the input and output streams around a twin.

Nothing here touches a network. The socket classes are placeholders and are
tested as such; the CSV source and the reporters are exercised end to end
through a real twin.
"""

from datetime import datetime
from types import MappingProxyType

import numpy as np
import pytest

from dt_tools import Component, Twin
from dt_tools.io import (
    AtClose,
    Averaged,
    CallbackReporter,
    CsvReporter,
    CsvSource,
    MemoryReporter,
    PanelSpec,
    PlotReporter,
    PlotSpec,
    Reporter,
    Reporters,
    SeriesSpec,
    SocketReporter,
    Sampled,
    SocketSource,
    Source,
    Translated,
    pipe,
    run,
)


class Model(Component):
    """A one-line twin: power from a rod position and a step size."""

    name = "model"
    requires = {"rod_TR", "dt"}
    provides = {"power"}

    def execute(self, ctx) -> None:
        ctx["power"] = 1000.0 * ctx["rod_TR"] * ctx["dt"]


PLANT_CSV = """t,TR,S1,Power
0.0,480.0,480.0,1.00e5
0.5,481.0,480.0,1.02e5
1.0,482.0,480.0,1.05e5
2.0,483.0,480.0,1.09e5
"""


@pytest.fixture(name="plant_csv")
def plant_csv_fixture(tmp_path):
    """A four-row recorded run with an uneven time base."""
    path = tmp_path / "plant.csv"
    path.write_text(PLANT_CSV, encoding="utf-8")
    return path


class Boom(Reporter):
    """A reporter that always fails, to test isolation."""

    def __init__(self, label="boom"):
        self.label = label
        self.closed = False

    def report(self, state):
        raise OSError(f"{self.label} report failed")

    def close(self):
        self.closed = True
        raise OSError(f"{self.label} close failed")


class TestCsvSource:
    """Replaying a recorded run."""

    def test_reads_every_row(self, plant_csv) -> None:
        """Four rows in, four sets of inputs out."""
        with CsvSource(plant_csv) as source:
            rows = list(source)
        assert len(rows) == 4
        assert rows[0]["TR"] == pytest.approx(480.0)

    def test_read_returns_none_when_exhausted(self, plant_csv) -> None:
        """Which is how the runner knows to stop."""
        source = CsvSource(plant_csv)
        for _ in range(4):
            assert source.read() is not None
        assert source.read() is None
        assert source.read() is None
        source.close()

    def test_key_map_renames_columns(self, plant_csv) -> None:
        """The plant's names are not the model's names."""
        with CsvSource(plant_csv, key_map={"TR": "rod_TR"}) as source:
            first = source.read()
        assert "rod_TR" in first
        assert "TR" not in first
        assert "S1" in first  # unmapped columns keep their own name

    def test_only_mapped_drops_the_rest(self, plant_csv) -> None:
        """For a wide log where most columns are not model inputs."""
        with CsvSource(
            plant_csv, key_map={"TR": "rod_TR"}, only_mapped=True
        ) as source:
            first = source.read()
        assert set(first) == {"rod_TR"}

    def test_the_time_column_becomes_a_forward_difference(
        self, plant_csv
    ) -> None:
        """dt is the interval to the *next* sample, which is what a step covers.

        The times are 0, 0.5, 1, 2, so the intervals are 0.5, 0.5, 1.0 -- and
        the last row has nothing after it, so it reuses the one before.
        """
        with CsvSource(plant_csv, time_column="t") as source:
            deltas = [row["dt"] for row in source]
        assert deltas == pytest.approx([0.5, 0.5, 1.0, 1.0])

    def test_the_time_column_is_consumed_not_published(self, plant_csv) -> None:
        """It became dt; leaving it as well would invite double counting."""
        with CsvSource(plant_csv, time_column="t") as source:
            first = source.read()
        assert "t" not in first
        assert "dt" in first

    def test_the_dt_key_is_configurable(self, plant_csv) -> None:
        """A model may call it something else."""
        with CsvSource(plant_csv, time_column="t", dt_key="step") as source:
            first = source.read()
        assert "step" in first and "dt" not in first

    def test_non_numeric_fields_pass_through(self, tmp_path) -> None:
        """A mode flag is not a number, and coercing it would be worse."""
        path = tmp_path / "modes.csv"
        path.write_text("mode,value\nSTARTUP,1.5\n", encoding="utf-8")
        with CsvSource(path) as source:
            row = source.read()
        assert row["mode"] == "STARTUP"
        assert row["value"] == pytest.approx(1.5)

    def test_columns_reports_the_header(self, plant_csv) -> None:
        """In file order, unlike a context's keys."""
        with CsvSource(plant_csv) as source:
            assert source.columns == ["t", "TR", "S1", "Power"]

    def test_a_missing_file_raises(self, tmp_path) -> None:
        """Before anything else happens."""
        with pytest.raises(FileNotFoundError):
            CsvSource(tmp_path / "absent.csv")

    def test_an_empty_file_is_rejected(self, tmp_path) -> None:
        """No header means no way to name anything."""
        path = tmp_path / "empty.csv"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="no header"):
            CsvSource(path)

    def test_an_unknown_time_column_is_rejected(self, plant_csv) -> None:
        """Naming the columns there actually are."""
        with pytest.raises(ValueError, match="is not one of the columns"):
            CsvSource(plant_csv, time_column="clock")

    def test_time_must_increase(self, tmp_path) -> None:
        """A zero or negative step would fail further in, less clearly."""
        path = tmp_path / "backwards.csv"
        path.write_text("t,x\n0.0,1\n0.0,2\n", encoding="utf-8")
        with CsvSource(path, time_column="t") as source:
            with pytest.raises(ValueError, match="must increase"):
                source.read()

    def test_a_single_row_has_no_interval(self, tmp_path) -> None:
        """And says so, rather than inventing one."""
        path = tmp_path / "one.csv"
        path.write_text("t,x\n0.0,1\n", encoding="utf-8")
        with CsvSource(path, time_column="t") as source:
            with pytest.raises(ValueError, match="no interval"):
                source.read()

    def test_close_is_idempotent(self, plant_csv) -> None:
        """A context manager plus an explicit close is a normal accident."""
        source = CsvSource(plant_csv)
        source.close()
        source.close()

    def test_repr_names_the_file(self, plant_csv) -> None:
        """Enough to identify it in a traceback."""
        with CsvSource(plant_csv) as source:
            assert "plant.csv" in repr(source)


class TestPlotReporter:
    """A plot reporter should own its own history and render a spec."""

    def test_it_keeps_its_own_memory_history(self) -> None:
        """A plot reporter is self-contained and records every step it sees."""
        panel = PanelSpec(
            title="Power",
            ylabel="power (kW)",
            series=[SeriesSpec("power", "model", transform=lambda p: p / 1e3)],
        )
        plotter = PlotReporter(PlotSpec(file="/tmp/plot.png", panels=[panel]))

        plotter.report({"dt": 1.0, "power": 1.0e3})
        plotter.report({"dt": 2.0, "power": 2.0e3})

        assert len(plotter.history) == 2
        assert plotter.history.series("power") == [1.0e3, 2.0e3]

    def test_it_renders_from_its_own_history(self, monkeypatch) -> None:
        """The close hook should ask the reporter-owned renderer to draw it."""
        calls = []

        def fake_render(self):
            calls.append((len(self.history.history), self.spec.file))

        monkeypatch.setattr(PlotReporter, "_render", fake_render)

        panel = PanelSpec(
            title="Power",
            ylabel="power (kW)",
            series=[SeriesSpec("power", "model", transform=lambda p: p / 1e3)],
        )
        plotter = PlotReporter(PlotSpec(file="/tmp/plot.png", panels=[panel]))

        plotter.report({"dt": 1.0, "power": 4.0e3})
        plotter.close()

        assert calls == [(1, "/tmp/plot.png")]


class TestPlotReporterKeepsWhatItPlots:
    """A plot reporter records the keys its spec names, and nothing else."""

    @staticmethod
    def _plotter(**panel):
        panel.setdefault("series", [SeriesSpec("power", "model")])
        return PlotReporter(PlotSpec(
            file="/tmp/plot.png",
            panels=[PanelSpec(title="Power", ylabel="W", **panel)],
        ))

    def test_a_large_array_it_does_not_plot_is_not_kept(self) -> None:
        """The point: a field in the context costs the plot nothing."""
        plotter = self._plotter()
        plotter.report({"dt": 1.0, "power": 5.0, "field": np.ones(100_000)})
        assert plotter.history.history == [{"dt": 1.0, "power": 5.0}]

    def test_every_series_key_is_kept(self) -> None:
        """Across panels, as well as within one."""
        plotter = PlotReporter(PlotSpec(file="/tmp/plot.png", panels=[
            PanelSpec("a", "a", series=[SeriesSpec("power", "p"),
                                        SeriesSpec("k_eff", "k")]),
            PanelSpec("b", "b", series=[SeriesSpec("fuel_temp", "T")]),
        ]))
        plotter.report({"dt": 1.0, "power": 1.0, "k_eff": 1.0,
                        "fuel_temp": 300.0, "other": 2.0})
        assert set(plotter.history.history[0]) == {
            "dt", "power", "k_eff", "fuel_temp"}

    def test_a_panel_x_key_is_kept(self) -> None:
        """A panel plotted against a context key needs that key."""
        plotter = self._plotter(x_key="rod_RR")
        plotter.report({"dt": 1.0, "power": 1.0, "rod_RR": 500.0})
        assert plotter.history.history[0]["rod_RR"] == 500.0


class TestTranslated:
    """A reporter handed a reduction of each step."""

    def test_the_reduction_is_what_is_passed_on(self) -> None:
        """And nothing else from the step."""
        history = MemoryReporter()
        reduced = Translated(history, lambda s: {"peak": float(np.max(s["field"]))})
        reduced.report({"dt": 1.0, "field": np.arange(10.0)})
        assert history.history == [{"peak": 9.0}]

    def test_the_reduction_is_a_plain_dict(self) -> None:
        """Whatever mapping translate returns -- here a read-only one."""
        seen = []
        reduced = Translated(CallbackReporter(seen.append),
                             lambda s: MappingProxyType({"x": s["x"]}))
        reduced.report({"x": 1.0})
        assert isinstance(seen[0], dict)
        assert seen[0] == {"x": 1.0}

    def test_it_closes_the_wrapped_reporter(self) -> None:
        """So a file behind it is flushed."""
        closed = []
        reduced = Translated(
            CallbackReporter(lambda s: None, on_close=lambda: closed.append(1)),
            lambda s: s,
        )
        reduced.close()
        assert closed == [1]

    def test_a_translator_must_be_callable(self) -> None:
        """Caught at construction, not on the first step."""
        with pytest.raises(TypeError, match="callable"):
            Translated(MemoryReporter(), {"x": 1.0})

    def test_it_reduces_only_the_steps_sampled_keeps(self) -> None:
        """Sampled outside: the reduction runs on kept steps alone."""
        calls, history = [], MemoryReporter()

        def translate(state):
            calls.append(state["step"])
            return {"step": state["step"]}

        reporter = Sampled(Translated(history, translate), every=2,
                           final=False)
        for step in range(1, 6):
            reporter.report({"step": step})
        assert calls == [1, 3, 5]
        assert history.series("step") == [1, 3, 5]

    def test_it_can_reduce_every_step_before_sampling(self) -> None:
        """Sampled inside: every step is reduced, some are kept."""
        calls, history = [], MemoryReporter()

        def translate(state):
            calls.append(state["step"])
            return {"step": state["step"]}

        reporter = Translated(Sampled(history, every=2, final=False),
                              translate)
        for step in range(1, 6):
            reporter.report({"step": step})
        assert calls == [1, 2, 3, 4, 5]
        assert history.series("step") == [1, 3, 5]

    def test_it_feeds_a_plot_something_computed_from_a_field(self) -> None:
        """The case it exists for: plot a reduction, keep no field."""
        plotter = PlotReporter(PlotSpec(file="/tmp/plot.png", panels=[
            PanelSpec("Peak", "flux", series=[SeriesSpec("peak", "peak")])]))
        reporter = Translated(plotter, lambda s: {
            "dt": s["dt"], "peak": float(np.max(s["field"]))})
        reporter.report({"dt": 1.0, "field": np.full(1000, 3.0)})
        assert plotter.history.history == [{"dt": 1.0, "peak": 3.0}]

    def test_repr_names_the_translator(self) -> None:
        """For a readable run log."""
        def scalars(state):
            return state
        assert "scalars" in repr(Translated(MemoryReporter(), scalars))


class TestAtClose:
    """A reporter handed only the last step, when the run ends."""

    def test_only_the_last_step_is_passed_on(self) -> None:
        """Nothing reaches the wrapped reporter until close."""
        history = MemoryReporter()
        reporter = AtClose(history)
        for step in range(3):
            reporter.report({"step": step})
        assert len(history) == 0
        reporter.close()
        assert history.series("step") == [2]

    def test_a_run_with_no_steps_reports_nothing(self) -> None:
        """But the wrapped reporter is still closed."""
        seen, closed = [], []
        reporter = AtClose(CallbackReporter(
            seen.append, on_close=lambda: closed.append(1)))
        reporter.close()
        assert not seen
        assert closed == [1]

    def test_closing_twice_reports_once(self) -> None:
        """The held step is handed over, not kept."""
        history = MemoryReporter()
        reporter = AtClose(history)
        reporter.report({"step": 1})
        reporter.close()
        reporter.close()
        assert len(history) == 1

    def test_a_translation_runs_once_on_the_final_state(self) -> None:
        """The summary case: the reduction is computed at the end only."""
        calls, history = [], MemoryReporter()

        def summarise(state):
            calls.append(state["step"])
            return {"last": state["step"]}

        reporter = AtClose(Translated(history, summarise))
        for step in range(5):
            reporter.report({"step": step})
        reporter.close()
        assert calls == [4]
        assert history.history == [{"last": 4}]

    def test_it_works_through_run(self) -> None:
        """The runner closes reporters, which is when this one reports."""
        history = MemoryReporter()
        run(Twin().add(Model()), ListSource(
            [{"rod_TR": 1.0, "dt": 1.0}, {"rod_TR": 2.0, "dt": 1.0}]),
            AtClose(history))
        assert history.series("rod_TR") == [2.0]

    def test_repr_names_what_it_wraps(self) -> None:
        """For a readable run log."""
        assert "MemoryReporter" in repr(AtClose(MemoryReporter()))


class ListSource(Source):
    """Serves the rows it was given, in order."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.closed = False

    def read(self):
        return self.rows.pop(0) if self.rows else None

    def close(self):
        self.closed = True


class TestAveraged:
    """A source read an interval at a time, and averaged over it."""

    def test_windows_close_when_the_steps_add_up(self, plant_csv) -> None:
        """Steps of 0.5, 0.5, 1.0, 1.0 at an interval of one make three windows."""
        with Averaged(CsvSource(plant_csv, time_column="t"),
                      interval=1.0) as source:
            windows = list(source)
        assert [w["dt"] for w in windows] == pytest.approx([1.0, 1.0, 1.0])
        assert [w["TR"] for w in windows] == pytest.approx([480.5, 482.0, 483.0])

    def test_the_mean_is_weighted_by_each_step(self, plant_csv) -> None:
        """An uneven time base is averaged over time, not over rows."""
        with Averaged(CsvSource(plant_csv, time_column="t"),
                      interval=10.0) as source:
            windows = list(source)
        assert len(windows) == 1
        window = windows[0]
        assert window["dt"] == pytest.approx(3.0)
        expected = (480.0 * 0.5 + 481.0 * 0.5 + 482.0 + 483.0) / 3.0
        assert window["TR"] == pytest.approx(expected)
        assert window["S1"] == pytest.approx(480.0)

    def test_a_short_last_window_is_still_published(self) -> None:
        """Twenty minutes into an hour is twenty minutes the model covers."""
        rows = [{"x": 1.0, "dt": 1.0}, {"x": 3.0, "dt": 1.0},
                {"x": 5.0, "dt": 0.5}]
        source = Averaged(ListSource(rows), interval=2.0)
        first = source.read()
        last = source.read()
        assert first == {"x": 2.0, "dt": 2.0}
        assert last == {"x": 5.0, "dt": 0.5}
        assert source.read() is None

    def test_a_window_may_run_over_by_one_step(self) -> None:
        """The row that crosses the interval is kept whole."""
        rows = [{"x": 1.0, "dt": 0.6}, {"x": 2.0, "dt": 0.6},
                {"x": 9.0, "dt": 0.6}]
        source = Averaged(ListSource(rows), interval=1.0)
        first = source.read()
        assert first["dt"] == pytest.approx(1.2)
        assert first["x"] == pytest.approx(1.5)
        assert source.read() == {"x": 9.0, "dt": 0.6}

    def test_non_numeric_keys_carry_the_last_value(self) -> None:
        """A mode string cannot be averaged; the window ends in whatever it ends in."""
        rows = [{"Mode": "STEADY", "flag": True, "dt": 1.0},
                {"Mode": "PULSE", "flag": False, "dt": 1.0}]
        window = Averaged(ListSource(rows), interval=2.0).read()
        assert window["Mode"] == "PULSE"
        assert window["flag"] is False

    def test_a_key_some_rows_lack_carries_the_last_value(self) -> None:
        """Averaging over the rows that have it would weight them wrongly."""
        rows = [{"x": 1.0, "note": 7.0, "dt": 1.0}, {"x": 3.0, "dt": 1.0}]
        window = Averaged(ListSource(rows), interval=2.0).read()
        assert window["x"] == pytest.approx(2.0)
        assert window["note"] == pytest.approx(7.0)

    def test_the_spread_is_the_time_weighted_standard_deviation(self) -> None:
        """Asked for, each averaged key gets its spread beside it."""
        rows = [{"x": 0.0, "dt": 1.0}, {"x": 2.0, "dt": 3.0}]
        window = Averaged(ListSource(rows), interval=4.0,
                          spread_suffix="_spread").read()
        mean = 1.5
        variance = (1.0 * (0.0 - mean) ** 2 + 3.0 * (2.0 - mean) ** 2) / 4.0
        assert window["x"] == pytest.approx(mean)
        assert window["x_spread"] == pytest.approx(variance ** 0.5)
        assert "dt_spread" not in window

    def test_a_constant_has_no_spread(self) -> None:
        """Round-off must not turn a constant into a negative variance."""
        rows = [{"x": 0.1, "dt": 0.1}] * 30
        window = Averaged(ListSource(rows), interval=3.0,
                          spread_suffix="_spread").read()
        assert window["x_spread"] == pytest.approx(0.0, abs=1e-12)

    def test_the_dt_key_is_configurable(self) -> None:
        """The wrapped source's step key is read, and the span goes back under it."""
        rows = [{"x": 1.0, "step": 2.0}, {"x": 3.0, "step": 2.0}]
        window = Averaged(ListSource(rows), interval=4.0, dt_key="step").read()
        assert window == {"x": 2.0, "step": 4.0}

    def test_a_row_without_a_step_is_rejected(self) -> None:
        """There is nothing to weight it by."""
        source = Averaged(ListSource([{"x": 1.0}]), interval=1.0)
        with pytest.raises(KeyError):
            source.read()

    def test_a_non_positive_step_is_rejected(self) -> None:
        """A zero weight would be silently dropped; a negative one is nonsense."""
        source = Averaged(ListSource([{"x": 1.0, "dt": 0.0}]), interval=1.0)
        with pytest.raises(ValueError, match="must be > 0"):
            source.read()

    def test_the_interval_must_be_positive(self) -> None:
        """A window of no length is not a window."""
        with pytest.raises(ValueError, match="interval must be > 0"):
            Averaged(ListSource([]), interval=0.0)

    def test_an_empty_suffix_is_rejected(self) -> None:
        """It would publish the spread on top of the mean."""
        with pytest.raises(ValueError, match="spread_suffix"):
            Averaged(ListSource([]), interval=1.0, spread_suffix="")

    def test_closing_reaches_the_wrapped_source(self) -> None:
        """The window owns the source it was given."""
        inner = ListSource([])
        with Averaged(inner, interval=1.0):
            pass
        assert inner.closed

    def test_repr_names_the_source_and_the_interval(self) -> None:
        """Enough to tell two windows apart in a traceback."""
        text = repr(Averaged(ListSource([]), interval=3600.0))
        assert "Averaged(" in text and "3600.0" in text

    def test_drives_a_twin_through_run(self, plant_csv) -> None:
        """The averaged stream is an ordinary source to the loop."""
        twin = Twin().add(Model())
        history = MemoryReporter()
        source = Averaged(
            CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t"),
            interval=10.0,
        )
        assert run(twin, source, history) == 1
        state = history.history[0]
        assert state["dt"] == pytest.approx(3.0)
        assert state["power"] == pytest.approx(1000.0 * state["rod_TR"] * 3.0)


class TestCsvReporter:
    """Steps as rows of a file."""

    def test_the_first_step_fixes_the_header(self, tmp_path) -> None:
        """Its keys, in order; later steps write only those."""
        path = tmp_path / "out.csv"
        with CsvReporter(path) as out:
            out.report({"power": 1.5, "rod": 480.0})
            out.report({"rod": 481.0, "power": 2.5, "extra": 9.0})
            out.report({"power": 3.5})
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines == ["power,rod", "1.5,480", "2.5,481", "3.5,"]

    def test_keys_choose_and_order_the_columns(self, tmp_path) -> None:
        """Given, the header is exactly those."""
        path = tmp_path / "out.csv"
        with CsvReporter(path, keys=["rod", "power"]) as out:
            out.report({"power": 1.0, "rod": 2.0, "noise": 3.0})
        assert path.read_text(encoding="utf-8").splitlines() == ["rod,power", "2,1"]

    def test_a_clock_writes_the_step_start_and_drops_dt(self, tmp_path) -> None:
        """Wall clock first, advanced by each step's dt, which the stamps replace."""
        path = tmp_path / "out.csv"
        with CsvReporter(path, clock=datetime(2026, 1, 1)) as out:
            out.report({"dt": 1800.0, "power": 1.0})
            out.report({"dt": 1800.0, "power": 2.0})
            out.report({"dt": 0.25, "power": 3.0})
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "Timestamp,power"
        assert lines[1] == "2026-01-01 00:00:00.000,1"
        assert lines[2] == "2026-01-01 00:30:00.000,2"
        assert lines[3] == "2026-01-01 01:00:00.000,3"

    def test_a_clock_needs_a_step_size(self, tmp_path) -> None:
        """Nothing to advance by is an error, not a stamp that stands still."""
        with CsvReporter(tmp_path / "out.csv", clock=datetime(2026, 1, 1)) as out:
            with pytest.raises(KeyError):
                out.report({"power": 1.0})

    def test_a_non_scalar_is_refused_at_the_first_step(self, tmp_path) -> None:
        """A CSV row is a line of scalars."""
        with CsvReporter(tmp_path / "out.csv") as out:
            with pytest.raises(ValueError, match="scalars"):
                out.report({"flux": np.zeros(3)})

    def test_strings_and_flags_pass_through(self, tmp_path) -> None:
        """A mode string is written as it is, a bool as True or False."""
        path = tmp_path / "out.csv"
        with CsvReporter(path) as out:
            out.report({"Mode": "PULSE", "ok": True, "gone": None})
        assert path.read_text(encoding="utf-8").splitlines()[1] == "PULSE,True,"

    def test_precision_is_significant_figures(self, tmp_path) -> None:
        """Ten by default, and adjustable."""
        path = tmp_path / "out.csv"
        with CsvReporter(path, precision=3) as out:
            out.report({"x": 1234.5678})
        assert path.read_text(encoding="utf-8").splitlines()[1] == "1.23e+03"
        with pytest.raises(ValueError, match="precision"):
            CsvReporter(tmp_path / "other.csv", precision=0)

    def test_rows_and_repr_and_idempotent_close(self, tmp_path) -> None:
        """Bookkeeping."""
        out = CsvReporter(tmp_path / "out.csv")
        out.report({"x": 1.0})
        assert out.rows == 1
        assert "rows=1" in repr(out)
        out.close()
        out.close()


class TestPipe:
    """The loop with no twin in it."""

    def test_hands_every_row_to_the_reporters(self, plant_csv) -> None:
        """Rows arrive as they were read, no step in between."""
        history = MemoryReporter()
        taken = pipe(CsvSource(plant_csv, time_column="t"), history)
        assert taken == 4
        assert history.history[0]["TR"] == pytest.approx(480.0)
        assert history.history[0]["dt"] == pytest.approx(0.5)

    def test_steps_stops_early_and_close_false_keeps_the_source(self, plant_csv) -> None:
        """Two rows, then the rest are still there."""
        source = CsvSource(plant_csv, time_column="t")
        history = MemoryReporter()
        assert pipe(source, history, steps=2, close=False) == 2
        assert source.read() is not None
        source.close()

    def test_averaging_into_a_file_is_one_line(self, plant_csv, tmp_path) -> None:
        """The composition the command in average_csv is built from."""
        out = tmp_path / "coarse.csv"
        with CsvReporter(out, clock=datetime(2026, 1, 1)) as coarse:
            pipe(Averaged(CsvSource(plant_csv, time_column="t"), interval=10.0),
                 coarse)
        lines = out.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "Timestamp,TR,S1,Power"
        assert lines[1].startswith("2026-01-01 00:00:00.000,481.8333333,480,")

    def test_a_non_reporter_is_rejected(self, plant_csv) -> None:
        """Same check as run."""
        with pytest.raises(TypeError):
            pipe(CsvSource(plant_csv), [object()])


class TestReporters:
    """The fan-out, and the three questions it forces."""

    def test_order_is_registration_order(self) -> None:
        """Stable, and one at a time."""
        order = []
        group = Reporters([
            CallbackReporter(lambda s: order.append("first")),
            CallbackReporter(lambda s: order.append("second")),
        ])
        group.report({})
        assert order == ["first", "second"]

    def test_a_failure_does_not_cost_the_others_their_data(self) -> None:
        """A dropped display socket must not lose the archive."""
        archive = MemoryReporter()
        group = Reporters([Boom(), archive])
        with pytest.raises(OSError, match="boom report failed"):
            group.report({"power": 1.0})
        assert len(archive) == 1

    def test_a_single_failure_is_raised_as_itself(self) -> None:
        """So `except OSError` still works."""
        group = Reporters([Boom()])
        with pytest.raises(OSError):
            group.report({})

    def test_several_failures_are_raised_together(self) -> None:
        """Nothing swallowed, and the count is in the message."""
        archive = MemoryReporter()
        group = Reporters([Boom("one"), archive, Boom("two")])
        with pytest.raises(ExceptionGroup) as info:
            group.report({"power": 1.0})
        assert len(info.value.exceptions) == 2
        assert "2 of 3 reporters failed" in str(info.value)
        assert len(archive) == 1

    def test_closing_reaches_every_member(self) -> None:
        """A half-closed archive is a truncated file."""
        first, second = Boom("first"), Boom("second")
        group = Reporters([first, second])
        with pytest.raises(ExceptionGroup):
            group.close()
        assert first.closed and second.closed

    def test_groups_nest(self) -> None:
        """A Reporters is a Reporter, so it goes anywhere one does."""
        inner_hits, outer_hits = [], []
        inner = Reporters([CallbackReporter(inner_hits.append)])
        outer = Reporters([inner, CallbackReporter(outer_hits.append)])
        outer.report({"power": 1.0})
        assert len(inner_hits) == 1 and len(outer_hits) == 1

    def test_add_appends_and_chains(self) -> None:
        """As Twin.add does."""
        group = Reporters()
        assert group.add(MemoryReporter()) is group
        assert len(group) == 1

    def test_it_is_iterable(self) -> None:
        """For inspecting a run's outputs."""
        members = [MemoryReporter(), MemoryReporter()]
        assert list(Reporters(members)) == members

    def test_an_empty_group_is_valid(self) -> None:
        """A run with no reporters is a legitimate run."""
        group = Reporters()
        group.report({})
        group.close()
        assert len(group) == 0

    def test_repr_shows_the_members(self) -> None:
        """Enough to see what a run is writing to."""
        assert "MemoryReporter" in repr(Reporters([MemoryReporter()]))

    def test_a_reporter_works_as_a_context_manager(self) -> None:
        """So an archive is flushed however the block ends."""
        closed = []
        reporter = CallbackReporter(
            lambda s: None, on_close=lambda: closed.append(True)
        )
        with reporter as entered:
            assert entered is reporter
        assert closed == [True]

    def test_it_closes_on_an_exception(self) -> None:
        """The case the context manager exists for."""
        closed = []
        reporter = CallbackReporter(
            lambda s: None, on_close=lambda: closed.append(True)
        )
        with pytest.raises(RuntimeError):
            with reporter:
                raise RuntimeError("boom")
        assert closed == [True]


class TestMemoryReporter:
    """Keeping the history in hand."""

    def test_it_records_each_step(self) -> None:
        """In order."""
        history = MemoryReporter()
        for value in (1.0, 2.0, 3.0):
            history.report({"power": value})
        assert history.series("power") == [1.0, 2.0, 3.0]
        assert len(history) == 3

    def test_it_copies_a_reused_buffer(self) -> None:
        """The aliasing hazard, which is why _snapshot exists.

        A producer that writes into one array every step and publishes the
        same object is common and legitimate. A reporter holding the
        reference would find its whole history had become the latest value.
        """
        buffer = np.zeros(3)
        history = MemoryReporter()
        for step in range(3):
            buffer[:] = step
            history.report({"flux": buffer})
        assert history.series("flux")[0] == pytest.approx([0.0, 0.0, 0.0])
        assert history.series("flux")[2] == pytest.approx([2.0, 2.0, 2.0])

    def test_it_copies_mutable_builtins_too(self) -> None:
        """Not just numpy: anything exposing copy()."""
        shared = [0.0]
        history = MemoryReporter()
        history.report({"trace": shared})
        shared[0] = 99.0
        assert history.series("trace")[0] == [0.0]

    def test_keys_restrict_what_is_kept(self) -> None:
        """A context can be wide, and most of it uninteresting."""
        history = MemoryReporter(keys={"power"})
        history.report({"power": 1.0, "flux": [1, 2, 3], "dt": 0.5})
        assert history.history[0] == {"power": 1.0}

    def test_series_reports_a_missing_key(self) -> None:
        """Rather than a short list nobody notices."""
        history = MemoryReporter()
        history.report({"power": 1.0})
        with pytest.raises(KeyError):
            history.series("absent")

    def test_repr_reports_the_length(self) -> None:
        """The one number worth seeing."""
        history = MemoryReporter()
        history.report({})
        assert "1 steps" in repr(history)


class TestCallbackReporter:
    """The escape hatch."""

    def test_it_calls_the_function(self) -> None:
        """Once per step, with the state."""
        seen = []
        reporter = CallbackReporter(seen.append)
        reporter.report({"power": 1.0})
        assert seen == [{"power": 1.0}]

    def test_on_close_is_called(self) -> None:
        """For flushing whatever the callback was writing to."""
        closed = []
        reporter = CallbackReporter(
            lambda s: None, on_close=lambda: closed.append(True)
        )
        reporter.close()
        assert closed == [True]

    def test_close_without_a_handler_is_a_no_op(self) -> None:
        """The common case."""
        CallbackReporter(lambda s: None).close()

    def test_a_non_callable_is_rejected(self) -> None:
        """At construction, not at the first step."""
        with pytest.raises(TypeError, match="must be callable"):
            CallbackReporter(42)

    def test_repr_names_the_function(self) -> None:
        """Anonymous functions show as an ellipsis."""

        def publish(state):  # pylint: disable=unused-argument
            """A named callback."""

        assert "publish" in repr(CallbackReporter(publish))


class TestRunner:
    """The loop."""

    @staticmethod
    def _twin():
        """A twin driven by the plant CSV."""
        return Twin().add(Model())

    def test_it_runs_to_exhaustion(self, plant_csv) -> None:
        """Four rows, four steps."""
        history = MemoryReporter()
        source = CsvSource(
            plant_csv, key_map={"TR": "rod_TR"}, time_column="t"
        )
        assert run(self._twin(), source, history) == 4
        assert len(history) == 4

    def test_steps_caps_the_run(self, plant_csv) -> None:
        """For a long or endless source."""
        history = MemoryReporter()
        source = CsvSource(
            plant_csv, key_map={"TR": "rod_TR"}, time_column="t"
        )
        assert run(self._twin(), source, history, steps=2) == 2
        assert len(history) == 2

    def test_the_model_actually_ran(self, plant_csv) -> None:
        """End to end: the CSV drove the twin and the result was reported."""
        history = MemoryReporter()
        source = CsvSource(
            plant_csv, key_map={"TR": "rod_TR"}, time_column="t"
        )
        run(self._twin(), source, history)
        assert history.series("power")[0] == pytest.approx(1000.0 * 480.0 * 0.5)

    def test_a_single_reporter_needs_no_list(self, plant_csv) -> None:
        """The common case should read like the common case."""
        history = MemoryReporter()
        source = CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t")
        run(self._twin(), source, history)
        assert len(history) == 4

    def test_no_reporters_is_a_valid_run(self, plant_csv) -> None:
        """Driving a model for its side effects on component state."""
        source = CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t")
        assert run(self._twin(), source) == 4

    def test_a_group_is_accepted_directly(self, plant_csv) -> None:
        """Since Reporters is itself a Reporter."""
        history = MemoryReporter()
        source = CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t")
        assert run(self._twin(), source, Reporters([history])) == 4

    def test_reporters_get_a_read_only_view(self, plant_csv) -> None:
        """One reporter cannot corrupt what the next one sees."""
        caught = []

        def meddle(state):
            try:
                state["power"] = 0.0
            except TypeError as exc:
                caught.append(exc)

        history = MemoryReporter()
        source = CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t")
        run(self._twin(), source, [CallbackReporter(meddle), history], steps=1)
        assert len(caught) == 1
        assert history.series("power")[0] > 0.0

    def test_it_closes_both_ends(self, plant_csv) -> None:
        """Including the reporters, so an archive is flushed."""
        closed = []
        source = CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t")
        run(
            self._twin(),
            source,
            CallbackReporter(lambda s: None, on_close=lambda: closed.append(1)),
        )
        assert closed == [1]

    def test_close_false_leaves_them_open(self, plant_csv) -> None:
        """For a second pass over the same reporters."""
        closed = []
        source = CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t")
        run(
            self._twin(),
            source,
            CallbackReporter(lambda s: None, on_close=lambda: closed.append(1)),
            close=False,
        )
        assert closed == []
        source.close()

    def test_it_closes_even_when_the_run_raises(self, plant_csv) -> None:
        """A crash mid-run must not leave a half-written archive."""
        closed = []

        class Angry(Component):
            """Fails on the second step."""

            name = "angry"
            requires = {"rod_TR"}
            provides = {"trouble"}

            def __init__(self):
                self.calls = 0

            def execute(self, ctx):
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("model blew up")
                ctx["trouble"] = 1.0

        source = CsvSource(plant_csv, key_map={"TR": "rod_TR"}, time_column="t")
        twin = Twin().add(Model()).add(Angry())
        with pytest.raises(RuntimeError, match="model blew up"):
            run(
                twin,
                source,
                CallbackReporter(lambda s: None, on_close=lambda: closed.append(1)),
            )
        assert closed == [1]

    def test_a_non_reporter_is_rejected(self, plant_csv) -> None:
        """Naming the type, since the mistake is usually a bare function."""
        source = CsvSource(plant_csv)
        with pytest.raises(TypeError, match="must be Reporter instances"):
            run(self._twin(), source, [lambda state: None])
        source.close()


class TestSocketStubs:
    """Placeholders, honest about being placeholders."""

    def test_the_source_says_what_is_missing(self) -> None:
        """And what to do instead."""
        with pytest.raises(NotImplementedError) as info:
            SocketSource("127.0.0.1", 9000)
        assert "wire format has not been chosen" in str(info.value)
        assert "CsvSource" in str(info.value)

    def test_the_reporter_says_what_is_missing(self) -> None:
        """Likewise."""
        with pytest.raises(NotImplementedError) as info:
            SocketReporter("127.0.0.1", 5555)
        assert "wire format has not been chosen" in str(info.value)
        assert "Hdf5Reporter" in str(info.value)

    def test_they_are_reporters_and_sources_by_type(self) -> None:
        """So the shape is fixed even though the body is not."""
        assert issubclass(SocketReporter, Reporter)
        assert issubclass(SocketSource, Source)


class TestRealWorldCsvFiles:
    """The shapes a recorded plant log actually arrives in."""

    def test_a_byte_order_mark_is_stripped(self, tmp_path) -> None:
        """A CSV exported from a spreadsheet usually carries one.

        Under plain utf-8 the mark becomes part of the first column's name,
        so `t` arrives as `\\ufefft` and every lookup of it silently misses --
        including time_column, which then reports the column as absent while
        it is plainly there in the file.
        """
        path = tmp_path / "bom.csv"
        path.write_bytes("﻿t,TR\n0.0,480.0\n1.0,481.0\n".encode("utf-8"))
        with CsvSource(path, time_column="t") as source:
            assert source.columns == ["t", "TR"]
            row = source.read()
        assert row == {"TR": pytest.approx(480.0), "dt": pytest.approx(1.0)}

    def test_a_truncated_row_is_rejected(self, tmp_path) -> None:
        """A log cut off mid-write is a realistic thing to be handed.

        Carrying its short rows into the context as None would fail somewhere
        much less obvious than here.
        """
        path = tmp_path / "short.csv"
        path.write_text("t,TR\n0.0,480.0\n1.0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="supplies no value for"):
            with CsvSource(path) as source:
                list(source)

    def test_the_truncation_message_names_the_line_and_column(
        self, tmp_path
    ) -> None:
        """So a long file is fixable without bisecting it by hand."""
        path = tmp_path / "short.csv"
        path.write_text("t,TR\n0.0,480.0\n1.0\n", encoding="utf-8")
        with pytest.raises(ValueError) as info:
            with CsvSource(path) as source:
                list(source)
        assert "line 3" in str(info.value)
        assert "'TR'" in str(info.value)

    def test_extra_fields_are_rejected(self, tmp_path) -> None:
        """They would otherwise land under a None context key.

        csv.DictReader collects fields past the header under its restkey,
        which defaults to None. A None key in the context breaks anything
        that sorts the keys -- the HDF5 reporter, for one -- and it was only
        skipped by accident when time_column happened to be None too.
        """
        path = tmp_path / "extra.csv"
        path.write_text(
            "t,TR\n0.0,480.0\n1.0,481.0,999,888\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="has 4 fields but the header"):
            with CsvSource(path, time_column="t") as source:
                list(source)

    def test_a_malformed_first_row_is_caught_at_construction(
        self, tmp_path
    ) -> None:
        """A consequence of reading one row ahead, and a useful one.

        The step size is forward-differenced, so a row is held until the
        next one is known. A bad row is therefore reported one read earlier
        than it is returned -- and a bad *first* row before the source is
        even usable.
        """
        path = tmp_path / "bad_first.csv"
        path.write_text("t,TR\n0.0,480.0,999\n", encoding="utf-8")
        with pytest.raises(ValueError, match="fields but the header"):
            CsvSource(path, time_column="t")

    def test_no_none_key_can_reach_the_context(self, tmp_path) -> None:
        """The property the rejection protects, checked directly."""
        path = tmp_path / "ragged.csv"
        path.write_text("t,TR\n0.0,480.0\n1.0,481.0\n", encoding="utf-8")
        with CsvSource(path, time_column="t") as source:
            for row in source:
                assert None not in row
                assert all(isinstance(key, str) for key in row)

    def test_a_well_formed_file_is_unaffected(self, tmp_path) -> None:
        """The checks must not reject ordinary input."""
        path = tmp_path / "fine.csv"
        path.write_text(PLANT_CSV, encoding="utf-8")
        with CsvSource(path, time_column="t") as source:
            assert len(list(source)) == 4


class TestSnapshotDepth:
    """The copy has to be deep enough to keep its promise."""

    def test_a_nested_container_does_not_leak(self) -> None:
        """One level is not enough.

        dict.copy() and list.copy() copy the container and share what is
        inside it, so a nested value still leaks -- and the promise made is
        that a producer cannot rewrite history behind the reporter.
        """
        history = MemoryReporter()
        nested = {"inner": [1.0, 2.0]}
        history.report({"blob": nested})
        nested["inner"][0] = 99.0
        assert history.series("blob")[0]["inner"][0] == pytest.approx(1.0)

    def test_a_nested_list_does_not_leak(self) -> None:
        """The same, one container down."""
        history = MemoryReporter()
        rows = [[1.0], [2.0]]
        history.report({"rows": rows})
        rows[0][0] = 99.0
        assert history.series("rows")[0][0][0] == pytest.approx(1.0)

    def test_arrays_are_still_copied(self) -> None:
        """The original hazard, which must not regress."""
        buffer = np.zeros(3)
        history = MemoryReporter()
        for step in range(3):
            buffer[:] = step
            history.report({"flux": buffer})
        assert history.series("flux")[0] == pytest.approx([0.0, 0.0, 0.0])
        assert history.series("flux")[2] == pytest.approx([2.0, 2.0, 2.0])

    def test_selected_keys_are_filtered_before_copying(self) -> None:
        """Copying a value about to be discarded is waste, and observable."""

        class Loud:
            """Records every copy made of it."""

            def __init__(self):
                self.copies = 0

            def __deepcopy__(self, memo):
                self.copies += 1
                return self

        skipped = Loud()
        history = MemoryReporter(keys={"power"})
        history.report({"power": 1.0, "huge": skipped})
        assert history.history[0] == {"power": 1.0}
        assert skipped.copies == 0
