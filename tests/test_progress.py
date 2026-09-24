"""The progress reporter."""

import io
import re

import pytest

from dt_tools.io import CsvSource, ProgressReporter, run
from dt_tools.io.progress import _clock, _countdown


class _Stream(io.StringIO):
    """A StringIO that can claim to be a terminal."""

    def __init__(self, tty: bool = False) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        """Whether this stream should be drawn on in place."""
        return self._tty


def _drive(progress: ProgressReporter, steps: int, dt: float = 1.0) -> None:
    """Hand *steps* converged contexts to *progress*."""
    for _ in range(steps):
        progress.report({"dt": dt, "power": 1.0})


class TestCounting:
    """What the bar knows about where the run is."""

    def test_steps_are_always_counted(self) -> None:
        """Whatever the bar counts against, it knows how far the loop got."""
        progress = ProgressReporter(stream=_Stream())
        _drive(progress, 10, dt=0.5)
        assert progress.steps == 10

    def test_model_time_is_summed_only_where_it_was_asked_for(self) -> None:
        """Summing a key nobody reads is the one avoidable per-step cost.

        A bar counting steps is not asked about model time, so it does not
        touch the context at all.
        """
        timed = ProgressReporter(total_time=100.0, stream=_Stream())
        _drive(timed, 10, dt=0.5)
        assert timed.model_time == pytest.approx(5.0)
        assert "of model time" in timed.line()

        counted = ProgressReporter(total_steps=10, stream=_Stream())
        _drive(counted, 10, dt=0.5)
        assert counted.model_time == 0.0
        assert "of model time" not in counted.line()

    def test_the_context_is_untouched_when_counting_steps(self) -> None:
        """Not even a lookup: the mapping is never indexed."""
        class _Trap(dict):
            def __getitem__(self, key):
                raise AssertionError(f"read {key!r} while counting steps")

        progress = ProgressReporter(total_steps=4, stream=_Stream())
        for _ in range(4):
            progress.report(_Trap())
        assert progress.steps == 4

    def test_fraction_by_steps(self) -> None:
        """A step cap is counted in steps."""
        progress = ProgressReporter(total_steps=400, stream=_Stream())
        _drive(progress, 100)
        assert progress.fraction == pytest.approx(0.25)

    def test_fraction_by_model_time(self) -> None:
        """A recording of known length is counted in model time.

        The step size must not change the answer: a day is a day whether
        it was sampled ten times a second or once a minute.
        """
        fine = ProgressReporter(total_time=3600.0, stream=_Stream())
        _drive(fine, 900, dt=1.0)
        coarse = ProgressReporter(total_time=3600.0, stream=_Stream())
        _drive(coarse, 15, dt=60.0)
        assert fine.fraction == pytest.approx(0.25)
        assert coarse.fraction == pytest.approx(fine.fraction)

    def test_fraction_is_none_without_a_total(self) -> None:
        """A run of unknown length has no fraction, and says so."""
        progress = ProgressReporter(stream=_Stream())
        _drive(progress, 10)
        assert progress.fraction is None
        assert "%" not in progress.line()
        assert "ETA" not in progress.line()
        assert "10 steps" in progress.line()

    def test_fraction_does_not_pass_one(self) -> None:
        """Overrunning the total pins the bar at full rather than past it."""
        progress = ProgressReporter(total_steps=10, stream=_Stream())
        _drive(progress, 25)
        assert progress.fraction == 1.0
        assert "100.0%" in progress.line()

    @pytest.mark.parametrize("state", [{"power": 1.0}, {"dt": "n/a"}])
    def test_an_unusable_step_size_is_not_fatal(self, state) -> None:
        """A missing or non-numeric step size still counts the step.

        A progress bar is the last thing that should end a long run.
        """
        progress = ProgressReporter(total_time=10.0, stream=_Stream())
        progress.report(state)
        assert progress.steps == 1
        assert progress.model_time == 0.0


class TestRendering:
    """What the line looks like.

    The bar itself is private, and asserting on it directly is the point:
    a rendering test that went through the public line would be asserting
    on the whole line's format to check one field of it.
    """

    # pylint: disable=protected-access

    def test_the_bar_fills_with_the_fraction(self) -> None:
        """Empty at nothing, full at everything, partial between."""
        progress = ProgressReporter(total_steps=100, width=10, stream=_Stream())
        assert progress._bar(0.0) == " " * 10  # noqa: SLF001
        assert progress._bar(1.0) == "█" * 10  # noqa: SLF001
        assert progress._bar(0.5).startswith("█████")  # noqa: SLF001
        assert len(progress._bar(0.37)) == 10  # noqa: SLF001

    def test_the_bar_moves_by_eighths(self) -> None:
        """A fraction too small for a whole block still shows."""
        progress = ProgressReporter(total_steps=100, width=10, stream=_Stream())
        assert progress._bar(0.0125).strip() == "▏"  # noqa: SLF001

    def test_the_label_appears(self) -> None:
        """describe puts a caller's own annotation on the line."""
        stream = _Stream()
        progress = ProgressReporter(
            total_steps=512, stream=stream, quiet_interval=1e-6,
            describe=lambda state: f"case {state['case']}")
        for _ in range(256):
            progress.report({"dt": 1.0, "case": "hot"})
        assert "case hot" in stream.getvalue()

    def test_clock_picks_its_unit(self) -> None:
        """Seconds, minutes and hours, so the number stays readable."""
        assert _clock(45.0) == "45 s"
        assert _clock(600.0) == "10.0 min"
        assert _clock(7200.0) == "2.00 h"
        # A run whose step size went non-finite still renders a line.
        assert _clock(float("inf")) == "--"

    def test_countdown_grows_an_hour_field(self) -> None:
        """mm:ss under an hour, h:mm:ss over it, and -- when unknown."""
        assert _countdown(65.0) == "01:05"
        assert _countdown(3725.0) == "1:02:05"
        assert _countdown(float("inf")) == "--:--"


class TestWriting:
    """Where the line goes, and how often."""

    def test_a_terminal_is_rewritten_in_place(self) -> None:
        """One line, returned to rather than added to."""
        stream = _Stream(tty=True)
        progress = ProgressReporter(total_steps=1000, stream=stream, interval=0.0001)
        _drive(progress, 1024)
        written = stream.getvalue()
        assert written.startswith("\r")
        assert written.count("\n") == 0

    def test_a_file_gets_whole_lines(self) -> None:
        """A log keeps its history instead of control characters."""
        stream = _Stream(tty=False)
        progress = ProgressReporter(total_steps=1000, stream=stream,
                               quiet_interval=0.0001)
        _drive(progress, 1024)
        written = stream.getvalue()
        assert "\r" not in written
        assert written.count("\n") >= 1

    def test_redraws_are_throttled(self) -> None:
        """Ten thousand steps do not make ten thousand lines."""
        stream = _Stream(tty=False)
        progress = ProgressReporter(total_steps=10000, stream=stream,
                               quiet_interval=3600.0)
        _drive(progress, 10000)
        assert stream.getvalue().count("\n") <= 1

    def test_close_draws_the_last_line_once(self) -> None:
        """The final state is always shown, and closing twice is safe."""
        stream = _Stream(tty=False)
        progress = ProgressReporter(total_steps=10, stream=stream,
                               quiet_interval=3600.0)
        _drive(progress, 10)
        progress.close()
        progress.close()
        assert stream.getvalue().count("100.0%") == 1

    def test_close_ends_the_line_on_a_terminal(self) -> None:
        """So whatever prints next starts on its own row."""
        stream = _Stream(tty=True)
        ProgressReporter(stream=stream).close()
        assert stream.getvalue().endswith("\n")


class TestWithARun:
    """The bar as a reporter, driven by the runner."""

    def test_the_runner_drives_and_closes_it(self, tmp_path) -> None:
        """No cleanup of its own: run() closes its reporters."""
        csv = tmp_path / "plant.csv"
        csv.write_text("t,power\n" + "".join(
            f"{i * 0.5},{i}\n" for i in range(64)), encoding="utf-8")
        stream = _Stream(tty=False)
        # 64 rows at half a second: the last one reuses the interval
        # before it, there being nothing after it to measure.
        progress = ProgressReporter(total_time=32.0, stream=stream,
                               quiet_interval=3600.0)
        with CsvSource(csv, time_column="t") as source:
            taken = run(source=source, twin=_Echo(), reporters=progress)
        assert taken == 64
        assert progress.steps == 64
        assert progress.model_time == pytest.approx(32.0)
        assert "100.0%" in stream.getvalue()

    def test_it_is_closed_even_when_the_run_raises(self, tmp_path) -> None:
        """The line is ended before the traceback reaches the terminal."""
        csv = tmp_path / "plant.csv"
        csv.write_text("t,power\n0,1\n1,2\n", encoding="utf-8")
        stream = _Stream(tty=False)
        progress = ProgressReporter(stream=stream, quiet_interval=3600.0)
        with pytest.raises(RuntimeError, match="no"):
            with CsvSource(csv, time_column="t") as source:
                run(source=source, twin=_Angry(), reporters=progress)
        assert "steps" in stream.getvalue()


class TestValidation:
    """The constructor refuses what it cannot render."""

    def test_both_totals_is_a_contradiction(self) -> None:
        """A run is counted one way or the other."""
        with pytest.raises(ValueError, match="not both"):
            ProgressReporter(total_steps=10, total_time=10.0)

    @pytest.mark.parametrize("kwargs", [
        {"total_steps": 0}, {"total_steps": -1}, {"total_time": 0.0},
        {"total_time": -1.0}, {"width": 0}, {"interval": 0.0},
        {"quiet_interval": -1.0},
    ])
    def test_unusable_settings_are_refused(self, kwargs) -> None:
        """Each bound is checked, and the message names the value."""
        with pytest.raises(ValueError):
            ProgressReporter(**kwargs)

    def test_repr_says_what_it_counts_against(self) -> None:
        """Readable in a debugger and in a log."""
        assert "400 steps" in repr(ProgressReporter(total_steps=400))
        assert "60.0 min" in repr(ProgressReporter(total_time=3600.0))
        assert "2.00 h" in repr(ProgressReporter(total_time=7200.0))
        assert "no total" in repr(ProgressReporter())


class _Echo:  # pylint: disable=too-few-public-methods
    """A stand-in twin that returns what it is given."""

    def step(self, inputs):
        """Return the inputs as the converged context."""
        return type("Ctx", (), {"data": dict(inputs)})()


class _Angry:  # pylint: disable=too-few-public-methods
    """A stand-in twin that fails on the second step."""

    def __init__(self) -> None:
        self._seen = 0

    def step(self, inputs):
        """Raise once a step has been taken."""
        self._seen += 1
        if self._seen > 1:
            raise RuntimeError("no")
        return type("Ctx", (), {"data": dict(inputs)})()


def test_the_module_is_standard_library_only() -> None:
    """The bar must not drag a dependency into dt_tools.io."""
    source = (re.sub(r'""".*?"""', "", __import__(
        "pathlib").Path(__import__("dt_tools.io.progress", fromlist=["x"])
                        .__file__).read_text(encoding="utf-8"), flags=re.S))
    imported = set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", source,
                              flags=re.M))
    allowed = {"__future__", "math", "sys", "time", "collections.abc",
               "typing", "dt_tools.io.reporters"}
    assert imported <= allowed, imported - allowed
