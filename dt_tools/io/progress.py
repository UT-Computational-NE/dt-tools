"""A progress bar for a run, as a reporter.

    run(twin, source, [archive, ProgressReporter(total_time=86400.0)])

A reporter is handed every converged step, which is what a progress bar
needs to know, so the bar is one: added and dropped beside an archive or a
plot without the loop or the twin knowing, and closed by the runner like
any other.

It follows that the bar moves only when a step is taken.  A source that
blocks -- a socket waiting on a packet, a day of recording downloading --
stops the bar, because nothing is progressing then and a bar that kept
moving would be describing something that is not happening.

Standard library only, and it writes to stderr, so a run whose stdout is a
pipe or a file keeps its results clean and its bar visible.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any, TextIO

from dt_tools.io.reporters import Reporter

__all__ = ["ProgressReporter", "clock"]

#: Eighths of a block, so the bar moves smoothly rather than a character at
#: a time.  The empty string is the zero-width first element.
_BLOCKS = " ▏▎▍▌▋▊▉█"


def clock(seconds: float) -> str:
    """Seconds as a number a reader can hold, with its unit.

    Args:
        seconds: A duration.

    Returns:
        The duration in whichever of seconds, minutes or hours keeps it
        between one and a hundred or so.
    """
    if not math.isfinite(seconds):
        return "--"
    if seconds < 90.0:
        return f"{seconds:.0f} s"
    if seconds < 5400.0:
        return f"{seconds / 60.0:.1f} min"
    return f"{seconds / 3600.0:.2f} h"


def _countdown(seconds: float) -> str:
    """Seconds as ``mm:ss``, or ``h:mm:ss`` past an hour."""
    if not math.isfinite(seconds) or seconds < 0.0:
        return "--:--"
    minutes, second = divmod(int(seconds), 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour}:{minute:02d}:{second:02d}" if hour else f"{minute:02d}:{second:02d}"


# A rendered line is a bundle of independent settings -- what to count
# against, where to write, how wide, how often -- and each is a
# parameter a caller may want.
class ProgressReporter(Reporter):  # pylint: disable=too-many-instance-attributes
    """How far a run has got, on one line.

    Progress can be counted two ways and they answer different questions.
    *total_steps* counts the loop's own iterations, which is what a caller
    with a step cap knows.  *total_time* counts **model** time, which is
    what a caller replaying a recording knows: a day is a day however many
    rows it was sampled at, so the percentage means the same thing whatever
    step size is asked for.  Give one, and neither if the length is not
    known ahead -- the bar is then dropped and the line still carries the
    step count, the model time and the rate.

    On a terminal one line is rewritten in place, at most every *interval*
    seconds.  Anywhere else -- a log file, a CI transcript -- a whole line
    is written every *quiet_interval* seconds instead, so the history is
    kept rather than overwritten with control characters.

    Example:
        >>> with ProgressReporter(total_time=3600.0) as bar:
        ...     run(twin, source, [archive, bar])
        [██████▏             ]  31.0%  1116 s of model time  8402 steps ...

    Args:
        total_steps: Steps the run will take, if known.
        total_time: Model time the run will cover, in the units *dt_key*
            carries, if known.  Mutually exclusive with *total_steps*.
        dt_key: Context key holding the step size.  Read only when
            *total_time* was given, since that is the only thing model
            time is needed for.
        describe: Called with each converged step to label the line -- the
            day being replayed, the case being swept.  Its value is shown
            as given; returning ``""`` shows nothing.  Called only when the
            line is redrawn, not on every step.
        width: Bar width, characters.
        interval: Seconds between redraws on a terminal.
        quiet_interval: Seconds between lines when the stream is not a
            terminal.
        stream: Where the bar is written.  Standard error by default, so
            that redirecting a run's output does not swallow it.

    Raises:
        ValueError: If both totals are given, if either is not positive, or
            if *width* or an interval is not positive.
    """

    #: Steps between wall-clock reads.  Asking the clock on every one of
    #: several hundred thousand steps is waste; a modulo is not.
    _CHECK = 256

    def __init__(  # pylint: disable=too-many-arguments
        self,
        *,
        total_steps: int | None = None,
        total_time: float | None = None,
        dt_key: str = "dt",
        describe: Callable[[Mapping[str, Any]], str] | None = None,
        width: int = 20,
        interval: float = 0.2,
        quiet_interval: float = 30.0,
        stream: TextIO | None = None,
    ) -> None:
        if total_steps is not None and total_time is not None:
            raise ValueError(
                "give total_steps or total_time, not both: a run is counted "
                "in its own steps or in the model time it covers"
            )
        if total_steps is not None and total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {total_steps}")
        if total_time is not None and total_time <= 0.0:
            raise ValueError(f"total_time must be > 0, got {total_time}")
        if width < 1:
            raise ValueError(f"width must be >= 1, got {width}")
        if interval <= 0.0 or quiet_interval <= 0.0:
            raise ValueError("intervals must be > 0")

        self.total_steps = total_steps
        self.total_time = total_time
        self.dt_key = dt_key
        self.describe = describe
        self.width = int(width)
        self.interval = float(interval)
        self.quiet_interval = float(quiet_interval)
        self.stream = sys.stderr if stream is None else stream

        self._tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._start = time.monotonic()
        self._last = -math.inf
        self._steps = 0
        self._time = 0.0
        self._label = ""
        self._closed = False
        # Hot-path state, read and written on every step.  A countdown
        # beats a modulo, and summing the step size is skipped outright
        # where nothing asked for model time.
        self._left = self._CHECK
        self._timed = total_time is not None
        self._period = interval if self._tty else quiet_interval

    # -- State --------------------------------------------------------

    @property
    def steps(self) -> int:
        """Steps reported so far."""
        return self._steps

    @property
    def model_time(self) -> float:
        """Model time reported so far, in the units ``dt_key`` carries.

        Zero unless ``total_time`` was given: a bar counting steps is not
        asked about model time, and summing a key nobody reads is the one
        avoidable cost on a path that runs on every step of the run.
        """
        return self._time

    @property
    def fraction(self) -> float | None:
        """How much of the run is behind us, or None if the length is unknown."""
        if self.total_steps:
            return min(self._steps / self.total_steps, 1.0)
        if self.total_time:
            return min(self._time / self.total_time, 1.0)
        return None

    # -- Rendering ----------------------------------------------------

    def _bar(self, fraction: float) -> str:
        """The bar itself, to an eighth of a character."""
        eighths = int(round(fraction * self.width * 8))
        full, part = divmod(eighths, 8)
        return (_BLOCKS[-1] * full + (_BLOCKS[part] if part else "")).ljust(
            self.width
        )

    def line(self) -> str:
        """The line as it stands, without writing it.

        Returns:
            The rendered line.  Exposed so a caller can log it, and so the
            format can be asserted on without capturing a stream.
        """
        wall = time.monotonic() - self._start
        rate = self._steps / wall if wall > 0.0 else 0.0
        parts = []
        fraction = self.fraction
        if fraction is not None:
            remaining = (
                wall * (1.0 - fraction) / fraction if fraction > 0.0
                else math.inf
            )
            parts.append(f"[{self._bar(fraction)}] {100.0 * fraction:5.1f}%")
        if self._label:
            parts.append(self._label)
        if self._timed:
            parts.append(f"{clock(self._time)} of model time")
        parts.append(f"{self._steps} steps")
        parts.append(f"{rate:.0f}/s")
        if fraction is not None:
            parts.append(f"ETA {_countdown(remaining)}")
        return "  ".join(parts)

    def _write(self) -> None:
        """Put one frame on the stream."""
        line = self.line()
        if self._tty:
            self.stream.write(f"\r{line}\x1b[K")
        else:
            self.stream.write(f"{line}\n")
        self.stream.flush()

    # -- Reporter contract --------------------------------------------

    def report(self, state: Mapping[str, Any]) -> None:
        """Count a step, and redraw if enough wall time has passed.

        Counting a step is an increment and a decrement; the step size is
        summed only where a total in model time asked for it, and the clock
        is read once every :data:`_CHECK` steps rather than on each one.
        The whole path costs tens of nanoseconds against a step that costs
        hundreds of microseconds.

        Args:
            state: The converged context.  *dt_key* is read when counting
                model time, plus whatever *describe* looks at.
        """
        self._steps += 1
        if self._timed:
            try:
                self._time += state[self.dt_key]
            except (KeyError, TypeError):
                pass
        self._left -= 1
        if self._left:
            return
        self._left = self._CHECK
        wall = time.monotonic() - self._start
        if wall - self._last < self._period:
            return
        self._last = wall
        if self.describe is not None:
            self._label = str(self.describe(state))
        self._write()

    def close(self) -> None:
        """Draw the finished line and leave it.  Safe to call twice.

        The runner closes its reporters, so a bar added to a run needs no
        cleanup of its own -- including where the run ended by raising.
        """
        if self._closed:
            return
        self._closed = True
        self._write()
        if self._tty:
            self.stream.write("\n")
            self.stream.flush()

    def __repr__(self) -> str:
        """Return a string representation."""
        against = (f"{self.total_steps} steps" if self.total_steps
                   else f"{clock(self.total_time)}" if self.total_time
                   else "no total")
        return f"ProgressReporter({self._steps} steps, against {against})"
