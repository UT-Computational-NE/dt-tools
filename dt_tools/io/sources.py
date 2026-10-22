"""Where a step's inputs come from.

A source produces the dictionary handed to
:meth:`~dt_tools.core.twin.Twin.step`: rod positions, detector counts, a step
size.  It is deliberately not a component -- see the module docstring of
:mod:`dt_tools.io`.
"""

# pylint: disable=too-many-lines
# The network classes share helpers with the rest of the module; split
# them out if the module grows further.

from __future__ import annotations

import csv
import time
import socket
import select
import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any

try:
    import msgpack
except ImportError:
    msgpack = None
try:
    import zmq
except ImportError:
    zmq = None
try:
    import numpy as np
except ImportError:
    np = None

__all__ = [
    "Averaged",
    "CsvSource",
    "Joined",
    "LateEventError",
    "SocketSource",
    "Source",
    "as_seconds",
    "ZmqSource",
    "StaleSampleError",
]

#: Fields past the end of the header. DictReader's default restkey is None,
#: which would enter the context as a key; a sentinel makes the row detectable.
_EXTRA_FIELDS = "\x00dt_tools_extra_fields"

#: Fields the header names but the row omits. Default restval is None, which
#: would enter the context as a value.
_MISSING_FIELD = "\x00dt_tools_missing_field"


def _maybe_float(text: str) -> Any:
    """Convert a field to a float where it is one, leaving anything else.

    A recorded run usually holds numbers, but a mode flag or an operator note
    is a string, and coercing it would be worse than carrying it through.

    Args:
        text: The raw field.

    Returns:
        A float, or the original string.
    """
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def as_seconds(value: Any) -> float:
    """A moment as POSIX seconds, from a number, an ISO stamp or a datetime.

    A number is taken to be seconds already.  A stamp or datetime without a
    time zone is read as UTC -- a label, not a conversion -- so two streams
    stamped the same way agree whatever zone the machine running the twin
    is set to.

    Args:
        value: Seconds, an ISO 8601 string, or a :class:`~datetime.datetime`.

    Returns:
        Seconds since the POSIX epoch.

    Raises:
        ValueError: If a string is not an ISO 8601 moment.
        TypeError: If *value* is none of the three.
    """
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.strip())
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()
    raise TypeError(
        f"a moment must be seconds, an ISO 8601 string or a datetime, got "
        f"{type(value).__name__}"
    )


class Source(ABC):
    """Produces one step's inputs at a time.

    Subclasses implement :meth:`read`.  Iterating a source yields inputs until
    it is exhausted, and it works as a context manager, so the usual shape is::

        with CsvSource("run.csv") as source:
            for inputs in source:
                twin.step(inputs)
    """

    @abstractmethod
    def read(self) -> dict[str, Any] | None:
        """Return the next step's inputs.

        Returns:
            A mapping of context key to value, or None when the source is
            exhausted.
        """

    def poll(self) -> dict[str, Any] | None:
        """Return the next step's inputs if they are available now.

        A non-blocking :meth:`read`: None means nothing is available *yet*
        as well as nothing ever again.  A finite source has everything
        available, so the default is :meth:`read`; a live one -- a socket,
        a feed from another computer -- overrides it to return what has
        arrived and never wait for more.  :class:`Joined` reads its events
        this way, so a quiet event stream cannot stall the twin.

        Returns:
            A mapping of context key to value, or None.
        """
        return self.read()

    def close(self) -> None:
        """Release whatever the source holds.  A no-op by default."""

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield inputs until the source is exhausted."""
        while True:
            inputs = self.read()
            if inputs is None:
                return
            yield inputs

    def __enter__(self) -> "Source":
        """Return self, so a source can be used in a ``with`` block."""
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Close the source, however the block ended."""
        self.close()


class CsvSource(Source):
    """Replays a recorded run from a CSV file.

    The file has one row per sample and a header naming the columns.  Values
    that parse as numbers become floats; anything else is carried through
    unchanged.

    **The step size is forward-differenced.**  With a *time_column*, the ``dt``
    published with a row is the interval to the *next* row -- the time the step
    is about to advance over, which is what a twin needs, rather than the one
    it just covered.  The final row reuses the interval before it, since there
    is nothing after it to measure.

    One row is always held in hand, so a malformed row is reported one read
    before it would have been returned, and a malformed first row at
    construction.

    A row that does not match the header is rejected: extra fields would
    arrive under a ``None`` context key, and a short row as ``None`` values.

    Example:
        >>> source = CsvSource(
        ...     "2026_03_17.csv",
        ...     key_map={"TR": "rod_TR", "Power": "measured_power"},
        ...     time_column="timestamp",
        ... )

    Args:
        path: The CSV file.
        key_map: Column name to context key.  Columns not mentioned keep their
            own name; pass *only_mapped* to drop them instead.
        time_column: Column holding the time of each row: seconds, or an
            ISO 8601 stamp (read by :func:`as_seconds`).  It is consumed to
            produce *dt_key* rather than published as it stands.
        dt_key: Context key the derived step size is published under, or
            None to publish none.  Without one the time need not increase,
            only be present -- an event log can hold two records at the
            same moment.
        only_mapped: Publish only the columns named in *key_map*.
        time_key: Also publish each row's own time, in POSIX seconds, under
            this key.  Requires *time_column*.  What lets a stream be
            aligned with another -- see :class:`Joined`.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file has no header, *time_column* is absent, or
            *time_key* is given without it.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        key_map: Mapping[str, str] | None = None,
        time_column: str | None = None,
        dt_key: str | None = "dt",
        only_mapped: bool = False,
        time_key: str | None = None,
    ) -> None:
        if time_key is not None and time_column is None:
            raise ValueError(
                "time_key publishes the time column's value, so it needs "
                "time_column"
            )
        self.path = Path(path)
        self.key_map = dict(key_map or {})
        self.time_column = time_column
        self.dt_key = dt_key
        self.only_mapped = bool(only_mapped)
        self.time_key = time_key

        # Held open for the life of the source; a `with` would shut it before
        # the first read. utf-8-sig strips a spreadsheet's byte-order mark,
        # which under plain utf-8 becomes part of the first column's name.
        self._handle = self.path.open(  # pylint: disable=consider-using-with
            newline="", encoding="utf-8-sig"
        )
        self._reader = csv.DictReader(
            self._handle, restkey=_EXTRA_FIELDS, restval=_MISSING_FIELD
        )
        if self._reader.fieldnames is None:
            self.close()
            raise ValueError(f"{self.path}: the file is empty, so it has no header")
        if time_column is not None and time_column not in self._reader.fieldnames:
            columns = list(self._reader.fieldnames)
            self.close()
            raise ValueError(
                f"{self.path}: time_column {time_column!r} is not one of the "
                f"columns {columns}"
            )
        self._pending: dict[str, Any] | None = self._next_row()
        self._last_dt: float | None = None

    @property
    def columns(self) -> list[str]:
        """The header, in file order."""
        return list(self._reader.fieldnames or [])

    def _next_row(self) -> dict[str, Any] | None:
        """Read one raw row, or None at end of file.

        Returns:
            The row with numeric fields converted, or None at end of file.

        Raises:
            ValueError: If the row does not match the header.
        """
        for row in self._reader:
            line = self._reader.line_num
            if _EXTRA_FIELDS in row:
                extra = row[_EXTRA_FIELDS]
                raise ValueError(
                    f"{self.path}: line {line} has "
                    f"{len(self.columns) + len(extra)} fields but the header "
                    f"names {len(self.columns)}; the extra values are "
                    f"{extra!r}"
                )
            short = sorted(
                name for name, value in row.items()
                if value == _MISSING_FIELD
            )
            if short:
                raise ValueError(
                    f"{self.path}: line {line} supplies no value for "
                    f"{short}; the file may be truncated"
                )
            return {name: _maybe_float(value) for name, value in row.items()}
        return None

    def _publish(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Translate a raw row into context keys."""
        inputs: dict[str, Any] = {}
        for column, value in row.items():
            if column == self.time_column:
                continue
            if column in self.key_map:
                inputs[self.key_map[column]] = value
            elif not self.only_mapped:
                inputs[column] = value
        return inputs

    def read(self) -> dict[str, Any] | None:
        """Return the next row's inputs, with a derived step size.

        Returns:
            The inputs, or None at end of file.

        Raises:
            ValueError: If the time column does not increase.
        """
        row = self._pending
        if row is None:
            return None
        self._pending = self._next_row()
        inputs = self._publish(row)

        if self.time_column is not None and self.dt_key is not None:
            inputs[self.dt_key] = self._interval(row)
        if self.time_key is not None:
            inputs[self.time_key] = self._clock(row)
        return inputs

    def _seconds(self, row: Mapping[str, Any]) -> float:
        """The row's time, as the seconds the step size is differenced from."""
        return as_seconds(row[self.time_column])

    def _clock(self, row: Mapping[str, Any]) -> float:
        """The row's time as POSIX seconds, for *time_key*.

        The same as :meth:`_seconds` here; a reader that measures its
        seconds from somewhere else overrides this to say where.
        """
        return self._seconds(row)

    def _interval(self, row: Mapping[str, Any]) -> float:
        """The step size to publish with *row*.

        Raises:
            ValueError: If time does not increase, which would give a step of
                zero or a negative one and fail further in.
        """
        if self._pending is None:
            if self._last_dt is None:
                raise ValueError(
                    f"{self.path}: a single row gives no interval to step "
                    f"over; either add a row or drop time_column and supply "
                    f"{self.dt_key!r} yourself"
                )
            return self._last_dt

        now = self._seconds(row)
        nxt = self._seconds(self._pending)
        if nxt <= now:
            raise ValueError(
                f"{self.path}: {self.time_column!r} must increase, but "
                f"{nxt} follows {now}"
            )
        self._last_dt = nxt - now
        return self._last_dt

    def close(self) -> None:
        """Close the file."""
        if not self._handle.closed:
            self._handle.close()

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"CsvSource({str(self.path)!r})"


class Averaged(Source):
    """A source read in windows, each published as one time-weighted mean.

    A plant records at the rate its instruments run -- ten rows a second for
    a console -- and a transient model steps at that rate.  A steady-state
    model does not: a diffusion balance and a poison inventory are written
    for conditions that hold over an hour, and stepping them ten times a
    second states nothing the hour did not.  This wraps any source and
    serves it an hour at a time.

    Rows are pulled from the wrapped source until their step sizes add up
    to *interval*, and one row is published in their place:

    * ``dt`` is the span the rows covered.  It is at least *interval*, by
      up to one of the wrapped source's steps.
    * A key that every row in the window carries as a number is published
      as its mean, weighted by each row's own ``dt``, so an uneven time
      base is averaged correctly.
    * Any other key -- a mode string, an operator's note, a key some rows
      lack -- is published as the last value seen.  A window that ends in
      ``PULSE`` says so.

    The last window is published however short it is: a run that ends
    twenty minutes into an hour still covers those twenty minutes.

    Example:
        >>> with Averaged(CsvSource("plant.csv", time_column="t"),
        ...               interval=3600.0) as source:
        ...     run(twin, source)

    Args:
        source: The source to read in windows.
        interval: Model time per published step, s.
        dt_key: Context key the wrapped source publishes its step size
            under, and the one the span is published under.
        spread_suffix: Also publish each averaged key's time-weighted
            standard deviation over the window, under the key with this
            suffix.  None publishes none.  A steady-state model can then
            tell an hour that held from one that ramped.
        time_key: A key holding each row's own time, published as the
            window's *start* -- its first row's -- rather than averaged,
            so a window reads as ``[time, time + dt)``.

    Raises:
        ValueError: If *interval* is not positive, or *spread_suffix* is
            an empty string.
    """

    def __init__(
        self,
        source: Source,
        *,
        interval: float,
        dt_key: str = "dt",
        spread_suffix: str | None = None,
        time_key: str | None = None,
    ) -> None:
        if interval <= 0.0:
            raise ValueError(f"interval must be > 0, got {interval}")
        if spread_suffix is not None and not str(spread_suffix):
            raise ValueError(
                "spread_suffix must name a suffix, or be None to publish "
                "no spread"
            )
        self.source = source
        self.interval = float(interval)
        self.dt_key = str(dt_key)
        self.time_key = time_key
        self.spread_suffix = (
            None if spread_suffix is None else str(spread_suffix)
        )

    def read(self) -> dict[str, Any] | None:
        """Return the next window's inputs, or None when the source is done.

        Raises:
            KeyError: If a row carries no step size.
            ValueError: If a row's step size is not positive.
        """
        rows: list[Mapping[str, Any]] = []
        span = 0.0
        while span < self.interval:
            row = self.source.read()
            if row is None:
                break
            step = float(row[self.dt_key])
            if step <= 0.0:
                raise ValueError(
                    f"{self!r}: {self.dt_key!r} must be > 0 to weight a "
                    f"window, got {step}"
                )
            rows.append(row)
            span += step
        if not rows:
            return None
        return self._combine(rows, span)

    def _combine(
        self, rows: list[Mapping[str, Any]], span: float
    ) -> dict[str, Any]:
        """Fold one window's rows into the row to publish.

        Args:
            rows: The rows in the window, oldest first.
            span: Their step sizes summed.

        Returns:
            The averaged row.
        """
        inputs: dict[str, Any] = {}
        keys: dict[str, None] = {}
        for row in rows:
            for key in row:
                keys.setdefault(key, None)
        for key in keys:
            if key == self.dt_key:
                continue
            if key == self.time_key:
                inputs[key] = rows[0][key]
                continue
            if all(_is_number(row.get(key)) for row in rows):
                weights = [float(row[self.dt_key]) for row in rows]
                values = [float(row[key]) for row in rows]
                mean = sum(w * v for w, v in zip(weights, values)) / span
                inputs[key] = mean
                if self.spread_suffix is not None:
                    variance = sum(
                        w * (v - mean) ** 2 for w, v in zip(weights, values)
                    ) / span
                    inputs[key + self.spread_suffix] = math.sqrt(
                        max(variance, 0.0)
                    )
            else:
                inputs[key] = next(
                    row[key] for row in reversed(rows) if key in row
                )
        inputs[self.dt_key] = span
        return inputs

    def close(self) -> None:
        """Close the wrapped source."""
        self.source.close()

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"Averaged({self.source!r}, interval={self.interval})"


def _is_number(value: Any) -> bool:
    """Whether *value* can be averaged: a real number, and not a bool.

    A bool is a number to Python, but a mean of flags is a fraction of a
    window rather than a flag, so it is carried through as the last value.
    """
    return isinstance(value, Real) and not isinstance(value, bool)


class LateEventError(RuntimeError):
    """Raised by a :class:`Joined` asked to refuse an event that arrived
    after the step it belongs to had passed.

    Attributes:
        event: The event.
        late_by: How far it fell before the step it arrived in, s.
    """

    def __init__(self, event: Mapping[str, Any], late_by: float) -> None:
        self.event = dict(event)
        self.late_by = float(late_by)
        super().__init__(
            f"an event stamped {late_by:.3g} s before the step it arrived "
            f"in: {self.event!r}"
        )


class Joined(Source):  # pylint: disable=too-many-instance-attributes
    """A stepped source, with a second stream's events attached by time.

    The *primary* source steps the twin -- a console recording, averaged or
    not -- and each of its steps covers ``[time, time + dt)``.  The *events*
    source is any source whose rows carry a time: an experiment log read
    from a file, a feed from another computer.  Each step is published with
    every event that falls in its window, as a list under *events_key* --
    empty when nothing happened, so a component can always require it.

    Events are read with :meth:`Source.poll`, never :meth:`Source.read`:
    a live event stream with nothing to say does not stall the twin.  One
    event past the current window is held back for the step it belongs to.

    **Late events.**  A live event stamped inside a window that has already
    been published arrives in a later one.  With ``late="apply"`` it is
    attached to the step it arrives in, with ``late_by`` added -- how many
    seconds before that step's start it was stamped -- and counted in
    :attr:`late`; with ``late="raise"`` it raises :class:`LateEventError`.
    In a replay the only late events are those stamped before the first
    step.

    **Order.**  Events must arrive in time order; one that goes back in
    time raises, since a log out of order is a data problem worth hearing
    about.  Equal times are fine.

    **Clocks.**  Each event's own stamp is trusted, plus *offset*: events
    stamped by another computer need the two clocks to agree, or the
    difference stated here.

    **After the last step.**  At :meth:`close`, whatever the events source
    still holds -- everything left in a file, whatever a live feed has
    queued -- is collected into :attr:`unmatched` and warned about rather
    than dropped silently.

    Join after averaging, not before: :class:`Averaged` carries a
    non-numeric value as the last one in its window, so a window holding
    two lists would keep one.

    Example:
        >>> log = CsvSource("irradiations.csv", time_column="time",
        ...                 time_key="time", dt_key=None)
        >>> console = ChainedCsvSource("2026_08_*.csv", time_column="Timestamp",
        ...                            time_key="time")
        >>> with Joined(console, log) as source:
        ...     run(twin, source)

    Args:
        primary: The source that steps the twin.  Its rows must carry
            *time_key* and *dt_key*.
        events: The event stream.  Its rows must carry *time_key*, as
            seconds or an ISO 8601 stamp.
        time_key: Key holding the time, in both.
        dt_key: Key holding the primary's step size.
        events_key: Key the list of events is published under.
        offset: Seconds added to every event's stamp, for a clock that
            disagrees with the primary's.
        late: ``"apply"`` or ``"raise"``.

    Raises:
        ValueError: If *late* is neither.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        primary: Source,
        events: Source,
        *,
        time_key: str = "time",
        dt_key: str = "dt",
        events_key: str = "events",
        offset: float = 0.0,
        late: str = "apply",
    ) -> None:
        if late not in ("apply", "raise"):
            raise ValueError(f"late must be 'apply' or 'raise', got {late!r}")
        self.primary = primary
        self.events = events
        self.time_key = time_key
        self.dt_key = dt_key
        self.events_key = events_key
        self.offset = float(offset)
        self.on_late = late
        #: Events applied after the step they were stamped in.
        self.late = 0
        #: Events left over after the last step, filled at :meth:`close`.
        self.unmatched: list[dict[str, Any]] = []
        self._held: dict[str, Any] | None = None
        self._last = -math.inf

    def read(self) -> dict[str, Any] | None:
        """The primary's next step, with the events in its window.

        Returns:
            The step, with *events_key* added, or None when the primary is
            exhausted.

        Raises:
            KeyError: If a primary row lacks its time or step size, or an
                event lacks its time.
            ValueError: If an event goes back in time.
            LateEventError: If an event is late and *late* is ``"raise"``.
        """
        row = self.primary.read()
        if row is None:
            return None
        start = as_seconds(row[self.time_key])
        end = start + float(row[self.dt_key])
        attached: list[dict[str, Any]] = []
        while True:
            event = self._held if self._held is not None else self._next()
            self._held = None
            if event is None:
                break
            stamp = event[self.time_key]
            if stamp >= end:
                self._held = event
                break
            if stamp < start:
                event = self._late(event, start - stamp)
            attached.append(event)
        joined = dict(row)
        joined[self.events_key] = attached
        return joined

    def _next(self) -> dict[str, Any] | None:
        """The next event, its stamp in POSIX seconds, or None for now."""
        event = self.events.poll()
        if event is None:
            return None
        if self.time_key not in event:
            raise KeyError(
                f"{self!r}: an event carries no {self.time_key!r} to place "
                f"it by: {event!r}"
            )
        stamp = as_seconds(event[self.time_key]) + self.offset
        if stamp < self._last:
            raise ValueError(
                f"{self!r}: events must arrive in time order, but one "
                f"stamped {stamp} follows one stamped {self._last}: {event!r}"
            )
        self._last = stamp
        return {**event, self.time_key: stamp}

    def _late(self, event: dict[str, Any], late_by: float) -> dict[str, Any]:
        """Apply the late policy to an event stamped before this step."""
        if self.on_late == "raise":
            raise LateEventError(event, late_by)
        if self.late == 0:
            warnings.warn(
                f"{self!r}: an event arrived {late_by:.3g} s after the step "
                f"it belongs to and is applied to the next; the count is in "
                f".late and each carries late_by",
                stacklevel=3,
            )
        self.late += 1
        return {**event, "late_by": late_by}

    def close(self) -> None:
        """Collect what the events source still holds, then close both."""
        leftover = [] if self._held is None else [self._held]
        self._held = None
        while (event := self._next()) is not None:
            leftover.append(event)
        self.unmatched.extend(leftover)
        if leftover:
            warnings.warn(
                f"{self!r}: {len(leftover)} event(s) fell after the last "
                f"step, the first stamped {leftover[0][self.time_key]}; they "
                f"are in .unmatched",
                stacklevel=2,
            )
        self.primary.close()
        self.events.close()

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"Joined({self.primary!r}, {self.events!r})"

class StaleSampleError(RuntimeError):
    """A sample older than the permitted age."""  
#: Envelope version accepted by the network sources.
ENVELOPE_VERSION = 1

def _require_numpy(arrays: bool, reader: str) -> None:
    if arrays and np is None:
        raise ImportError(
            f"{reader}(arrays=True) requires numpy; install it, or pass "
            "arrays=False to receive lists"
        )

def _as_array(value: Any) -> Any:
    """Convert a list of numbers to a numpy array."""
    if not isinstance(value, list):
        return value
    try:
        array = np.asarray(value)
    except ValueError:  # ragged
        return value
    return array if array.dtype.kind in "biuf" else value

def _unwrap(
    message: Any, max_age: float | None, reader: str, arrays: bool
) -> dict[str, Any]:
    """Validate a decoded envelope and return its data.
 
    The envelope is defined in :class:`SocketSource` and :class:`ZmqSource`.
 
    Args:
        message: Decoded envelope.
        max_age: Maximum sample age, s; None disables the check.
        reader: Calling class, for error messages.
        arrays: Convert top-level lists of numbers by :func:`_as_array`.
 
    Raises:
        ValueError: If the envelope is malformed or of another version.
        StaleSampleError: If the sample exceeds *max_age*.
    """
    if not isinstance(message, dict):
        raise ValueError(
            f"{reader} expected a MessagePack map, got {type(message).__name__}"
        )
    version = message.get("v")
    if version != ENVELOPE_VERSION or isinstance(version, bool):
        raise ValueError(
            f"{reader} speaks envelope version {ENVELOPE_VERSION}, "
            f"sender sent {version!r}"
        )
    timestamp_ns = message.get("timestamp_ns")
    if not isinstance(timestamp_ns, int) or isinstance(timestamp_ns, bool):
        raise ValueError(
            f"{reader} envelope requires integer 'timestamp_ns', "
            f"got {type(timestamp_ns).__name__}"
        )
    data = message.get("data")
    if not isinstance(data, dict):
        raise ValueError(
            f"{reader} envelope requires map 'data', got {type(data).__name__}"
        )
    if max_age is not None:
        age = (time.time_ns() - timestamp_ns) / 1e9
        if age > max_age:
            raise StaleSampleError(
                f"{reader} sample is {age:.3f} s old; maximum allowed age "
                f"is {max_age:.3f} s"
            )
    if not arrays:
        return data
    return {key: _as_array(value) for key, value in data.items()}

def _check_limits(timeout: float | None, max_age: float | None) -> None:
    if timeout is not None and timeout <= 0.0:
        raise ValueError(f"timeout must be > 0 or None, got {timeout}")
    if max_age is not None and max_age <= 0.0:
        raise ValueError(f"max_age must be > 0 or None, got {max_age}")
class SocketSource(Source):
    """Inputs received over TCP.
 
    The source connects as a client.  The sender transmits MessagePack
    envelopes, concatenated without length prefix or delimiter::
 
        {"v": 1, "timestamp_ns": <int>, "data": {<str>: <value>}}
 
    ``v`` is the envelope version.  ``timestamp_ns`` is the send time in
    Unix nanoseconds.  ``data`` holds the inputs; a value is null, bool,
    int, float, str or a list of these.  Other fields are ignored.
 
    :meth:`read` returns ``data``. 
    If  ``arrays = True``, lists of numbers or bools are converted into numpy arrays before
    being provided.
 
    Args:
        host: Sender address.
        port: Sender port.
        timeout: Maximum wait per :meth:`read`, s; None waits indefinitely.
        max_age: Maximum sample age by the sender's clock, s; None
            disables the check.
        drain: Return only the newest envelope already received.  Unsuitable
            for an event stream given to :class:`Joined`.
        max_buffer: Maximum size of one envelope, bytes.
        arrays: Return lists of numbers as numpy arrays; False returns
            lists and does not require numpy.
 
    Raises:
        ImportError: If msgpack, or numpy with *arrays*, is not installed.
        ValueError: If *timeout*, *max_age* or *max_buffer* is not positive.
        OSError: If the connection fails.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout: float | None = None,
        max_age: float | None = None,
        drain: bool = False,
        max_buffer: int = 8 * 1024 * 1024,
        arrays: bool = True,
    ) -> None:
        if msgpack is None:
            raise ImportError("SocketSource requires msgpack")
        _require_numpy(arrays, "SocketSource")
        _check_limits(timeout, max_age)
        if max_buffer <= 0:  # msgpack reads 0 as unlimited
            raise ValueError(f"max_buffer must be > 0, got {max_buffer}")

        self._max_age = max_age
        self._arrays = arrays
        self._drain = drain
        self._max_buffer = max_buffer
        self._unpacker = msgpack.Unpacker(raw=False, max_buffer_size=max_buffer)
        self._fed = 0
        self._consumed = 0
        self._socket = socket.create_connection((host, port), timeout=timeout)

    def read(self) -> dict[str, Any] | None:
        """Return the next sample, or None when the sender closes.
 
        Raises:
            TimeoutError: If no data arrives within *timeout*.
            ConnectionError: If the sender closes within an envelope.
            ValueError: If an envelope is malformed or exceeds *max_buffer*.
            StaleSampleError: If a sample exceeds *max_age*.
        """
        return self._take(block=True)

    def poll(self) -> dict[str, Any] | None:
        """Return the next sample if fully received, otherwise None.
 
        Raises:
            As :meth:`read`, except :class:`TimeoutError`.
        """
        return self._take(block=False)

    def _take(self, block: bool) -> dict[str, Any] | None:
        """Return the next sample, waiting only if *block*."""
        message = self._next_message(block)
        if message is None:
            return None
        if self._drain:
            while (newer := self._buffered_message()) is not None:
                message = newer
        return _unwrap(message, self._max_age, "SocketSource", self._arrays)

    def _next_message(self, block: bool) -> Any | None:
        """Return the next decoded envelope.
 
        None indicates end of stream or, if not *block*, no complete
        envelope.  A partial envelope is retained for the next call.
        """
        while True:
            message = self._buffered_message()
            if message is not None:
                return message
            if not block and not select.select([self._socket], [], [], 0)[0]:
                return None
            try:
                chunk = self._socket.recv(65536)
            except TimeoutError as exc:
                raise TimeoutError("Timed out waiting for socket input") from exc
            if not chunk:
                if self._fed > self._consumed:
                    raise ConnectionError(
                        "Sender closed mid-envelope; stream is truncated"
                    )
                return None
            self._fed += len(chunk)
            try:
                self._unpacker.feed(chunk)
            except msgpack.BufferFull as exc:
                raise ValueError(
                    f"SocketSource envelope exceeds max_buffer "
                    f"({self._max_buffer} bytes)"
                ) from exc

    def _buffered_message(self) -> Any | None:
        """Return a complete buffered envelope, or None."""
        try:
            message = next(self._unpacker)
        except StopIteration:
            return None
        self._consumed = self._unpacker.tell()
        return message

    def close(self) -> None:
        """Close the connection."""
        self._socket.close()


class ZmqSource(Source):
    """Inputs received over a ZeroMQ SUB socket.
 
    The sender publishes messages of one frame, ``[payload]``, or two,
    ``[topic, payload]``.  The payload is a MessagePack envelope::
 
        {"v": 1, "timestamp_ns": <int>, "data": {<str>: <value>}}
 
    ``v`` is the envelope version.  ``timestamp_ns`` is the send time in
    Unix nanoseconds.  ``data`` holds the inputs; a value is null, bool,
    int, float, str or a list of these.  Other fields are ignored.
 
    :meth:`read` returns ``data``, with lists of numbers as numpy arrays
    if *arrays*.
 
    Args:
        host: Sender address.
        port: Sender port.
        topic: Accept only two-frame messages with exactly this topic.
            ZeroMQ subscriptions match by prefix; other topics sharing the
            prefix are discarded.  None accepts all messages.
        timeout: Maximum wait per receive, s; a discarded message restarts
            it.  None waits indefinitely.
        max_age: Maximum sample age by the sender's clock, s; None
            disables the check.
        arrays: Return lists of numbers as numpy arrays; False returns
            lists and does not require numpy.
 
    Raises:
        ImportError: If pyzmq, msgpack, or numpy with *arrays*, is not
            installed.
        TypeError: If *topic* is neither bytes nor None.
        ValueError: If *timeout* or *max_age* is not positive.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        topic: bytes | None = None,
        timeout: float | None = None,
        max_age: float | None = None,
        arrays: bool = True,
    ) -> None:
        if zmq is None or msgpack is None:
            raise ImportError("ZmqSource requires pyzmq and msgpack")
        _require_numpy(arrays, "ZmqSource")
        if topic is not None and not isinstance(topic, bytes):
            raise TypeError(
                f"topic must be bytes or None, got {type(topic).__name__}"
            )
        _check_limits(timeout, max_age)

        self._topic = topic
        self._max_age = max_age
        self._arrays = arrays
        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SUBSCRIBE, topic or b"")
        if timeout is not None:
            self._socket.setsockopt(zmq.RCVTIMEO, round(timeout * 1000))
        self._socket.connect(f"tcp://{host}:{port}")

    def read(self) -> dict[str, Any] | None:
        """Return the next accepted sample.
 
        Raises:
            TimeoutError: If no message arrives within *timeout*.
            ValueError: If a message is malformed.
            StaleSampleError: If a sample exceeds *max_age*.
        """
        try:
            return self._receive(0)
        except zmq.Again as exc:
            raise TimeoutError("Timed out waiting for ZMQ input") from exc

    def poll(self) -> dict[str, Any] | None:
        """Return the next accepted sample if received, otherwise None.
 
        Raises:
            As :meth:`read`, except :class:`TimeoutError`.
        """
        try:
            return self._receive(zmq.NOBLOCK)
        except zmq.Again:
            return None

    def _receive(self, flags: int) -> dict[str, Any]:
        """Return the next sample on this source's topic.
 
        Raises:
            zmq.Again: If no message is available under *flags*.
            ValueError: If a message is malformed.
        """
        while True:
            frames = self._socket.recv_multipart(flags)
            if len(frames) not in (1, 2):
                raise ValueError(
                    f"ZmqSource expects one or two frames, got {len(frames)}"
                )
            if self._topic is None or frames[:-1] == [self._topic]:
                message = msgpack.unpackb(frames[-1], raw=False)
                return _unwrap(message, self._max_age, "ZmqSource", self._arrays)

    def close(self) -> None:
        """Close the socket."""
        self._socket.close()
