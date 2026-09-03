"""Where a step's inputs come from.

A source produces the dictionary handed to
:meth:`~dt_tools.core.twin.Twin.step`: rod positions, detector counts, a step
size.  It is deliberately not a component -- see the module docstring of
:mod:`dt_tools.io`.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

__all__ = ["CsvSource", "SocketSource", "Source"]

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
        time_column: Column holding a monotonically increasing time in
            seconds.  It is consumed to produce *dt_key* rather than published.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file has no header, or *time_column* is absent.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        key_map: Mapping[str, str] | None = None,
        time_column: str | None = None,
        dt_key: str = "dt",
        only_mapped: bool = False,
    ) -> None:
        self.path = Path(path)
        self.key_map = dict(key_map or {})
        self.time_column = time_column
        self.dt_key = dt_key
        self.only_mapped = bool(only_mapped)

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

        if self.time_column is not None:
            inputs[self.dt_key] = self._interval(row)
        return inputs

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

        now = float(row[self.time_column])
        nxt = float(self._pending[self.time_column])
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


class SocketSource(Source):
    """Reads a step's inputs from a socket.  **Not implemented.**

    The shape is fixed so the rest of the package can be written against it,
    but the wire format is undecided -- and it determines the dependency as
    well as the framing.  Three things it leaves open: whether a read blocks
    when no sample has arrived, how staleness is detected, and what a dropped
    connection does.

    Until then, poll in your own loop and pass the readings to
    :meth:`~dt_tools.core.twin.Twin.step`.

    Args:
        host: Address to read from.
        port: TCP port.

    Raises:
        NotImplementedError: Always, on construction.
    """

    def __init__(self, host: str, port: int) -> None:
        raise NotImplementedError(
            f"SocketSource({host!r}, {port}) is a placeholder: the wire "
            "format has not been chosen, so nothing here would agree with "
            "the plant. Poll in your own loop and pass the readings to "
            "twin.step(), or use CsvSource to replay a recorded run."
        )

    def read(self) -> dict[str, Any] | None:  # pragma: no cover - unreachable
        """Unreachable: construction always raises."""
        raise NotImplementedError
