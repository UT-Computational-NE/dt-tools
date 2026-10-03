"""A recording split across several CSV files, read as one run.

:class:`ChainedCsvSource` reads one file, a glob or a list of files as a
single stream, a row at a time.  The caller names the column holding each
row's time -- ISO 8601 stamps or seconds -- and passes the map from column
names to context keys, so nothing about any one site is built in.

Example:
    >>> with ChainedCsvSource("data/2026_08_*.csv", time_column="Timestamp",
    ...                       key_map={"Tran": "rod_TR"}) as source:
    ...     for inputs in source:
    ...         twin.step(inputs)

Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any

from dt_tools.io.sources import CsvSource, Source, as_seconds

__all__ = ["ChainedCsvSource"]


def _moment(value: Any) -> Any:
    """A time-column value as something two of can be subtracted.

    A stamp becomes a zone-aware datetime, a stamp without a zone read as
    UTC, as :func:`as_seconds` reads one.  A number stays a number.
    """
    if isinstance(value, str):
        value = datetime.fromisoformat(value.strip())
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(
            tzinfo=timezone.utc)
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value)
    raise TypeError(
        f"a time column must hold seconds or ISO 8601 stamps, got "
        f"{type(value).__name__}"
    )


class _RunFileReader(CsvSource):
    """One file of a :class:`ChainedCsvSource`.

    The time column is rewritten as seconds since the first row of the
    whole run.  That keeps time continuous from one file to the next, and
    keeps the numbers small: differencing two POSIX stamps a tenth of a
    second apart in floating point loses about a microsecond.

    Args:
        path: The file.
        epoch: A one-element list shared by every file of the run, holding
            the run's first time, or None until the first row is read.
        **kwargs: Passed to :class:`CsvSource`.
    """

    def __init__(self, path: str | Path, epoch: list[Any], **kwargs: Any
                 ) -> None:
        # Before super().__init__, which reads the first row.
        self._epoch = epoch
        super().__init__(path, **kwargs)

    def _next_row(self) -> dict[str, Any] | None:
        """Read one row, its time as seconds since the run's first row."""
        row = super()._next_row()
        if row is None or self.time_column is None:
            return row
        moment = _moment(row[self.time_column])
        if self._epoch[0] is None:
            self._epoch[0] = moment
        start = self._epoch[0]
        if isinstance(moment, datetime) != isinstance(start, datetime):
            raise ValueError(
                f"{self.path}: {self.time_column!r} mixes stamps and seconds"
            )
        row[self.time_column] = (
            (moment - start).total_seconds() if isinstance(moment, datetime)
            else moment - start
        )
        return row

    def _clock(self, row: Mapping[str, Any]) -> float:
        """The row's own time as POSIX seconds."""
        return as_seconds(self._epoch[0]) + float(row[self.time_column])


class ChainedCsvSource(Source):
    """Several CSV files read as one continuous run, a row at a time.

    For a recording split across files -- one per day, say -- that a twin
    should see as a single stream.  Each row is published as
    :class:`CsvSource` publishes it, with ``dt`` forward-differenced from
    *time_column*, and time does not restart at each file.

    Only one file is open at a time and only one row is held, so the length
    of the run costs nothing in memory.  A subclass that produces its files
    as it goes -- downloading them, for instance -- passes ``files=None``,
    implements :meth:`_next_file`, and may override :meth:`_release` to
    dispose of a file once it has been read.

    Example:
        >>> source = ChainedCsvSource(
        ...     "data/2026_08_*.csv",
        ...     time_column="Timestamp",
        ...     key_map={"Tran": "rod_TR", "LinPower": "power"},
        ... )

    Args:
        files: A path, a glob pattern, or an iterable of paths, read in the
            order given; glob matches are sorted.  None for a subclass that
            supplies them through :meth:`_next_file`.
        time_column: Column holding each row's time: seconds, or an ISO
            8601 stamp, a stamp without a zone read as UTC.  Consumed to
            produce *dt_key*.  None for a run with no time column.
        key_map: Column name to context key.  Columns not named keep their
            own name, unless *only_mapped*.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.
        time_key: Also publish each row's own time, in POSIX seconds, under
            this key -- what lets the run be aligned with another stream;
            see :class:`Joined`.

    Raises:
        FileNotFoundError: If *files* matches nothing.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        files: str | Path | Iterable[str | Path] | None,
        *,
        time_column: str | None = None,
        key_map: Mapping[str, str] | None = None,
        dt_key: str = "dt",
        only_mapped: bool = False,
        time_key: str | None = None,
    ) -> None:
        self._files: tuple[Path, ...] = (
            () if files is None else _resolve_files(files))
        self._remaining: Iterator[Path] = iter(self._files)
        self._time_column = time_column
        self._key_map = dict(key_map or {})
        self._dt_key = str(dt_key)
        self._reader_kwargs: dict[str, Any] = {
            "key_map": self._key_map,
            "time_column": time_column,
            "dt_key": self._dt_key,
            "only_mapped": only_mapped,
            "time_key": time_key,
        }
        self._epoch: list[Any] = [None]
        self._reader: _RunFileReader | None = None
        self._path: Path | None = None
        self._exhausted = False

    @property
    def files(self) -> tuple[Path, ...]:
        """The files given at construction, in reading order; empty for a
        subclass that supplies its own."""
        return self._files

    @property
    def time_column(self) -> str | None:
        """The column each row's time is read from."""
        return self._time_column

    @property
    def key_map(self) -> dict[str, str]:
        """Column name to context key."""
        return dict(self._key_map)

    @property
    def dt_key(self) -> str:
        """Context key the step size is published under."""
        return self._dt_key

    def _next_file(self) -> Path | None:
        """The next file to read, or None once the run is finished."""
        return next(self._remaining, None)

    def _release(self, path: Path) -> None:
        """Called once *path* is exhausted.  Keeps the file by default."""

    def _open_next(self) -> bool:
        """Open the next file, if there is one.

        Returns:
            True if a file is now open, False once the run is finished.
        """
        path = self._next_file()
        if path is None:
            self._exhausted = True
            return False
        self._path = path
        self._reader = _RunFileReader(path, self._epoch, **self._reader_kwargs)
        return True

    def _close_current(self) -> None:
        """Close the open file and hand it to :meth:`_release`."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._path is not None:
            self._release(self._path)
            self._path = None

    def read(self) -> dict[str, Any] | None:
        """Return the next row's inputs, crossing into the next file as needed.

        Returns:
            The inputs, or None once the last file is exhausted.
        """
        while not self._exhausted:
            if self._reader is None and not self._open_next():
                return None
            inputs = self._reader.read() if self._reader else None
            if inputs is not None:
                return inputs
            self._close_current()
        return None

    def close(self) -> None:
        """Close whatever file is open."""
        self._close_current()

    def __repr__(self) -> str:
        """Return a string representation."""
        names = ", ".join(path.name for path in self._files)
        return f"{type(self).__name__}({names})"


def _resolve_files(files: str | Path | Iterable[str | Path]) -> tuple[Path, ...]:
    """A path, glob pattern or iterable of paths, as the paths to read.

    Raises:
        FileNotFoundError: If nothing matches.
    """
    if isinstance(files, (str, Path)):
        pattern = Path(files)
        paths = (
            sorted(pattern.parent.glob(pattern.name))
            if pattern.is_absolute()
            else sorted(Path().glob(str(pattern)))
        )
    else:
        paths = [Path(path) for path in files]
    if not paths:
        raise FileNotFoundError(f"No CSV files found for {files!r}")
    return tuple(paths)
