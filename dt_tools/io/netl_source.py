"""A NETL run spread over several CSV files.

The site exports one file per day, so a run of any length arrives as a list of
them.  :class:`NETLSource` reads them as one continuous run, a row at a time,
with the site's column names mapped to the twin's and ``Timestamp`` given as
seconds since the first row of the *first* file rather than restarting at each
file's own start.

:mod:`dt_tools.io.netl_fetch` builds on this to pull the files off the website
given a date range, instead of expecting them on disk already.

Example:
    >>> with NETLSource("data/2024_11_*.csv") as source:
    ...     for inputs in source:
    ...         twin.step(inputs)

Standard library only at import time; :meth:`NETLSource.frame` imports pandas
lazily, so pandas is needed only by callers that ask for a frame.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from dt_tools.io.sources import CsvSource, Source

__all__ = ["NETLSource", "NETL_KEY_MAP", "TIME_COLUMN"]

#: The site's column names, in the notation the twin components use.
NETL_KEY_MAP = {
    "Tran": "TR",
    "Shim1": "S1",
    "Shim2": "S2",
    "Reg": "RR",
}

#: The column holding the wall-clock stamp, which becomes elapsed seconds.
TIME_COLUMN = "Timestamp"


class _NETLDayReader(CsvSource):
    """One file, with its wall-clock stamp as elapsed seconds.

    ``Timestamp`` arrives as ``2024-11-08 00:00:00.100``, which the base class
    would carry through as a string and could not difference into a step size.
    Converting it in :meth:`_next_row` puts a float in front of the base class
    instead, so its forward-differenced ``dt`` works unchanged.

    *epoch* is shared across the files of one run, so elapsed seconds are
    measured from the first row of the first file and time runs continuously
    rather than restarting at each midnight.

    Args:
        path: The file.
        epoch: A one-element list holding the run's first timestamp, or None
            until the first row is read.
        **kwargs: Passed to :class:`~dt_tools.io.sources.CsvSource`.
    """

    def __init__(
        self, path: str | Path, epoch: list[datetime | None], **kwargs: Any
    ) -> None:
        # Before super().__init__, which reads the first row through the
        # override below.
        self._epoch = epoch
        super().__init__(path, **kwargs)

    def _next_row(self) -> dict[str, Any] | None:
        """Read one row, with its timestamp as seconds since the epoch."""
        row = super()._next_row()
        if row is None:
            return None

        stamp = row.get(TIME_COLUMN)
        if isinstance(stamp, str):
            moment = datetime.fromisoformat(stamp)
            if self._epoch[0] is None:
                self._epoch[0] = moment
            row[TIME_COLUMN] = (moment - self._epoch[0]).total_seconds()
        return row


class ChainedNETLSource(Source):
    """Several NETL files read as one continuous run, a row at a time.

    Subclasses say where the files come from by implementing
    :meth:`_next_file`, and what becomes of one once it is exhausted by
    overriding :meth:`_release`, which keeps it by default.

    Only one file is open at a time and only one row is held, so the run's
    length costs nothing in memory.

    Args:
        key_map: Column name to context key, merged over :data:`NETL_KEY_MAP`.
            Pass ``{}`` to keep the site's own names.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.
    """

    def __init__(
        self,
        *,
        key_map: Mapping[str, str] | None = None,
        dt_key: str = "dt",
        only_mapped: bool = False,
    ) -> None:
        # None takes the site defaults; a non-empty map is merged over them
        # so a caller adding one column keeps the rod names. An explicit
        # empty map is the documented way to keep the site's own names --
        # merging it would silently make it a no-op.
        if key_map is None:
            self.key_map = dict(NETL_KEY_MAP)
        elif key_map:
            self.key_map = {**NETL_KEY_MAP, **key_map}
        else:
            self.key_map = {}
        self._reader_kwargs: dict[str, Any] = {
            "key_map": self.key_map,
            "time_column": TIME_COLUMN,
            "dt_key": dt_key,
            "only_mapped": only_mapped,
        }
        self._epoch: list[datetime | None] = [None]
        self._reader: _NETLDayReader | None = None
        self._path: Path | None = None
        self._exhausted = False

    def _next_file(self) -> Path | None:
        """The next file to read, or None once the run is finished."""
        raise NotImplementedError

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
        self._reader = _NETLDayReader(path, self._epoch, **self._reader_kwargs)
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


class NETLSource(ChainedNETLSource):
    """Replays a NETL run held in one or more CSV files on disk.

    ``files`` accepts a path, a glob pattern, or an iterable of paths.  Files
    are read in the order given; glob matches are sorted.

    Rows are published as :class:`~dt_tools.io.sources.CsvSource` publishes
    them -- one dict per row, with ``dt`` forward-differenced from the
    timestamp -- so the source can be iterated or handed to
    :func:`~dt_tools.io.runner.run`.  Use :meth:`frame` for the whole run as a
    pandas frame instead.

    Example:
        >>> with NETLSource("data/2024_11_*.csv") as source:
        ...     for inputs in source:
        ...         twin.step(inputs)

    Args:
        files: A path, a glob pattern, or an iterable of paths.
        key_map: Column name to context key, merged over :data:`NETL_KEY_MAP`.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.

    Raises:
        FileNotFoundError: If *files* matches nothing.
    """

    def __init__(
        self,
        files: str | Path | Iterable[str | Path],
        *,
        key_map: Mapping[str, str] | None = None,
        dt_key: str = "dt",
        only_mapped: bool = False,
    ) -> None:
        super().__init__(
            key_map=key_map, dt_key=dt_key, only_mapped=only_mapped
        )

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
            raise FileNotFoundError(f"No NETL CSV files found for {files!r}")

        self.files: tuple[Path, ...] = tuple(paths)
        self._remaining: Iterator[Path] = iter(self.files)

    def _next_file(self) -> Path | None:
        """The next configured file, or None once they are all read."""
        return next(self._remaining, None)

    def frame(self, **read_csv_kwargs: Any) -> "Any":
        """The whole run as a single pandas frame.

        Every file is read and concatenated, so the run has to fit in memory:
        a day of NETL data is roughly 864,000 rows.  For a long run, iterate
        the source instead, or use
        :func:`~dt_tools.io.netl_fetch.iter_netl_days`.

        Args:
            **read_csv_kwargs: Passed to :func:`pandas.read_csv`.

        Returns:
            The concatenated run, columns renamed by *key_map* and
            ``Timestamp`` given as seconds since its first row.
        """
        import pandas as pd  # Lazy: iterating this source needs no pandas.

        data = pd.concat(
            (pd.read_csv(path, **read_csv_kwargs) for path in self.files),
            ignore_index=True,
        )

        if TIME_COLUMN in data.columns and not data.empty:
            stamps = pd.to_datetime(data[TIME_COLUMN])
            data[TIME_COLUMN] = (stamps - stamps.iloc[0]).dt.total_seconds()

        return data.rename(columns=self.key_map)
