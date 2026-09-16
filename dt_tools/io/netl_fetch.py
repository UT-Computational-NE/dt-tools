"""Streaming a date range of NETL data straight off the DT website.

A day of reactor data is 10 Hz for the full 24 hours -- roughly 864,000 rows
and 70 MB of CSV.  A month-long range is therefore about 2 GB, which neither
fits comfortably in memory nor wants to sit on disk.

:class:`NETLStreamSource` keeps neither.  A background thread downloads days
ahead of the reader, at most *depth* of them waiting at once; rows are read
straight from the file a row at a time; and each day's file is deleted the
moment it is exhausted.  Peak disk is ``(depth + 1) * 70 MB`` however long the
range, and the download of the next day overlaps the calculation of the
current one.

Example:
    >>> from dt_tools.io.netl_fetch import NETLStreamSource
    >>> with NETLStreamSource("2024-11-08", "2024-11-22") as source:
    ...     run(twin, source, history)

Standard library only: the transfer is :mod:`urllib.request`, so this module
adds no dependency.  :func:`iter_netl_days` is the one exception and imports
pandas lazily, for callers that want a day at a time as a frame.
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import urllib.error
import urllib.request
import warnings
from collections.abc import Iterable, Iterator, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from dt_tools.io.sources import CsvSource, Source

__all__ = [
    "NETLStreamSource",
    "available_dates",
    "iter_netl_days",
]

#: The digital twin site the data is served from.
BASE_URL = "https://nuclear-twins.tacc.utexas.edu"

#: The site's column names, in the notation the twin components use.
NETL_KEY_MAP = {
    "Tran": "TR",
    "Shim1": "S1",
    "Shim2": "S2",
    "Reg": "RR",
}

#: The column holding the wall-clock stamp, which becomes elapsed seconds.
TIME_COLUMN = "Timestamp"

#: Put on the queue by the downloader once the last day has been handed over.
_DONE = object()

#: How long a queue operation waits before rechecking whether to give up.
_POLL = 0.1


def _as_date(moment: str | date | datetime) -> date:
    """Coerce a date written any of the usual ways.

    Args:
        moment: An ISO-8601 string, a date, or a datetime.

    Returns:
        The calendar date.
    """
    if isinstance(moment, datetime):
        return moment.date()
    if isinstance(moment, date):
        return moment
    return date.fromisoformat(str(moment))


def available_dates(
    *, base_url: str = BASE_URL, timeout: float = 30.0
) -> tuple[date, ...]:
    """The days the site holds data for, in order.

    Args:
        base_url: The site to ask.
        timeout: Seconds to wait on the socket.

    Returns:
        Every available date, ascending.

    Raises:
        urllib.error.URLError: If the site cannot be reached.
    """
    url = f"{base_url.rstrip('/')}/data/available_dates"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        calendar = json.loads(response.read().decode("utf-8"))

    days = [
        date(int(year), int(month), int(day))
        for year, months in calendar.items()
        for month, numbers in months.items()
        for day in numbers
    ]
    return tuple(sorted(days))


def _download_day(
    day: date, dest: Path, *, base_url: str = BASE_URL, timeout: float = 120.0
) -> Path:
    """Stream one day's CSV to *dest*.

    The body goes to a ``.part`` file and is renamed only once the transfer
    finishes, so an interrupted download never leaves a short file looking
    like a complete one.

    Args:
        day: The date to fetch.
        dest: Where the finished file lands.
        base_url: The site to ask.
        timeout: Seconds to wait on the socket.

    Returns:
        *dest*.

    Raises:
        urllib.error.HTTPError: 404 if the site holds no data for *day*.
    """
    payload = json.dumps(
        {"year": f"{day:%Y}", "month": f"{day:%m}", "day": f"{day:%d}"}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/data/download",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    partial = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    partial.replace(dest)
    return dest


def _requested_days(
    start: str | date | datetime,
    end: str | date | datetime,
    *,
    base_url: str,
    timeout: float,
    skip_missing: bool,
) -> tuple[date, ...]:
    """The dates in ``[start, end]`` the site actually holds.

    Asking up front costs one small request and turns a mid-range 404 into a
    warning the caller sees before any 70 MB transfer starts.

    Args:
        start: First date, inclusive.
        end: Last date, inclusive.
        base_url: The site to ask.
        timeout: Seconds to wait on the socket.
        skip_missing: Warn about dates the site lacks rather than raising.

    Returns:
        The available dates in the range, ascending.

    Raises:
        ValueError: If *end* precedes *start*, if the range holds no available
            date, or if a date is missing and *skip_missing* is False.
    """
    first, last = _as_date(start), _as_date(end)
    if last < first:
        raise ValueError(f"end {last} precedes start {first}")

    wanted = []
    day = first
    while day <= last:
        wanted.append(day)
        day += timedelta(days=1)

    have = set(available_dates(base_url=base_url, timeout=timeout))
    missing = [day for day in wanted if day not in have]
    if missing and not skip_missing:
        raise ValueError(
            f"the site holds no data for {len(missing)} of the "
            f"{len(wanted)} dates requested, the first being {missing[0]}; "
            f"pass skip_missing=True to step over them"
        )
    if missing:
        warnings.warn(
            f"skipping {len(missing)} date(s) the site does not hold, "
            f"the first being {missing[0]}",
            stacklevel=3,
        )

    days = [day for day in wanted if day in have]
    if not days:
        raise ValueError(f"the site holds no data between {first} and {last}")
    return tuple(days)


class _DayPrefetcher:
    """Downloads days ahead of the reader, bounded by how many it may hold.

    One thread walks the dates in order.  The queue's *maxsize* is the bound:
    the thread blocks on putting a finished file rather than starting the next
    download, so at most *depth* whole days sit on disk unread.

    The consumer calls :meth:`next_day` for each file and :meth:`release` once
    it is done with it, which deletes the file and lets the next download
    proceed.

    Args:
        days: The dates to fetch, in order.
        directory: Where files land.
        depth: How many downloaded days may wait unread.  At least one.
        base_url: The site to ask.
        timeout: Seconds to wait on the socket.
    """

    def __init__(
        self,
        days: Iterable[date],
        directory: Path,
        *,
        depth: int = 2,
        base_url: str = BASE_URL,
        timeout: float = 120.0,
    ) -> None:
        self.directory = Path(directory)
        self._days = tuple(days)
        self._base_url = base_url
        self._timeout = timeout
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="netl-prefetch", daemon=True
        )
        self._thread.start()

    def _put(self, item: Any) -> bool:
        """Hand *item* to the consumer, giving up if the source is closing.

        Returns:
            True if the item was queued, False if the source is shutting down.
        """
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=_POLL)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        """Download each day in turn, blocking while *depth* wait unread."""
        try:
            for day in self._days:
                if self._stop.is_set():
                    return
                path = _download_day(
                    day,
                    self.directory / f"{day:%Y_%m_%d}.csv",
                    base_url=self._base_url,
                    timeout=self._timeout,
                )
                if not self._put((day, path)):
                    path.unlink(missing_ok=True)
                    return
        except BaseException as error:  # pylint: disable=broad-except
            # Carried to the consumer's thread, where it can be raised in the
            # caller's own stack rather than dying silently in this one.
            self._put(error)
        finally:
            self._put(_DONE)

    def next_day(self) -> tuple[date, Path] | None:
        """Wait for the next downloaded day.

        Returns:
            The date and its file, or None once every day has been handed
            over.

        Raises:
            BaseException: Whatever the downloader met, re-raised here.
        """
        item = self._queue.get()
        if item is _DONE:
            return None
        if isinstance(item, BaseException):
            raise item
        return item

    def release(self, path: Path) -> None:
        """Delete a day's file, freeing its place for the next download."""
        Path(path).unlink(missing_ok=True)

    def close(self) -> None:
        """Stop downloading and delete whatever is still on disk."""
        self._stop.set()
        self._thread.join(timeout=self._timeout)
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, tuple):
                self.release(item[1])


class _NETLDayReader(CsvSource):
    """One day's file, with its wall-clock stamp as elapsed seconds.

    ``Timestamp`` arrives as ``2024-11-08 00:00:00.100``, which the base class
    would carry through as a string and could not difference into a step size.
    Converting it in :meth:`_next_row` puts a float in front of the base class
    instead, so its forward-differenced ``dt`` works unchanged.

    *epoch* is shared across the days of one range: elapsed seconds are
    measured from the first row of the first day, so time runs continuously
    through the whole range rather than restarting each midnight.

    Args:
        path: The day's CSV file.
        epoch: A one-element list holding the range's first timestamp, or
            None until the first row is read.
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


class NETLStreamSource(Source):
    """Replays a date range of NETL data pulled from the DT website.

    Days are downloaded ahead of the reader and deleted as they are consumed,
    so a range of any length costs ``(depth + 1) * 70 MB`` of disk and one
    row of memory.  Rows are published exactly as
    :class:`~dt_tools.io.sources.CsvSource` publishes them, with the site's
    column names mapped to the twin's and ``dt`` derived from the timestamp.

    Example:
        >>> with NETLStreamSource("2024-11-08", "2024-11-22", depth=3) as src:
        ...     for inputs in src:
        ...         twin.step(inputs)

    Args:
        start: First date, inclusive.  An ISO-8601 string, date, or datetime.
        end: Last date, inclusive.
        depth: How many downloaded days may wait on disk unread.
        directory: Where files land.  A temporary directory by default, which
            is removed on close.
        key_map: Column name to context key, merged over
            :data:`NETL_KEY_MAP`.  Pass ``{}`` to keep the site's own names.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.
        skip_missing: Warn about dates the site lacks rather than raising.
        base_url: The site to pull from.
        timeout: Seconds to wait on the socket.

    Raises:
        ValueError: If the range is empty, backwards, or holds a date the site
            lacks while *skip_missing* is False.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        start: str | date | datetime,
        end: str | date | datetime,
        *,
        depth: int = 2,
        directory: str | Path | None = None,
        key_map: Mapping[str, str] | None = None,
        dt_key: str = "dt",
        only_mapped: bool = False,
        skip_missing: bool = True,
        base_url: str = BASE_URL,
        timeout: float = 120.0,
    ) -> None:
        self.days = _requested_days(
            start,
            end,
            base_url=base_url,
            timeout=timeout,
            skip_missing=skip_missing,
        )
        self.key_map = {**NETL_KEY_MAP, **(key_map or {})}

        self._owns_directory = directory is None
        self._directory = Path(
            mkdtemp(prefix="netl-") if self._owns_directory else directory
        )
        self._directory.mkdir(parents=True, exist_ok=True)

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

        self._prefetcher = _DayPrefetcher(
            self.days,
            self._directory,
            depth=depth,
            base_url=base_url,
            timeout=timeout,
        )

    def _open_next_day(self) -> bool:
        """Open the next downloaded day, if there is one.

        Returns:
            True if a day is now open, False once the range is finished.
        """
        handed = self._prefetcher.next_day()
        if handed is None:
            self._exhausted = True
            return False

        _, self._path = handed
        self._reader = _NETLDayReader(
            self._path, self._epoch, **self._reader_kwargs
        )
        return True

    def _close_day(self) -> None:
        """Close the open day and delete its file."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._path is not None:
            self._prefetcher.release(self._path)
            self._path = None

    def read(self) -> dict[str, Any] | None:
        """Return the next row's inputs, crossing into the next day as needed.

        Returns:
            The inputs, or None once the last day is exhausted.
        """
        while not self._exhausted:
            if self._reader is None and not self._open_next_day():
                return None

            assert self._reader is not None
            inputs = self._reader.read()
            if inputs is not None:
                return inputs

            # The day ran out: drop it from disk and try the next one.
            self._close_day()
        return None

    def close(self) -> None:
        """Stop downloading and remove every file still on disk."""
        self._close_day()
        self._prefetcher.close()
        if self._owns_directory:
            shutil.rmtree(self._directory, ignore_errors=True)


def iter_netl_days(
    start: str | date | datetime,
    end: str | date | datetime,
    *,
    depth: int = 2,
    directory: str | Path | None = None,
    skip_missing: bool = True,
    base_url: str = BASE_URL,
    timeout: float = 120.0,
    **read_csv_kwargs: Any,
) -> Iterator[tuple[date, "Any"]]:
    """Yield one day at a time as a pandas frame, prefetching the next ones.

    The same prefetch and delete as :class:`NETLStreamSource`, for work that
    wants a whole day in hand rather than a row.  A day's file is deleted as
    soon as it is parsed, so disk stays bounded even though the frame does
    not: one day is roughly 90 MB in memory.

    Example:
        >>> for day, frame in iter_netl_days("2024-11-08", "2024-11-22"):
        ...     print(day, frame["LinPower"].max())

    Args:
        start: First date, inclusive.
        end: Last date, inclusive.
        depth: How many downloaded days may wait on disk unread.
        directory: Where files land.  A temporary directory by default.
        skip_missing: Warn about dates the site lacks rather than raising.
        base_url: The site to pull from.
        timeout: Seconds to wait on the socket.
        **read_csv_kwargs: Passed to :func:`pandas.read_csv`.

    Yields:
        The date and its frame, columns renamed by :data:`NETL_KEY_MAP` and
        ``Timestamp`` given as seconds since the first row of the range.
    """
    import pandas as pd  # Lazy: the rest of this module needs no pandas.

    days = _requested_days(
        start, end, base_url=base_url, timeout=timeout, skip_missing=skip_missing
    )
    owns_directory = directory is None
    root = Path(mkdtemp(prefix="netl-") if owns_directory else directory)
    root.mkdir(parents=True, exist_ok=True)

    prefetcher = _DayPrefetcher(
        days, root, depth=depth, base_url=base_url, timeout=timeout
    )
    epoch: datetime | None = None
    try:
        while True:
            handed = prefetcher.next_day()
            if handed is None:
                return
            day, path = handed
            try:
                frame = pd.read_csv(path, **read_csv_kwargs)
            finally:
                # Parsed or not, the file has served its purpose.
                prefetcher.release(path)

            if TIME_COLUMN in frame.columns and not frame.empty:
                stamps = pd.to_datetime(frame[TIME_COLUMN])
                if epoch is None:
                    epoch = stamps.iloc[0]
                frame[TIME_COLUMN] = (stamps - epoch).dt.total_seconds()

            yield day, frame.rename(columns=NETL_KEY_MAP)
    finally:
        prefetcher.close()
        if owns_directory:
            shutil.rmtree(root, ignore_errors=True)
