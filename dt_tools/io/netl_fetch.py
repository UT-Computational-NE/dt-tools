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

:class:`NETLSource` reads the same files from disk instead.

Example:
    >>> from dt_tools.io.netl_fetch import NETLStreamSource
    >>> with NETLStreamSource("2024-11-08", "2024-11-22") as source:
    ...     run(twin, source, history)

Standard library only: the transfer is :mod:`urllib.request`, so this module
adds no dependency.
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import urllib.error
import urllib.request
import warnings
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from dt_tools.io.chained_csv import ChainedCsvSource

__all__ = [
    "NETLSource",
    "NETLStreamSource",
    "NETL_KEY_MAP",
    "TIME_COLUMN",
    "available_dates",
]

#: The site's column names, in the notation the twin components use.
NETL_KEY_MAP = {
    "Tran": "TR",
    "Shim1": "S1",
    "Shim2": "S2",
    "Reg": "RR",
}

#: The column holding the wall-clock stamp, which becomes elapsed seconds.
TIME_COLUMN = "Timestamp"


def _site_key_map(key_map: Mapping[str, str] | None) -> dict[str, str]:
    """*key_map* with the site's names under it.

    None takes the site defaults; a non-empty map is merged over them so a
    caller adding one column keeps the rod names.  An explicit empty map is
    the documented way to keep the site's own names -- merging it would
    silently make it a no-op.
    """
    if key_map is None:
        return dict(NETL_KEY_MAP)
    if key_map:
        return {**NETL_KEY_MAP, **key_map}
    return {}


class ChainedNETLSource(ChainedCsvSource):
    """Several NETL files read as one continuous run, a row at a time.

    :class:`~dt_tools.io.sources.ChainedCsvSource` with the site's time column
    and column names.  Subclasses say where the files come from by
    implementing :meth:`_next_file`, and what becomes of one once it is
    exhausted by overriding :meth:`_release`, which keeps it by default.

    Args:
        files: A path, a glob pattern, or an iterable of paths; None for a
            subclass that supplies its own.
        key_map: Column name to context key, merged over :data:`NETL_KEY_MAP`.
            Pass ``{}`` to keep the site's own names.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.
        time_key: Also publish each row's own stamp, in POSIX seconds,
            under this key -- a stamp without a zone read as UTC.  What
            lets the run be aligned with another stream; see
            :class:`~dt_tools.io.sources.Joined`.

    Raises:
        FileNotFoundError: If *files* matches nothing.
    """

    def __init__(
        self,
        files: str | Path | Iterable[str | Path] | None = None,
        *,
        key_map: Mapping[str, str] | None = None,
        dt_key: str = "dt",
        only_mapped: bool = False,
        time_key: str | None = None,
    ) -> None:
        try:
            super().__init__(
                files, time_column=TIME_COLUMN, key_map=_site_key_map(key_map),
                dt_key=dt_key, only_mapped=only_mapped, time_key=time_key,
            )
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"No NETL CSV files found for {files!r}") from error


class NETLSource(ChainedNETLSource):
    """Replays a NETL run held in one or more CSV files on disk.

    ``files`` accepts a path, a glob pattern, or an iterable of paths.  Files
    are read in the order given; glob matches are sorted.

    Rows are published as :class:`~dt_tools.io.sources.CsvSource` publishes
    them -- one dict per row, with ``dt`` forward-differenced from the
    timestamp -- so the source can be iterated or handed to
    :func:`~dt_tools.io.runner.run`.

    Example:
        >>> with NETLSource("data/2024_11_*.csv") as source:
        ...     for inputs in source:
        ...         twin.step(inputs)

    Args:
        files: A path, a glob pattern, or an iterable of paths.
        key_map: Column name to context key, merged over :data:`NETL_KEY_MAP`.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.
        time_key: Also publish each row's own stamp, in POSIX seconds.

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
        time_key: str | None = None,
    ) -> None:
        super().__init__(
            files, key_map=key_map, dt_key=dt_key, only_mapped=only_mapped,
            time_key=time_key,
        )


#: The digital twin site the data is served from.
BASE_URL = "https://nuclear-twins.tacc.utexas.edu"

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


class NETLStreamSource(ChainedNETLSource):
    """Replays a date range of NETL data pulled from the DT website.

    Days are downloaded ahead of the reader and deleted as they are consumed,
    so a range of any length costs ``(depth + 1) * 70 MB`` of disk and one row
    of memory.  Rows are published as
    :class:`NETLSource` publishes them, with the
    site's column names mapped to the twin's and ``dt`` derived from the
    timestamp.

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
            :data:`NETL_KEY_MAP`.  Pass ``{}`` to
            keep the site's own names.
        dt_key: Context key the derived step size is published under.
        only_mapped: Publish only the columns named in *key_map*.
        time_key: Also publish each row's own stamp, in POSIX seconds.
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
        time_key: str | None = None,
        skip_missing: bool = True,
        base_url: str = BASE_URL,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(
            key_map=key_map, dt_key=dt_key, only_mapped=only_mapped,
            time_key=time_key,
        )
        self.days = _requested_days(
            start,
            end,
            base_url=base_url,
            timeout=timeout,
            skip_missing=skip_missing,
        )

        self._owns_directory = directory is None
        self._directory = Path(
            mkdtemp(prefix="netl-") if self._owns_directory else directory
        )
        self._directory.mkdir(parents=True, exist_ok=True)

        self._prefetcher = _DayPrefetcher(
            self.days,
            self._directory,
            depth=depth,
            base_url=base_url,
            timeout=timeout,
        )

    def _next_file(self) -> Path | None:
        """Wait for the next downloaded day."""
        handed = self._prefetcher.next_day()
        return None if handed is None else handed[1]

    def _release(self, path: Path) -> None:
        """Delete the day, freeing its place for the next download."""
        self._prefetcher.release(path)

    def close(self) -> None:
        """Stop downloading and remove every file still on disk."""
        super().close()
        self._prefetcher.close()
        if self._owns_directory:
            shutil.rmtree(self._directory, ignore_errors=True)
