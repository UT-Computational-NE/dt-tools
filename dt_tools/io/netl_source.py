"""A NETL run spread over several CSV files.

The site exports one file per day, so a run of any length arrives as a list of
them.  :class:`NETLSource` reads them as one continuous run, a row at a time,
with the site's column names mapped to the twin's and ``Timestamp`` given as
seconds since the first row of the *first* file rather than restarting at each
file's own start.

All of that is :class:`~dt_tools.io.sources.ChainedCsvSource`; what this module
adds is the site's two conventions, its column names (:data:`NETL_KEY_MAP`)
and its time column (:data:`TIME_COLUMN`).

:mod:`dt_tools.io.netl_fetch` builds on this to pull the files off the website
given a date range, instead of expecting them on disk already.

Example:
    >>> with NETLSource("data/2024_11_*.csv") as source:
    ...     for inputs in source:
    ...         twin.step(inputs)

Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from dt_tools.io.sources import ChainedCsvSource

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
