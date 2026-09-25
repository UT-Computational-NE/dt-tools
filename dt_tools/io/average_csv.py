"""Average a NETL recording down to a coarser one, as a NETL CSV.

    python -m dt_tools.io.average_csv --start 01/01/2026 --end 09/19/2026 --interval 30m

A day of the console's export is 864,000 rows at 10 Hz.  A model that steps
by the half hour reads those rows once and keeps 48 of them, and the next
model to want the same range reads them all again.  This does the reading
once: a date range is pulled off the DT website, or read from local files,
folded into windows by :class:`~dt_tools.io.Averaged`, and written back out
with the site's own column names and a ``Timestamp`` column, so any reader
that opens the site's files opens this one.

    python -m dt_tools.io.average_csv --start 2026-08-01 --end 2026-08-31 \\
        --interval 1h --out august_1h.csv
    python -m dt_tools.io.average_csv --files "tmp/netl_2026_08/*.csv" \\
        --start 2026-08-01 --interval 30m --spread

``--spread`` adds each averaged column's standard deviation over the window
beside it, under the column name with ``_spread`` appended, which is how a
steady-state model tells an hour that held from one that ramped.

Standard library only, like the rest of :mod:`dt_tools.io`.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, datetime
from pathlib import Path

from dt_tools.io.netl_fetch import NETLStreamSource
from dt_tools.io.netl_source import NETL_KEY_MAP, NETLSource
from dt_tools.io.reporters import CsvReporter
from dt_tools.io.runner import pipe
from dt_tools.io.sources import Averaged, Source

__all__ = ["SITE_NAMES", "main", "parse_date", "parse_interval"]

_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}

#: The readers rename the site's rod columns for a twin; mapping each to
#: itself keeps them, so the file written is in the site's own format.
SITE_NAMES = {column: column for column in NETL_KEY_MAP}


def parse_interval(text: str) -> float:
    """Seconds from ``30m``, ``1h``, ``90s``, ``2d`` or a bare number.

    Args:
        text: The interval, with an optional unit suffix.

    Returns:
        The interval in seconds.

    Raises:
        ValueError: If *text* is not a positive number with a known unit.
    """
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([smhd]?)\s*", str(text))
    if match is None:
        raise ValueError(
            f"interval {text!r} is not a number with an optional s, m, h or "
            "d suffix, such as 30m or 1h"
        )
    seconds = float(match.group(1)) * _UNITS[match.group(2) or "s"]
    if seconds <= 0.0:
        raise ValueError(f"interval must be > 0, got {text!r}")
    return seconds


def parse_date(text: str) -> date:
    """A calendar date from ``2026-01-01`` or ``01/01/2026``.

    Args:
        text: ISO 8601, or month/day/year.

    Returns:
        The date.

    Raises:
        ValueError: If *text* is neither.
    """
    text = str(text).strip()
    for pattern in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise ValueError(f"date {text!r} is not YYYY-MM-DD or MM/DD/YYYY")


def _default_out(start: date, end: date, interval: float) -> Path:
    """A file name saying what the file holds."""
    label = f"{interval:g}s"
    for unit, seconds in (("d", 86400.0), ("h", 3600.0), ("m", 60.0)):
        if interval >= seconds and (interval / seconds).is_integer():
            label = f"{int(interval / seconds)}{unit}"
            break
    return Path(f"netl_{start:%Y_%m_%d}_{end:%Y_%m_%d}_{label}.csv")


def _source(args: argparse.Namespace) -> Source:
    """The raw stream: local files if named, the website otherwise."""
    if args.files:
        return NETLSource(args.files, key_map=SITE_NAMES)
    return NETLStreamSource(
        args.start, args.end, key_map=SITE_NAMES, depth=args.depth
    )


def main(argv: list[str] | None = None) -> int:
    """Average a range and write it; the number of rows written.

    Args:
        argv: Command-line arguments, or None for ``sys.argv``.

    Returns:
        Rows written.
    """
    parser = argparse.ArgumentParser(
        prog="python -m dt_tools.io.average_csv",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("--start", type=parse_date, required=True,
                        help="first day, YYYY-MM-DD or MM/DD/YYYY; with "
                             "--files, the day the first file begins")
    parser.add_argument("--end", type=parse_date, default=None,
                        help="last day, inclusive (default: --start)")
    parser.add_argument("--interval", type=parse_interval, default="1h",
                        help="window, such as 30m, 1h, 90s (default 1h)")
    parser.add_argument("--out", type=Path, default=None,
                        help="file to write (default: named after the range)")
    parser.add_argument("--files", default=None,
                        help="glob of local NETL CSV files instead of the website")
    parser.add_argument("--spread", action="store_true",
                        help="also write each column's spread over the window")
    parser.add_argument("--depth", type=int, default=3,
                        help="days downloaded ahead of the reader (default 3)")
    args = parser.parse_args(argv)
    if args.end is None:
        args.end = args.start
    if args.end < args.start:
        parser.error(f"--end {args.end} precedes --start {args.start}")
    out = args.out or _default_out(args.start, args.end, args.interval)

    averaged = Averaged(
        _source(args),
        interval=args.interval,
        spread_suffix="_spread" if args.spread else None,
    )
    with CsvReporter(out, clock=datetime.combine(args.start, datetime.min.time())) as csv_out:
        rows = pipe(averaged, csv_out)
    print(f"{rows} rows of {args.interval:g} s -> {out}", file=sys.stderr)
    return rows


if __name__ == "__main__":
    main()
