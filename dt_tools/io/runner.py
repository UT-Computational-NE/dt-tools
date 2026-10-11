"""The loop that joins a source, a twin and its reporters: poll, step, report.

A convenience over :meth:`~dt_tools.core.twin.Twin.step`, not a replacement
-- the twin stays a step function anyone can drive by hand.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Union

from dt_tools.io.reporters import Reporter, Reporters
from dt_tools.io.sources import Source

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dt_tools.core.twin import Twin

__all__ = ["pipe", "run"]

ReporterLike = Union[Reporter, Iterable[Reporter], None]


def _as_group(reporters: ReporterLike) -> Reporters:
    """Coerce one reporter, several, or none into a single group.

    Args:
        reporters: A reporter, an iterable of them, or None.

    Returns:
        A :class:`~dt_tools.io.reporters.Reporters`.

    Raises:
        TypeError: If something that is not a reporter is passed.
    """
    if reporters is None:
        return Reporters()
    if isinstance(reporters, Reporters):
        return reporters
    if isinstance(reporters, Reporter):
        return Reporters([reporters])
    members = list(reporters)
    for member in members:
        if not isinstance(member, Reporter):
            raise TypeError(
                f"reporters must be Reporter instances, got "
                f"{type(member).__name__}"
            )
    return Reporters(members)


def run(
    twin: "Twin",
    source: Source,
    reporters: ReporterLike = None,
    *,
    steps: int | None = None,
    close: bool = True,
) -> int:
    """Drive *twin* from *source*, reporting every step.

    Runs until the source is exhausted or *steps* have been taken, whichever
    comes first.

    Reporters are handed a **read-only view** of the context, the same
    treatment components get at finalize.  One reporter therefore cannot
    corrupt what the next one sees, and none can write into the model.

    Example:
        >>> history = MemoryReporter()
        >>> with CsvSource("plant.csv", time_column="t") as source:
        ...     taken = run(twin, source, [history, Hdf5Reporter("run.h5")])

    Args:
        twin: The twin to step.
        source: Where each step's inputs come from.
        reporters: One reporter, several, or none.
        steps: Stop after this many steps.  None runs to exhaustion, which
            means a source that never ends never returns.
        close: Close the source and the reporters on the way out, including
            when the run raises.  Pass False to keep them for another run.

    Returns:
        The number of steps taken.

    Raises:
        TypeError: If *reporters* holds something that is not a reporter.
        ResolutionError: If the twin's dependency resolution fails.
        ConvergenceError: If a coupled group does not converge.
    """
    group = _as_group(reporters)
    taken = 0
    try:
        while steps is None or taken < steps:
            inputs = source.read()
            if inputs is None:
                break
            ctx = twin.step(inputs)
            group.report(MappingProxyType(ctx.data))
            taken += 1
    finally:
        if close:
            _close_both(source, group)
    return taken


def pipe(
    source: Source,
    reporters: ReporterLike = None,
    *,
    steps: int | None = None,
    close: bool = True,
) -> int:
    """Hand every row of *source* to *reporters*, with no twin in between.

    The same loop as :func:`run` with the step taken out, for the work that
    sits beside a model rather than inside one: averaging a recording down
    to a coarser one, converting a stream to an archive, or checking what a
    source publishes before a twin is built on it.

    Example:
        >>> with CsvReporter("hourly.csv", clock=start) as hourly:
        ...     pipe(Averaged(ChainedCsvSource("2026_08_*.csv",
        ...                                    time_column="Timestamp"),
        ...                   interval=3600.0),
        ...          hourly)

    Args:
        source: Where each row comes from.
        reporters: One reporter, several, or none.
        steps: Stop after this many rows.  None runs to exhaustion.
        close: Close the source and the reporters on the way out, including
            when the loop raises.

    Returns:
        The number of rows handed over.

    Raises:
        TypeError: If *reporters* holds something that is not a reporter.
    """
    group = _as_group(reporters)
    taken = 0
    try:
        while steps is None or taken < steps:
            inputs = source.read()
            if inputs is None:
                break
            group.report(MappingProxyType(dict(inputs)))
            taken += 1
    finally:
        if close:
            _close_both(source, group)
    return taken


def _close_both(source: Source, group: Reporters) -> None:
    """Close the source and the reporters, letting neither skip the other.

    Args:
        source: The source to close.
        group: The reporters to close.

    Raises:
        Exception: Whatever either raised, the source's taking precedence.
    """
    try:
        source.close()
    finally:
        group.close()
