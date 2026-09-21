"""Getting measurements in and results out, around the twin rather than inside it.

    source  ->  twin.step(inputs)  ->  reporters

Acquisition and emission are the caller's, not the model's: ``execute`` runs
once per sweep and must be repeatable, so a socket polled there is polled
several times per step.

==========================  ==============================================
:class:`Source`             Produces one step's inputs.
:class:`CsvSource`          Replays a recorded run from a file.
:class:`NETLSource`         Replays a NETL run spread over several files.
:class:`NETLStreamSource`   Replays a NETL date range off the DT website.
:class:`Averaged`           Any source, one window's mean at a time.
:class:`Reporter`           Consumes one converged step.
:class:`Reporters`          Several of them, as one.
:class:`MemoryReporter`     Keeps them, for a short run or a test.
:class:`CallbackReporter`   Hands each step to a function.
:class:`CsvReporter`        Writes them as rows of a CSV file.
:func:`run`                 The loop: poll, step, report.
:func:`pipe`                The same loop with no twin: poll, report.
==========================  ==============================================

Everything here is standard library only at import time.  The NETL sources
stream with :mod:`urllib`; pandas is imported lazily, and only by
:meth:`NETLSource.frame` and :func:`~dt_tools.io.netl_fetch.iter_netl_days`.
:class:`~dt_tools.io.hdf5.Hdf5Reporter` needs ``h5py`` and is imported from
its own module.

Example:
    >>> from dt_tools.io import CsvSource, MemoryReporter, run
    >>> history = MemoryReporter()
    >>> with CsvSource("plant.csv", time_column="t") as source:
    ...     run(twin, source, history)
"""

from dt_tools.io.reporters import (
    CallbackReporter,
    CsvReporter,
    MemoryReporter,
    PanelSpec,
    PlotReporter,
    PlotSpec,
    Reporter,
    Reporters,
    Sampled,
    SeriesSpec,
    SocketReporter,
)
from dt_tools.io.netl_fetch import (
    NETLStreamSource,
    available_dates,
    iter_netl_days,
)
from dt_tools.io.netl_source import NETL_KEY_MAP, NETLSource
from dt_tools.io.runner import pipe, run
from dt_tools.io.sources import Averaged, CsvSource, SocketSource, Source

__all__ = [
    "Averaged",
    "CallbackReporter",
    "CsvReporter",
    "CsvSource",
    "MemoryReporter",
    "NETLSource",
    "NETLStreamSource",
    "NETL_KEY_MAP",
    "PanelSpec",
    "PlotReporter",
    "PlotSpec",
    "Reporter",
    "Reporters",
    "Sampled",
    "SeriesSpec",
    "SocketReporter",
    "SocketSource",
    "Source",
    "available_dates",
    "iter_netl_days",
    "pipe",
    "run",
]
