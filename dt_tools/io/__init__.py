"""Getting measurements in and results out, around the twin rather than inside it.

    source  ->  twin.step(inputs)  ->  reporters

Acquisition and emission are the caller's, not the model's: ``execute`` runs
once per sweep and must be repeatable, so a socket polled there is polled
several times per step.

==========================  ==============================================
:class:`Source`             Produces one step's inputs.
:class:`CsvSource`          Replays a recorded run from a file.
:class:`ChainedCsvSource`   Replays a run split across several files.
:class:`Averaged`           Any source, one window's mean at a time.
:class:`Joined`             A stepped source, with a second stream's events.
:class:`NETLSource`         Replays a NETL run spread over several files.
:class:`NETLStreamSource`   Replays a NETL date range off the DT website.
:class:`Reporter`           Consumes one converged step.
:class:`Reporters`          Several of them, as one.
:class:`MemoryReporter`     Keeps them, for a short run or a test.
:class:`ProgressReporter`   How far the run has got, on one line.
:class:`CallbackReporter`   Hands each step to a function.
:class:`CsvReporter`        Writes them as rows of a CSV file.
:class:`Sampled`            Any reporter, on its own cadence.
:class:`Translated`         Any reporter, handed a reduction of each step.
:class:`AtClose`            Any reporter, handed only the last step, at the end.
:func:`run`                 The loop: poll, step, report.
:func:`pipe`                The same loop with no twin: poll, report.
==========================  ==============================================

Everything here is standard library only; the NETL sources stream with
:mod:`urllib`.
:class:`~dt_tools.io.hdf5.Hdf5Reporter` needs ``h5py`` and is imported from
its own module.

Example:
    >>> from dt_tools.io import CsvSource, MemoryReporter, run
    >>> history = MemoryReporter()
    >>> with CsvSource("plant.csv", time_column="t") as source:
    ...     run(twin, source, history)
"""

from dt_tools.io.reporters import (
    AtClose,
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
    Translated,
)
from dt_tools.io.netl_fetch import (
    NETL_KEY_MAP,
    NETLSource,
    NETLStreamSource,
    available_dates,
)
from dt_tools.io.chained_csv import ChainedCsvSource
from dt_tools.io.progress import ProgressReporter
from dt_tools.io.runner import pipe, run
from dt_tools.io.sources import (
    Averaged,
    CsvSource,
    Joined,
    LateEventError,
    SocketSource,
    Source,
    as_seconds,
)

__all__ = [
    "AtClose",
    "Averaged",
    "CallbackReporter",
    "CsvReporter",
    "ChainedCsvSource",
    "CsvSource",
    "Joined",
    "LateEventError",
    "MemoryReporter",
    "NETLSource",
    "NETLStreamSource",
    "NETL_KEY_MAP",
    "PanelSpec",
    "PlotReporter",
    "ProgressReporter",
    "PlotSpec",
    "Reporter",
    "Reporters",
    "Sampled",
    "SeriesSpec",
    "SocketReporter",
    "SocketSource",
    "Source",
    "Translated",
    "as_seconds",
    "available_dates",
    "pipe",
    "run",
]
