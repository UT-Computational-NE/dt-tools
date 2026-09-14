"""Getting measurements in and results out, around the twin rather than inside it.

    source  ->  twin.step(inputs)  ->  reporters

Acquisition and emission are the caller's, not the model's: ``execute`` runs
once per sweep and must be repeatable, so a socket polled there is polled
several times per step.

==========================  ==============================================
:class:`Source`             Produces one step's inputs.
:class:`CsvSource`          Replays a recorded run from a file.
:class:`Reporter`           Consumes one converged step.
:class:`Reporters`          Several of them, as one.
:class:`MemoryReporter`     Keeps them, for a short run or a test.
:class:`CallbackReporter`   Hands each step to a function.
:func:`run`                 The loop: poll, step, report.
==========================  ==============================================

Everything here is standard library only.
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
from dt_tools.io.runner import run
from dt_tools.io.sources import CsvSource, SocketSource, Source

__all__ = [
    "CallbackReporter",
    "CsvSource",
    "MemoryReporter",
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
    "run",
]
