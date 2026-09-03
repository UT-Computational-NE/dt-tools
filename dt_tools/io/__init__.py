"""Getting measurements in and results out, around the twin rather than inside it.

A twin is a step function of ``(component state, inputs)``.  Acquisition and
emission are not: a socket read blocks, times out and reconnects, and a file
write is a side effect.  Neither belongs in ``execute``, which is called once
per Gauss-Seidel sweep and must be repeatable -- a socket polled there is
polled two or twenty times per step, and the model's answer depends on how
many.

So the streams sit **outside**::

    source  ->  twin.step(inputs)  ->  reporters

That boundary is not new.  ``examples/03_triga_rom/run.py`` already says
"driver owns acquisition and emission"; this module supplies the pieces
rather than changing the position.

Layout
------

==========================  ==============================================
:class:`Source`             Produces one step's inputs.
:class:`CsvSource`          Replays a recorded run from a file.
:class:`Reporter`           Consumes one converged step.
:class:`Reporters`          Several of them, as one.
:class:`MemoryReporter`     Keeps them, for a short run or a test.
:class:`CallbackReporter`   Hands each step to a function.
:func:`run`                 The loop: poll, step, report.
==========================  ==============================================

Reached by its own import path, as :mod:`dt_tools.components.ml` is, so that
``import dt_tools`` stays free of third-party dependencies.  The CSV source
and the plain reporters need nothing but the standard library;
:class:`~dt_tools.io.hdf5.Hdf5Reporter` needs ``h5py`` and is imported
separately.

Example:
    >>> from dt_tools.io import CsvSource, MemoryReporter, run
    >>> history = MemoryReporter()
    >>> with CsvSource("plant.csv", time_column="t") as source:
    ...     run(twin, source, history)
"""

from dt_tools.io.reporters import (
    CallbackReporter,
    MemoryReporter,
    Reporter,
    Reporters,
    SocketReporter,
)
from dt_tools.io.runner import run
from dt_tools.io.sources import CsvSource, SocketSource, Source

__all__ = [
    "CallbackReporter",
    "CsvSource",
    "MemoryReporter",
    "Reporter",
    "Reporters",
    "SocketReporter",
    "SocketSource",
    "Source",
    "run",
]
