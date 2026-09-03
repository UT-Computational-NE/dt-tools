"""Archiving a run to HDF5, one group per step.

    /STATE_0001/power         scalar
    /STATE_0001/flux          (2,)
    /STATE_0002/...

Written incrementally, so an interrupted run leaves every completed step
readable, and a key may change shape between steps.  The trade is on reading:
one key's time series means walking every group, which :func:`read_series`
does, sorting by step number rather than by name.

A key containing ``/`` becomes a subgroup rather than a dataset.  It still
round-trips.

Requires h5py::

    pip install dt_tools[hdf5]
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dt_tools.io.reporters import Reporter

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.io.hdf5 requires numpy and h5py. Install them with:  "
        "pip install dt_tools[hdf5]"
    ) from exc

try:
    import h5py
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.io.hdf5 requires h5py. Install it with:  "
        "pip install dt_tools[hdf5]"
    ) from exc

__all__ = ["Hdf5Reporter", "read_series", "step_group_name"]

#: Zero-padded to four digits for readability only.  Ordering never depends
#: on it: past 9999 the name widens and lexical order diverges from step
#: order, so groups are sorted by their parsed number instead.
GROUP_TEMPLATE = "STATE_{:04d}"

_GROUP_PATTERN = re.compile(r"^STATE_(\d+)$")


def _step_number(name: str) -> int:
    """The step a group name refers to.

    Args:
        name: A group name.

    Returns:
        The step number.

    Raises:
        ValueError: If the name is not a step group.
    """
    match = _GROUP_PATTERN.match(name)
    if match is None:
        raise ValueError(
            f"{name!r} is not a step group; expected STATE_<n>. Was this "
            "file written by Hdf5Reporter?"
        )
    return int(match.group(1))


def step_group_name(step: int) -> str:
    """The group name for a step, counting from one.

    Args:
        step: One-based step number.

    Returns:
        The group name, e.g. ``"STATE_0001"``.

    Raises:
        ValueError: If *step* is less than one.
    """
    if step < 1:
        raise ValueError(f"steps are numbered from 1, got {step}")
    return GROUP_TEMPLATE.format(step)


class Hdf5Reporter(Reporter):
    """Archives every step to an HDF5 file.

    Example:
        >>> with Hdf5Reporter("run.h5", keys={"power", "fuel_temp"}) as archive:
        ...     run(twin, source, archive)

    Args:
        path: File to write.  Created, or truncated if it exists.
        keys: Record only these keys.  None records everything, so a
            component adding an output changes the archive.
        compression: An h5py compression filter, e.g. ``"gzip"``.
        flush_every: Flush every this many steps; zero flushes only on close.

    Raises:
        ValueError: If *flush_every* is negative.
        OSError: If the file cannot be created.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        keys: Iterable[str] | None = None,
        compression: str | None = None,
        flush_every: int = 50,
    ) -> None:
        if flush_every < 0:
            raise ValueError(f"flush_every must be >= 0, got {flush_every}")
        self.path = Path(path)
        self.keys = None if keys is None else set(keys)
        self.compression = compression
        self.flush_every = int(flush_every)
        self._steps = 0
        self._file: h5py.File | None = h5py.File(self.path, "w")
        self._file.attrs["format"] = "dt_tools/hdf5-state-groups"
        self._file.attrs["created"] = datetime.now(timezone.utc).isoformat()
        self._file.attrs["dt_tools_version"] = _version()
        self._file.attrs["steps"] = 0

    @property
    def steps(self) -> int:
        """Number of steps written so far."""
        return self._steps

    def report(self, state: Mapping[str, Any]) -> None:
        """Write one step as a new group.

        Args:
            state: The converged context.

        Raises:
            RuntimeError: If the reporter has been closed.
            TypeError: If a recorded value is not numeric.
        """
        if self._file is None:
            raise RuntimeError(
                f"{self.path} is closed; an Hdf5Reporter cannot be reused "
                "after close()"
            )
        # Converted before the group is created, so a value this cannot store
        # leaves the archive untouched rather than a half-written step in it.
        data = {
            key: self._as_data(key, state[key])
            for key in sorted(state)
            if self.keys is None or key in self.keys
        }
        self._steps += 1
        group = self._file.create_group(step_group_name(self._steps))
        for key, value in data.items():
            group.create_dataset(
                key, data=value, compression=self.compression
            )
        self._file.attrs["steps"] = self._steps
        if self.flush_every and self._steps % self.flush_every == 0:
            self._file.flush()

    def _as_data(self, key: str, value: Any) -> np.ndarray:
        """Coerce a context value to something h5py will store.

        No copy: ``create_dataset`` writes through to the file, so a producer
        reusing one buffer cannot affect what was already stored.

        Args:
            key: For the error message.
            value: The context value.

        Returns:
            An array h5py can write.

        Raises:
            TypeError: If the value is not numeric.
        """
        try:
            array = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"cannot archive {key!r}: {type(value).__name__} is not "
                f"something HDF5 can store. Pass keys= to record only the "
                f"numeric part of the context."
            ) from exc
        if array.dtype.kind not in "fiub":
            raise TypeError(
                f"cannot archive {key!r}: it holds "
                f"{type(value).__name__}, and only numeric values are "
                f"stored. Pass keys= to select what to record."
            )
        return array

    def close(self) -> None:
        """Flush and close the file.  Safe to call twice."""
        if self._file is not None:
            self._file.attrs["steps"] = self._steps
            self._file.close()
            self._file = None

    def __repr__(self) -> str:
        """Return a string representation."""
        state = "closed" if self._file is None else "open"
        return f"Hdf5Reporter({str(self.path)!r}, {self._steps} steps, {state})"


def read_series(path: str | Path, key: str) -> list[Any]:
    """Read one key's value from every step, in order.

    Walks the file, which is the cost of a group-per-step layout.

    Args:
        path: The archive.
        key: The context key.

    Returns:
        The values, one per step, scalars unwrapped to floats.

    Raises:
        KeyError: If a step does not hold the key, naming the step.
        OSError: If the file cannot be read.
    """
    values: list[Any] = []
    with h5py.File(Path(path), "r") as handle:
        for name in sorted(handle, key=_step_number):
            group = handle[name]
            if key not in group:
                raise KeyError(
                    f"{name} has no {key!r}; it holds {sorted(group)}"
                )
            data = group[key][()]
            values.append(
                float(data) if np.ndim(data) == 0 else np.asarray(data)
            )
    return values


def _version() -> str:
    """The installed dt_tools version, for the file's provenance."""
    from dt_tools import (  # pylint: disable=import-outside-toplevel,cyclic-import
        __version__,
    )

    return __version__
