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

A value that is itself a mapping of name to array -- an ``xs_tools`` XSSet is
the case in hand -- is written as a subgroup, one dataset per entry, with the
entry order and the number-of-groups key kept as attributes.  Those are what
``XSSet.from_array`` needs to rebuild the set; the shapes are the datasets
themselves.  Flattening it into one array instead would store the numbers and
lose what they were.

Requires h5py::

    pip install "reactor-dt-tools[hdf5]"
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

from dt_tools.io.reporters import Reporter

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.io.hdf5 requires numpy and h5py. Install them with:  "
        'pip install "reactor-dt-tools[hdf5]"'
    ) from exc

try:
    import h5py
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.io.hdf5 requires h5py. Install it with:  "
        'pip install "reactor-dt-tools[hdf5]"'
    ) from exc

__all__ = ["Hdf5Reporter", "read_series", "step_group_name"]


class _Nested(NamedTuple):
    """A mapping-shaped value, ready to be written as a subgroup."""

    entries: dict[str, Any]
    attrs: dict[str, Any]


def _set_entries(value: Any) -> dict[str, Any] | None:
    """A mapping-shaped value's entries, in its own order, or None.

    An ``xs_tools`` XSSet is not a :class:`~collections.abc.Mapping` and
    defines ``__array__``, so ``np.asarray`` succeeds on it and would store
    a flat array of numbers with no record of what they were.  Checked
    before that, by the same duck typing the cross-section adapter uses.

    Args:
        value: The context value.

    Returns:
        Name to value, or None if this is not a mapping of named values.
    """
    keys = getattr(value, "keys", None)
    if not isinstance(value, Mapping) and not (
        callable(keys) and hasattr(value, "__getitem__")
    ):
        return None
    try:
        names = list(value.keys())
    except TypeError:  # pragma: no cover - something else owns the name
        return None
    # HDF5 names entries with strings, and a mapping keyed by anything else
    # is not a set; it falls through to the numeric path and is rejected
    # there, which is what it did before.
    if not all(isinstance(name, str) for name in names):
        return None
    return {name: value[name] for name in names}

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
            TypeError: If a recorded value is neither numeric nor a mapping
                of names to numeric values.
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
            if isinstance(value, _Nested):
                self._write_nested(group, key, value)
            else:
                group.create_dataset(
                    key, data=value, compression=self.compression
                )
        self._file.attrs["steps"] = self._steps
        if self.flush_every and self._steps % self.flush_every == 0:
            self._file.flush()

    def _write_nested(
        self, group: h5py.Group, key: str, value: "_Nested"
    ) -> None:
        """Write a mapping-shaped value as a subgroup.

        Args:
            group: The step's group.
            key: The context key.
            value: Its entries and the attributes that describe them.
        """
        subgroup = group.create_group(key)
        for name, item in value.entries.items():
            subgroup.create_dataset(
                name, data=item, compression=self.compression
            )
        # Order, because a group lists its members alphabetically and
        # XSSet.from_array rebuilds from a flat array in the set's own order.
        subgroup.attrs["keys"] = list(value.entries)
        for name, item in value.attrs.items():
            subgroup.attrs[name] = item

    def _as_data(self, key: str, value: Any) -> Any:
        """Coerce a context value to something h5py will store.

        No copy: ``create_dataset`` writes through to the file, so a producer
        reusing one buffer cannot affect what was already stored.

        Args:
            key: For the error message.
            value: The context value.

        Returns:
            An array h5py can write, or a :class:`_Nested` of them.

        Raises:
            TypeError: If the value is not numeric.
        """
        entries = _set_entries(value)
        if entries is not None:
            attributes = {}
            groups_key = getattr(value, "num_groups_key", None)
            if isinstance(groups_key, str):
                attributes["num_groups_key"] = groups_key
            return _Nested(
                entries={
                    name: self._as_data(f"{key}/{name}", item)
                    for name, item in entries.items()
                },
                attrs=attributes,
            )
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
        The values, one per step, scalars unwrapped to floats.  A key that
        was written as a subgroup comes back as a dict of its entries, in
        the order it was stored in.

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
            entry = group[key]
            if isinstance(entry, h5py.Group):
                values.append({
                    member: _unwrap(entry[member][()])
                    for member in _stored_order(entry)
                })
            else:
                values.append(_unwrap(entry[()]))
    return values


def _stored_order(group: h5py.Group) -> list[str]:
    """The entry order a subgroup was written in.

    A group lists its members alphabetically, which is not the order an
    XSSet stores them in, and ``XSSet.from_array`` rebuilds from that order.

    Args:
        group: The subgroup.

    Returns:
        Its entry names, as written, falling back to alphabetical.
    """
    stored = group.attrs.get("keys")
    if stored is None:
        return sorted(group)
    names = [
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in stored
    ]
    # Alphabetical for anything the attribute missed, so a hand-edited file
    # still reads completely rather than silently short.
    return names + sorted(set(group) - set(names))


def _unwrap(data: Any) -> Any:
    """A stored value, scalars as floats."""
    return float(data) if np.ndim(data) == 0 else np.asarray(data)


def _version() -> str:
    """The installed dt_tools version, for the file's provenance."""
    # The package's __getattr__ reads it on first use, which pylint can't see
    # through a from-import.
    import dt_tools  # pylint: disable=import-outside-toplevel,cyclic-import

    return dt_tools.__version__
