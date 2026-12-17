"""Saving a twin to HDF5, and restarting one from the file.

    save_checkpoint(twin, "restart.h5")
    twin = load_checkpoint("restart.h5")       # rebuilt, components and all
    restore_checkpoint(twin, "restart.h5")     # state only, into a twin you built

Layout::

    /         attrs: format, version, created, dt_tools_version, metadata
    /twin     the constructor calls that rebuild the twin
    /state    Twin.state_dict(): each component's state under its name

Both are trees in one encoding: a dataset per number, string or array, and
a group per list, dict or object, each tagged with a ``kind`` attribute.  An
object node names its ``class`` and holds its ``args`` and ``kwargs``.  A
second reference to an object already written is an ``alias`` to its path,
so a component shared between the twin and a ControlSearch's model comes
back shared.

What can be rebuilt: a :class:`~dt_tools.core.checkpoint.Checkpointable`
(every component, parameter, filter and property), a dataclass, a
module-level function or class, a bound method or ``functools.partial`` of
those, an enum member, an ml_tools prediction strategy (written by its own
HDF5 writer), and an xs_tools XSSet.  A lambda or a nested function cannot
be stored; save with ``rebuild=False`` and restore into a twin you build.

Loading imports and constructs the classes the file names.  Only load
checkpoints you trust.

The file is written beside its destination and moved into place, so an
interrupted write leaves the previous checkpoint intact.

Requires h5py::

    pip install "reactor-dt-tools[hdf5]"
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import importlib
import inspect
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dt_tools.core.checkpoint import Checkpointable
from dt_tools.io.reporters import Reporter

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.io.checkpoint requires numpy and h5py. Install them with:  "
        'pip install "reactor-dt-tools[hdf5]"'
    ) from exc

try:
    import h5py
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.io.checkpoint requires h5py. Install it with:  "
        'pip install "reactor-dt-tools[hdf5]"'
    ) from exc

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dt_tools.core.twin import Twin

__all__ = [
    "CheckpointError",
    "CheckpointReporter",
    "checkpoint_metadata",
    "load_checkpoint",
    "restore_checkpoint",
    "save_checkpoint",
]

FORMAT = "dt_tools.checkpoint"
VERSION = 1

_KIND = "kind"
_RESERVED = frozenset({"format", "version", "created", "dt_tools_version"})
_STRING = h5py.string_dtype()


class CheckpointError(RuntimeError):
    """A twin that cannot be written, or a file that cannot be read back."""


# -- Writing ----------------------------------------------------------------


def save_checkpoint(
    twin: "Twin",
    path: str | Path,
    *,
    rebuild: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write *twin*'s state, and what rebuilds it, to an HDF5 file.

    Args:
        twin: The twin to save.
        path: The file.  Replaced if it exists.
        rebuild: Also write the constructor calls, so :func:`load_checkpoint`
            can rebuild the twin.  False writes the state alone, for a twin
            holding something that cannot be stored, such as a lambda.
        metadata: Numbers and strings kept as attributes of the file, read
            back by :func:`checkpoint_metadata` -- a step count, a source
            position.

    Returns:
        The path written.

    Raises:
        CheckpointError: If something in the twin cannot be stored, naming
            where it is, or a metadata key is one the format reserves.
    """
    path = Path(path)
    metadata = dict(metadata or {})
    clash = _RESERVED & set(metadata)
    if clash:
        raise CheckpointError(
            f"metadata keys {sorted(clash)} are reserved by the file format"
        )
    state = twin.state_dict()
    partial = path.with_name(path.name + ".partial")
    try:
        with h5py.File(partial, "w", track_order=True) as handle:
            handle.attrs["format"] = FORMAT
            handle.attrs["version"] = VERSION
            handle.attrs["created"] = datetime.now(timezone.utc).isoformat()
            handle.attrs["dt_tools_version"] = _version()
            for key, value in metadata.items():
                handle.attrs[key] = value
            if rebuild:
                _Writer().write(handle, "twin", twin)
            _Writer().write(handle, "state", state)
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return path


class _Writer:  # pylint: disable=too-few-public-methods
    """Encodes one tree, remembering the objects it has written."""

    def __init__(self) -> None:
        # Holds the object as well as its path: the id of a temporary built
        # during encoding could otherwise be reused by a later one.
        self._written: dict[int, tuple[Any, str]] = {}
        self._open: set[int] = set()

    def write(self, group: h5py.Group, name: str, value: Any) -> None:
        """Write *value* as *group*/*name*."""
        where = f"{group.name.rstrip('/')}/{name}"
        scalar = _scalar(value, where)
        if scalar is not None:
            kind, data = scalar
            dataset = group.create_dataset(
                name, data=data, dtype=_STRING if kind == "str" else None
            )
            dataset.attrs[_KIND] = kind
        elif isinstance(value, np.ndarray):
            self._write_array(group, name, value, where)
        elif isinstance(value, (list, tuple, set, frozenset)) and (
            type(value) in (list, tuple, set, frozenset)
        ):
            self._write_sequence(group, name, value)
        elif isinstance(value, Mapping):
            self._write_mapping(group, name, value)
        elif isinstance(value, enum.Enum):
            _tag(group.create_dataset(name, data=value.name, dtype=_STRING),
                 "enum", type(value), where)
        elif _is_reference(value):
            _tag(group.create_dataset(
                name, data=_qualified(value, where), dtype=_STRING), "ref")
        else:
            self._write_object(group, name, value, where)

    def _write_array(
        self, group: h5py.Group, name: str, value: np.ndarray, where: str
    ) -> None:
        """A numeric array as a dataset, a string array as strings."""
        if value.dtype.kind in "biufc":
            group.create_dataset(name, data=value).attrs[_KIND] = "array"
        elif value.dtype.kind == "U":
            dataset = group.create_dataset(
                name, data=value.astype(object), dtype=_STRING
            )
            dataset.attrs[_KIND] = "str_array"
        else:
            raise CheckpointError(
                f"{where}: cannot store an array of dtype {value.dtype}; only "
                "numbers, booleans and strings"
            )

    def _write_sequence(self, group: h5py.Group, name: str, value: Any) -> None:
        """A list, tuple or set, its members named by position."""
        node = group.create_group(name, track_order=True)
        node.attrs[_KIND] = type(value).__name__
        members = value
        if isinstance(value, (set, frozenset)):
            try:
                members = sorted(value)
            except TypeError:
                members = list(value)
        for index, member in enumerate(members):
            self.write(node, str(index), member)

    def _write_mapping(self, group: h5py.Group, name: str, value: Mapping) -> None:
        """A mapping, named by key where HDF5 allows it, else as pairs."""
        node = group.create_group(name, track_order=True)
        if all(_nameable(key) for key in value):
            node.attrs[_KIND] = "dict"
            for key, member in value.items():
                self.write(node, key, member)
            return
        node.attrs[_KIND] = "items"
        for index, (key, member) in enumerate(value.items()):
            pair = node.create_group(str(index), track_order=True)
            self.write(pair, "key", key)
            self.write(pair, "value", member)

    def _write_object(
        self, group: h5py.Group, name: str, value: Any, where: str
    ) -> None:
        """Anything with an identity: written once, aliased after that."""
        key = id(value)
        if key in self._open:
            raise CheckpointError(
                f"{where}: {type(value).__name__} is reached again from "
                "inside its own constructor arguments, which cannot be "
                "rebuilt"
            )
        if key in self._written:
            dataset = group.create_dataset(
                name, data=self._written[key][1], dtype=_STRING
            )
            dataset.attrs[_KIND] = "alias"
            return
        self._open.add(key)
        node = group.create_group(name, track_order=True)
        try:
            self._fill_object(node, value, where)
        finally:
            self._open.discard(key)
        self._written[key] = (value, node.name)

    def _fill_object(self, node: h5py.Group, value: Any, where: str) -> None:
        """Write an object's own kind of record into *node*."""
        if isinstance(value, Checkpointable):
            args, kwargs = value.checkpoint_args()
            self._write_call(node, "object", type(value), args, kwargs, where)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            kwargs = {
                field.name: getattr(value, field.name)
                for field in dataclasses.fields(value)
                if field.init
            }
            self._write_call(node, "object", type(value), (), kwargs, where)
        elif isinstance(value, tuple) and hasattr(value, "_fields"):
            self._write_call(
                node, "namedtuple", type(value), (), value._asdict(), where
            )
        elif inspect.ismethod(value):
            _tag(node, "method")
            node.attrs["name"] = value.__func__.__name__
            self.write(node, "self", value.__self__)
        elif isinstance(value, functools.partial):
            self._write_call(
                node, "partial", None, value.args, value.keywords, where
            )
            self.write(node, "func", value.func)
        elif _is_strategy(value):
            _tag(node, "strategy", type(value), where)
            value.write_model_to_hdf5(node.create_group("model"))
        elif _is_xs_set(value):
            _tag(node, "xs_set", type(value), where)
            node.attrs["num_groups_key"] = value.num_groups_key
            self._write_mapping(
                node, "entries", {k: value[k] for k in value.keys()}
            )
        else:
            raise CheckpointError(_unstorable(value, where))

    def _write_call(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        node: h5py.Group,
        kind: str,
        cls: type | None,
        args: Any,
        kwargs: Mapping[str, Any],
        where: str,
    ) -> None:
        """A class and the arguments to call it with."""
        _tag(node, kind, cls, where)
        self.write(node, "args", list(args))
        self.write(node, "kwargs", dict(kwargs))


# One return per scalar type reads as the table it is.
def _scalar(value: Any, where: str) -> tuple[str, Any] | None:  # pylint: disable=too-many-return-statements
    """The kind and HDF5 data for a scalar, or None for anything else."""
    if value is None:
        return "none", h5py.Empty("f")
    if isinstance(value, (bool, np.bool_)):
        return "bool", np.bool_(value)
    if isinstance(value, enum.Enum):
        return None
    if isinstance(value, (int, np.integer)):
        if not -(2**63) <= int(value) < 2**63:
            raise CheckpointError(f"{where}: {value} does not fit in 64 bits")
        return "int", np.int64(value)
    if isinstance(value, (float, np.floating)):
        return "float", np.float64(value)
    if isinstance(value, (complex, np.complexfloating)):
        return "complex", np.complex128(value)
    if isinstance(value, str):
        return "str", value
    if isinstance(value, bytes):
        return "bytes", np.void(value)
    return None


def _nameable(key: Any) -> bool:
    """Whether *key* can name an HDF5 member as it is."""
    return isinstance(key, str) and key not in ("", ".") and "/" not in key


def _tag(
    node: Any, kind: str, cls: type | None = None, where: str = ""
) -> None:
    """Mark *node* with its kind and, for an object, its class."""
    node.attrs[_KIND] = kind
    if cls is not None:
        node.attrs["class"] = _qualified(cls, where)


def _is_reference(value: Any) -> bool:
    """A function or class, stored by where it is imported from.

    A builtin bound to an instance -- ``[].append`` -- is not one: it is
    reached through the instance, which cannot be named.
    """
    if isinstance(value, (type, np.ufunc)) or inspect.isfunction(value):
        return True
    owner = getattr(value, "__self__", None)
    return inspect.isbuiltin(value) and (owner is None or inspect.ismodule(owner))


def _is_strategy(value: Any) -> bool:
    """An ml_tools prediction strategy, which writes its own HDF5."""
    return callable(getattr(value, "write_model_to_hdf5", None)) and callable(
        getattr(type(value), "read_from_file", None)
    )


def _is_xs_set(value: Any) -> bool:
    """An xs_tools XSSet: named arrays and the key of its group count."""
    return (
        hasattr(value, "num_groups_key")
        and callable(getattr(value, "keys", None))
        and hasattr(value, "__setitem__")
    )


def _qualified(value: Any, where: str) -> str:
    """``module:qualname`` for a function or class, checked to import back.

    Raises:
        CheckpointError: If it is a lambda, is defined inside a function, or
            does not import back as itself.
    """
    module = getattr(value, "__module__", None)
    if isinstance(value, np.ufunc):
        module = "numpy"
    qualname = getattr(value, "__qualname__", getattr(value, "__name__", ""))
    if module is None or "<" in qualname:
        raise CheckpointError(_unstorable(value, where))
    target = f"{module}:{qualname}"
    try:
        found = _resolve(target)
    except (ImportError, AttributeError):
        found = None
    if found is not value:
        raise CheckpointError(
            f"{where}: {target} does not import back as the same object, so "
            "it cannot be rebuilt from its name"
        )
    return target


def _unstorable(value: Any, where: str) -> str:
    """Why *value* cannot be stored, and what to do instead."""
    what = getattr(value, "__qualname__", None) or type(value).__name__
    return (
        f"{where}: cannot store {what!r} ({type(value).__name__}). A "
        "checkpoint rebuilds from module-level functions and classes, "
        "dataclasses and Checkpointable objects; a lambda or a function "
        "defined inside another is none of these. Name it at module level, "
        "or save with rebuild=False and use restore_checkpoint on a twin "
        "you build"
    )


# -- Reading ----------------------------------------------------------------


def load_checkpoint(path: str | Path) -> "Twin":
    """Rebuild the twin a checkpoint was saved from, at the state it was in.

    Args:
        path: A file written by :func:`save_checkpoint`.

    Returns:
        A new twin, ready to step on from where the saved one stopped.

    Raises:
        CheckpointError: If the file is not a checkpoint, was saved with
            ``rebuild=False``, or names something that cannot be rebuilt.
    """
    with h5py.File(Path(path), "r") as handle:
        _check_format(handle, path)
        if "twin" not in handle:
            raise CheckpointError(
                f"{path} was saved with rebuild=False, so it holds the state "
                "alone. Build the twin and use restore_checkpoint"
            )
        twin = _Reader().read(handle["twin"])
        twin.load_state_dict(_Reader().read(handle["state"]))
    return twin


def restore_checkpoint(twin: "Twin", path: str | Path) -> "Twin":
    """Load a checkpoint's state into a twin built the same way.

    For a twin holding something a checkpoint cannot rebuild, or to keep
    the objects already in hand.  Components are matched by name.

    Args:
        twin: The twin to restore into.
        path: A file written by :func:`save_checkpoint`.

    Returns:
        *twin*.

    Raises:
        CheckpointError: If the file is not a checkpoint.
        KeyError: If the twin's components or filters are not the ones saved.
    """
    with h5py.File(Path(path), "r") as handle:
        _check_format(handle, path)
        state = _Reader().read(handle["state"])
    return twin.load_state_dict(state)


def checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """The attributes a checkpoint was saved with.

    Args:
        path: A file written by :func:`save_checkpoint`.

    Returns:
        The format's own attributes and whatever *metadata* was given.
    """
    with h5py.File(Path(path), "r") as handle:
        _check_format(handle, path)
        return {key: _plain(value) for key, value in handle.attrs.items()}


def _check_format(handle: h5py.File, path: Any) -> None:
    """Refuse a file that is not a checkpoint this version can read."""
    if handle.attrs.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a dt_tools checkpoint")
    version = int(handle.attrs.get("version", 0))
    if version > VERSION:
        raise CheckpointError(
            f"{path} is checkpoint version {version}; this dt_tools reads up "
            f"to {VERSION}"
        )


class _Reader:  # pylint: disable=too-few-public-methods
    """Decodes one tree, building each object once."""

    def __init__(self) -> None:
        self._built: dict[str, Any] = {}

    def read(self, node: Any) -> Any:
        """The value *node* encodes."""
        kind = node.attrs.get(_KIND)
        if isinstance(node, h5py.Dataset):
            return self._read_dataset(node, kind)
        reader = {
            "list": lambda: self._members(node),
            "tuple": lambda: tuple(self._members(node)),
            "set": lambda: set(self._members(node)),
            "frozenset": lambda: frozenset(self._members(node)),
            "dict": lambda: {key: self.read(node[key]) for key in node},
            "items": lambda: {
                self.read(node[str(i)]["key"]): self.read(node[str(i)]["value"])
                for i in range(len(node))
            },
        }.get(kind)
        if reader is not None:
            return reader()
        value = self._read_object(node, kind)
        self._built[node.name] = value
        return value

    def _members(self, node: h5py.Group) -> list[Any]:
        """A sequence's members, in position order."""
        return [self.read(node[str(index)]) for index in range(len(node))]

    def _read_dataset(self, node: h5py.Dataset, kind: str) -> Any:
        """A scalar, an array, or a name standing for something else."""
        if kind in ("str", "str_array", "ref", "alias", "enum"):
            return self._read_text(node, kind)
        convert = {
            "none": lambda _: None,
            "bool": bool, "int": int, "float": float, "complex": complex,
            "bytes": lambda data: data.tobytes(),
            "array": np.array,
        }
        if kind not in convert:
            raise CheckpointError(f"{node.name}: unknown kind {kind!r}")
        return convert[kind](node[()])

    def _read_text(self, node: h5py.Dataset, kind: str) -> Any:
        """A string, or what a string names."""
        text = node.asstr()[()]
        if kind == "str_array":
            return np.array(text, dtype=str)
        if kind == "ref":
            return _resolve(text)
        if kind == "enum":
            return _resolve(node.attrs["class"])[text]
        if kind == "alias":
            if text not in self._built:
                raise CheckpointError(f"{node.name}: alias to unknown {text}")
            return self._built[text]
        return text

    def _read_object(self, node: h5py.Group, kind: str) -> Any:
        """Build the object an object node describes."""
        if kind == "method":
            return getattr(self.read(node["self"]), node.attrs["name"])
        if kind == "partial":
            return functools.partial(
                self.read(node["func"]),
                *self.read(node["args"]),
                **self.read(node["kwargs"]),
            )
        cls = _resolve(node.attrs["class"])
        if kind == "strategy":
            return _read_strategy(cls, node["model"])
        if kind == "xs_set":
            xs_set = cls(num_groups_key=_plain(node.attrs["num_groups_key"]))
            for key, value in self.read(node["entries"]).items():
                xs_set[key] = value
            return xs_set
        allowed = {
            "object": isinstance(cls, type) and (
                issubclass(cls, Checkpointable) or dataclasses.is_dataclass(cls)
            ),
            "namedtuple": isinstance(cls, type) and issubclass(cls, tuple),
        }
        if not allowed.get(kind, False):
            raise CheckpointError(
                f"{node.name}: will not build {node.attrs['class']} as "
                f"{kind!r}; only Checkpointable classes and dataclasses are "
                "constructed from a checkpoint"
            )
        args = self.read(node["args"])
        kwargs = self.read(node["kwargs"])
        try:
            return cls(*args, **kwargs)
        except Exception as exc:
            exc.add_note(f"while rebuilding {node.name} ({node.attrs['class']})")
            raise


def _read_strategy(cls: type, model: h5py.Group) -> Any:
    """An ml_tools strategy, through the file reader it already has."""
    with tempfile.TemporaryDirectory() as scratch:
        name = os.path.join(scratch, "model.h5")
        with h5py.File(name, "w") as copy:
            for key, value in model.attrs.items():
                copy.attrs[key] = value
            for member in model:
                model.file.copy(model[member], copy, name=member)
        return cls.read_from_file(name)


def _resolve(target: str) -> Any:
    """Import ``module:qualname``."""
    module, _, qualname = str(target).partition(":")
    value: Any = importlib.import_module(module)
    for part in qualname.split("."):
        value = getattr(value, part)
    return value


def _plain(value: Any) -> Any:
    """An attribute as a plain Python value."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


# -- During a run -----------------------------------------------------------


class CheckpointReporter(Reporter):
    """Checkpoints a twin every so many steps of a run, and at its end.

    Each write replaces the last, so the file always holds the most recent
    step.  The step count is kept as the ``steps`` metadata, which is what a
    restart needs to start its source in the right place::

        run(twin, source, CheckpointReporter(twin, "restart.h5", every=100))
        ...
        twin = load_checkpoint("restart.h5")
        done = checkpoint_metadata("restart.h5")["steps"]

    Args:
        twin: The twin being run.  A reporter is handed the context, not the
            twin, so it is given here.
        path: The checkpoint file.
        every: Write on every *n*-th step.
        rebuild: As for :func:`save_checkpoint`.

    Raises:
        ValueError: If *every* is less than one.
    """

    def __init__(
        self,
        twin: "Twin",
        path: str | Path,
        *,
        every: int = 1,
        rebuild: bool = True,
    ) -> None:
        if every < 1:
            raise ValueError(f"every must be >= 1, got {every}")
        self.twin = twin
        self.path = Path(path)
        self.every = int(every)
        self.rebuild = bool(rebuild)
        self.steps = 0
        self._written = 0

    def report(self, state: Mapping[str, Any]) -> None:
        """Count the step, and write if one is due."""
        self.steps += 1
        if self.steps % self.every == 0:
            self._write()

    def close(self) -> None:
        """Write the last step, if it has not been already."""
        if self.steps != self._written:
            self._write()

    def _write(self) -> None:
        """Checkpoint the twin as it stands."""
        save_checkpoint(
            self.twin, self.path, rebuild=self.rebuild,
            metadata={"steps": self.steps},
        )
        self._written = self.steps

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"CheckpointReporter({str(self.path)!r}, every={self.every}, "
            f"{self._written} steps written)"
        )


def _version() -> str:
    """The installed dt_tools version, for the file's provenance."""
    # The package's __getattr__ reads it on first use, which pylint can't see
    # through a from-import.
    import dt_tools  # pylint: disable=import-outside-toplevel,cyclic-import

    return dt_tools.__version__
