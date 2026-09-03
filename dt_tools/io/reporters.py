"""Where a converged step goes.

A reporter is handed the context once per step, after the plan has converged
and after every component has finalized.  It archives, publishes, plots or
prints -- and it does not participate in the model.

A run normally has several: an archive on disk, a feed to a display, a
console trace.  :class:`Reporters` makes that one object, and settles the
three questions having several forces -- ordering, what a failure costs, and
what a reporter is allowed to touch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

__all__ = [
    "CallbackReporter",
    "MemoryReporter",
    "Reporter",
    "Reporters",
    "SocketReporter",
]


def _snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a context, and any array it holds.

    Copying is not optional.  A producer that reuses one buffer -- writing
    into it with ``np.dot(..., out=...)`` and publishing the same object every
    step -- is common and legitimate, and a reporter that keeps the reference
    would find its whole history had quietly become the latest value.

    Args:
        state: The converged context.

    Returns:
        A shallow copy, with anything exposing ``copy()`` copied too.
    """
    out: dict[str, Any] = {}
    for key, value in state.items():
        copier = getattr(value, "copy", None)
        out[key] = copier() if callable(copier) else value
    return out


class Reporter(ABC):
    """Consumes one converged step.

    Subclasses implement :meth:`report`.  A reporter works as a context
    manager, so the usual shape is::

        with Hdf5Reporter("run.h5") as archive:
            run(twin, source, archive)
    """

    @abstractmethod
    def report(self, state: Mapping[str, Any]) -> None:
        """Record one converged step.

        Args:
            state: The context, read-only.  Keep nothing from it without
                copying -- see :func:`_snapshot` for why.
        """

    def close(self) -> None:
        """Flush and release whatever the reporter holds.  A no-op by default."""

    def __enter__(self) -> "Reporter":
        """Return self, so a reporter can be used in a ``with`` block."""
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Close the reporter, however the block ended."""
        self.close()


class Reporters(Reporter):
    """Several reporters, addressed as one.

    Itself a :class:`Reporter`, so a group can be passed anywhere a single one
    is expected, and groups nest.

    Three things a fan-out has to decide, decided here:

    **Order is registration order**, and steps are delivered one reporter at a
    time.  Nothing runs concurrently, so a reporter that is slow makes the run
    slow rather than making it race.

    **One failure does not cost the others their data.** A display socket
    dropping should not lose the archive, so every member is offered the step
    even after one has raised.  Nothing is swallowed: a single failure is
    re-raised as itself, so ``except OSError`` still works, and several are
    raised together as an :class:`ExceptionGroup`.

    **Closing is exhaustive.** Every member is closed even if an earlier one
    raises, the way :class:`contextlib.ExitStack` behaves -- a half-closed
    archive is a truncated file.

    Args:
        reporters: The members, in the order they should be called.
    """

    def __init__(self, reporters: Iterable[Reporter] = ()) -> None:
        self.reporters: list[Reporter] = list(reporters)

    def add(self, reporter: Reporter) -> "Reporters":
        """Append a reporter.

        Args:
            reporter: The reporter to add.

        Returns:
            Self for method chaining.
        """
        self.reporters.append(reporter)
        return self

    def report(self, state: Mapping[str, Any]) -> None:
        """Offer the step to every member, in order.

        Raises:
            Exception: Whatever a member raised, if exactly one did.
            ExceptionGroup: If more than one member raised.
        """
        self._each(lambda reporter: reporter.report(state), "reporting")

    def close(self) -> None:
        """Close every member, in order.

        Raises:
            Exception: Whatever a member raised, if exactly one did.
            ExceptionGroup: If more than one member raised.
        """
        self._each(lambda reporter: reporter.close(), "closing")

    def _each(
        self, action: Callable[[Reporter], None], doing: str
    ) -> None:
        """Apply *action* to every member, collecting failures.

        Args:
            action: What to do with each reporter.
            doing: Named in the group message.

        Raises:
            Exception: The single failure, if there was exactly one.
            ExceptionGroup: All of them, if there was more than one.
        """
        failures: list[Exception] = []
        for reporter in self.reporters:
            try:
                action(reporter)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                failures.append(exc)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise ExceptionGroup(  # noqa: F821  (builtin from 3.11)
                f"{len(failures)} of {len(self.reporters)} reporters failed "
                f"while {doing}",
                failures,
            )

    def __len__(self) -> int:
        """Number of members."""
        return len(self.reporters)

    def __iter__(self) -> Iterator[Reporter]:
        """Iterate the members in order."""
        return iter(self.reporters)

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"Reporters({self.reporters!r})"


class MemoryReporter(Reporter):
    """Keeps every step in a list.

    For a short run, a test, or anything that wants the history in hand rather
    than on disk.  Each step is copied on the way in, so a producer reusing a
    buffer cannot rewrite the history behind it.

    Args:
        keys: Record only these keys.  None keeps everything.
    """

    def __init__(self, keys: Iterable[str] | None = None) -> None:
        self.keys = None if keys is None else set(keys)
        self.history: list[dict[str, Any]] = []

    def report(self, state: Mapping[str, Any]) -> None:
        """Append a copy of the step."""
        snapshot = _snapshot(state)
        if self.keys is not None:
            snapshot = {k: v for k, v in snapshot.items() if k in self.keys}
        self.history.append(snapshot)

    def series(self, key: str) -> list[Any]:
        """Every recorded value of one key, in step order.

        Args:
            key: The context key.

        Returns:
            The values.

        Raises:
            KeyError: If a recorded step lacks the key.
        """
        return [step[key] for step in self.history]

    def __len__(self) -> int:
        """Number of steps recorded."""
        return len(self.history)

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"MemoryReporter({len(self.history)} steps)"


class CallbackReporter(Reporter):
    """Hands each step to a function.

    The escape hatch, for a progress line or a metric push that does not
    warrant a class::

        CallbackReporter(lambda state: print(state["power"]))

    Args:
        callback: Called with the read-only context, once per step.
        on_close: Called with nothing when the run ends.

    Raises:
        TypeError: If *callback* is not callable.
    """

    def __init__(
        self,
        callback: Callable[[Mapping[str, Any]], None],
        *,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        if not callable(callback):
            raise TypeError(
                f"callback must be callable, got {type(callback).__name__}"
            )
        self.callback = callback
        self.on_close = on_close

    def report(self, state: Mapping[str, Any]) -> None:
        """Call the function with the step."""
        self.callback(state)

    def close(self) -> None:
        """Call the closing function, if there is one."""
        if self.on_close is not None:
            self.on_close()

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"CallbackReporter({getattr(self.callback, '__name__', '...')})"


class SocketReporter(Reporter):
    """Publishes each step to a socket.  **Not implemented.**

    A placeholder for the same reason as
    :class:`~dt_tools.io.sources.SocketSource`: the wire format has not been
    chosen, and it determines the dependency as well as the framing.

    Implementing it means deciding what this stub leaves open -- whether a
    slow consumer blocks the twin or is dropped, whether a reconnect replays
    what it missed, and which keys are worth the bandwidth, since a context
    can hold a full flux spectrum every step.

    Args:
        host: Address to publish to.
        port: TCP port.

    Raises:
        NotImplementedError: Always, on construction.
    """

    def __init__(self, host: str, port: int) -> None:
        raise NotImplementedError(
            f"SocketReporter({host!r}, {port}) is a placeholder: the wire "
            "format has not been chosen, so nothing here would agree with "
            "the consumer. Use CallbackReporter to publish with your own "
            "code, or Hdf5Reporter to archive to disk."
        )

    def report(
        self, state: Mapping[str, Any]
    ) -> None:  # pragma: no cover - unreachable
        """Unreachable: construction always raises."""
        raise NotImplementedError
