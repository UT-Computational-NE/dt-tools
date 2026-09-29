"""Where a converged step goes.

A reporter is handed the context once per step, after the plan has converged
and every component has finalized.  It archives, publishes or prints, and
does not participate in the model.  A run normally has several;
:class:`Reporters` makes them one object, and :class:`Sampled` gives one of
them its own cadence::

    run(twin, source, [
        Sampled(Hdf5Reporter("run.h5"), interval=60.0),   # a minute apart
        display,                                          # every step
    ])

A twin stepping at 20 Hz makes 1.7 million steps a day, and an archive
rarely wants all of them.
"""

from __future__ import annotations

import csv
import time, threading, socket, queue
from abc import ABC, abstractmethod
from copy import deepcopy
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dt_tools.core.rates import Ran, Rate

try:
    import msgpack
except ImportError:
    msgpack = None
try:
    import zmq
except ImportError:
    zmq = None

__all__ = [
    "AtClose",
    "CallbackReporter",
    "CsvReporter",
    "MemoryReporter",
    "PanelSpec",
    "PlotReporter",
    "PlotSpec",
    "Reporter",
    "Reporters",
    "Sampled",
    "SeriesSpec",
    "SocketReporter",
    "Translated",
    "ZmqReporter",
]


def _snapshot(
    state: Mapping[str, Any], keys: set[str] | None = None
) -> dict[str, Any]:
    """Copy a context, deeply enough that nothing can rewrite it later.

    A producer that reuses one buffer and publishes it every step is common
    and legitimate; a reporter holding the reference would find its whole
    history had become the latest value.  Deep because one level is not
    enough -- ``dict.copy()`` shares what is inside the container.

    Args:
        state: The converged context.
        keys: Copy only these keys, filtered before copying.

    Returns:
        An independent copy.
    """
    return {
        key: deepcopy(value)
        for key, value in state.items()
        if keys is None or key in keys
    }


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

    * Order is registration order, one reporter at a time.
    * A failure does not cost the others their data: every member is offered
      the step even after one raises.  One failure re-raises as itself, so
      ``except OSError`` still works; several raise as an
      :class:`ExceptionGroup`.
    * Closing reaches every member even if an earlier one raises, since a
      half-closed archive is a truncated file.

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
        self.history.append(_snapshot(state, self.keys))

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


@dataclass(frozen=True)
class SeriesSpec:
    """One plotted series in one panel.

    Args:
        key: Context key containing the value to draw.
        label: Legend label.
        transform: Optional per-value conversion, such as ``lambda p: p / 1e3``.
        scale: Scale factor applied after the transform.
        axis: ``"left"`` or ``"right"`` for a secondary axis.
        color: Matplotlib color override.
        linestyle: Matplotlib line style.
        marker: Matplotlib marker style.
        valid_if: Optional predicate used to keep only valid points.
    """

    key: str
    label: str
    transform: Callable[[Any], float] | None = None
    scale: float = 1.0
    axis: str = "left"
    color: str | None = None
    linestyle: str = "-"
    marker: str | None = None
    alpha: float | None = None
    valid_if: Callable[[Any], bool] | None = None


@dataclass
class PanelSpec:
    """One subplot with a shared x-axis and several series."""

    title: str
    ylabel: str
    x_key: str = "time_min"
    series: list[SeriesSpec] = field(default_factory=list)
    xlabel: str | None = None


@dataclass
class PlotSpec:
    """A small, reusable plotting specification."""

    file: str | Path
    panels: list[PanelSpec] = field(default_factory=list)
    figsize: tuple[float, float] = (10, 7)
    show: bool = False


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


class PlotReporter(Reporter):
    """Collects the run in memory and renders a plot on close.

    The reporter is self-contained: it creates its own ``MemoryReporter`` and
    uses it to keep the history that is rendered.  That history holds only
    the keys the spec names -- each series' key, each panel's ``x_key`` and
    ``dt`` for the time axis -- so a twin carrying a large array does not
    have it copied every step for a plot that never reads it.  To plot
    something computed from such an array, reduce it first with
    :class:`Translated`.

    The keys are read from the spec when the reporter is built, so a panel
    added to the spec afterwards is not recorded.
    """

    def __init__(self, spec: PlotSpec) -> None:
        self.spec = spec
        self.history = MemoryReporter(keys=self._plotted_keys(spec))

    @staticmethod
    def _plotted_keys(spec: PlotSpec) -> set[str]:
        """Every key rendering the spec reads."""
        keys = {"dt"}
        for panel in spec.panels:
            keys.update(series.key for series in panel.series)
            if panel.x_key != "time_min":
                keys.add(panel.x_key)
        return keys

    def report(self, state: Mapping[str, Any]) -> None:
        """Record the step for later rendering."""
        self.history.report(state)

    def _plot_time_series(self, panel: PanelSpec, series: SeriesSpec):
        """Return the x/y points for one series in one panel."""
        x_axis = self._panel_x_axis(panel)
        points: list[tuple[float, float]] = []
        for step, x_value in zip(self.history.history, x_axis):
            raw = step.get(series.key)
            if raw is None:
                continue
            if series.valid_if is not None and not series.valid_if(raw):
                raw = float("nan")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if series.transform is not None:
                value = float(series.transform(value))
            value *= float(series.scale)
            points.append((float(x_value), value))
        return [x for x, _ in points], [y for _, y in points]

    def _panel_x_axis(self, panel: PanelSpec) -> list[float]:
        """Return the x coordinate at each history step for one panel."""
        if panel.x_key == "time_min":
            values: list[float] = []
            elapsed = 0.0
            for step in self.history.history:
                elapsed += float(step.get("dt", 0.0))
                values.append(elapsed / 60.0)
            return values
        return [
            float(step.get(panel.x_key, float("nan")))
            for step in self.history.history
        ]

    def _draw_series(self, ax, panel: PanelSpec, series: SeriesSpec) -> None:
        """Plot one series on the requested axis."""
        xs, ys = self._plot_time_series(panel, series)
        if not xs:
            return
        axis = ax if series.axis == "left" else ax.twinx()
        axis.plot(
            xs,
            ys,
            label=series.label,
            color=series.color,
            linestyle=series.linestyle,
            marker=series.marker,
            alpha=series.alpha,
        )

    def _draw_panel(self, ax, panel: PanelSpec) -> None:
        """Render all series for one panel."""
        ax.set_title(panel.title)
        ax.set_ylabel(panel.ylabel)
        ax.grid(True, alpha=0.3)
        for series in panel.series:
            self._draw_series(ax, panel, series)
        ax.legend()
        if panel.xlabel is not None:
            ax.set_xlabel(panel.xlabel)

    def _render(self) -> None:
        """Render the stored history to the configured output file."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return

        if not self.history.history or not self.spec.panels:
            return

        rows = len(self.spec.panels)
        fig, axes = plt.subplots(rows, 1, figsize=self.spec.figsize, sharex=True)
        if rows == 1:
            axes = [axes]

        for ax, panel in zip(axes, self.spec.panels):
            self._draw_panel(ax, panel)

        if self.spec.panels and self.spec.panels[-1].xlabel is not None:
            axes[-1].set_xlabel(self.spec.panels[-1].xlabel)

        fig.tight_layout()
        output_path = Path(self.spec.file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        if self.spec.show:
            plt.show()
        plt.close(fig)

    def close(self) -> None:
        """Render the collected history to the configured output file."""
        self._render()


class _Client:
    """One connected consumer, its outbound queue, and its sender thread."""

    def __init__(self, sock: socket.socket, address: Any, depth: int) -> None:
        self.sock = sock
        self.address = address
        self.queue: queue.Queue[bytes | None] = queue.Queue(maxsize=depth)
        self.thread: threading.Thread | None = None


class SocketReporter(Reporter):
    """Publish each converged step to TCP consumers.

    Binds and listens; consumers connect and are served from the moment they
    attach.  
    
    Wire format specification:

    **Framing.** A bare concatenation of MessagePack objects.

    **Envelope.** A map with four fields::

        {
            "v": 1,
            "seq": 41,
            "timestamp_ns": 1789234567123456789,
            "data": {"TR": 300.0, ...},
        }

    ``seq`` counts published steps from zero
    
    ``timestamp_ns`` is Unix epoch time in nanoseconds at publish time


    **Slow consumers are dropped**

    **Failures never stop the run.**

    Args:
        host: Interface to bind.
        port: TCP port. Pass 0 to let the OS choose, then read
            :attr:`endpoint`.
        keys: Context keys to publish. ``None`` publishes the whole context.
            Keys absent from the context are ignored and warned about once.
        queue_depth: Envelopes a consumer may fall behind before it is
            dropped.

    Raises:
        ImportError: If msgpack is not installed.
        ValueError: On a non-positive ``queue_depth``
    """

    VERSION = 1
    _SHUTDOWN_TIMEOUT = 1.0

    def __init__(
        self,
        host: str,
        port: int,
        *,
        keys: Sequence[str] | None = None,
        queue_depth: int = 256,
    ) -> None:
        if msgpack is None:
            raise ImportError("SocketReporter requires msgpack. ")

        if queue_depth <= 0:
            raise ValueError(f"queue_depth must be > 0, got {queue_depth}")

        self._keys = None if keys is None else tuple(keys)
        self._queue_depth = queue_depth

        self._clients: list[_Client] = []
        self._lock = threading.Lock()

        self._seq = 0
        self._errors = 0
        self._closed = False

        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._listener.bind((host, port))
            self._listener.listen(8)
        except OSError:
            self._listener.close()
            raise
        self._acceptor = threading.Thread(
            target=self._accept_loop,
            name="SocketReporter-accept",
            daemon=True,
        )
        self._acceptor.start()

    @property
    def endpoint(self) -> tuple[str, int]:
        """The address actually bound, with any OS-assigned port resolved."""
        return self._listener.getsockname()

    @property
    def clients(self) -> int:
        """Consumers currently connected."""
        with self._lock:
            return len(self._clients)

    @property
    def errors(self) -> int:
        """Steps that failed to encode."""
        return self._errors

    def report(self, state: Mapping[str, Any]) -> None:
        """Publish one converged step. Never raises, never blocks on I/O."""
        payload = self._encode(state)
        if payload is not None:
            with self._lock:
                clients = list(self._clients)
            for client in clients:
                try:
                    client.queue.put_nowait(payload)
                except queue.Full:
                    self._drop(
                        client,
                        f"more than {self._queue_depth} envelopes behind",
                    )
        self._seq += 1

    def _encode(self, state: Mapping[str, Any]) -> bytes | None:
        """Build one envelope, or None if the context could not be encoded."""
        try:
            if self._keys is None:
                data = dict(state)
            else:
                data = {k: state[k] for k in self._keys if k in state}
            return msgpack.packb(
                {
                    "v": self.VERSION,
                    "seq": self._seq,
                    "timestamp_ns": time.time_ns(),
                    "data": data,
                },
                default=_pack_default,
                use_bin_type=True,
            )
        except Exception:
            self._errors += 1
            return None

    def _accept_loop(self) -> None:
        """Take connections until the listener closes."""
        while True:
            try:
                sock, address = self._listener.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client = _Client(sock, address, self._queue_depth)
            client.thread = threading.Thread(
                target=self._send_loop,
                args=(client,),
                name=f"SocketReporter-send-{address}",
                daemon=True,
            )
            with self._lock:
                if self._closed:
                    sock.close()
                    return
                self._clients.append(client)
                client.thread.start()

    def _send_loop(self, client: _Client) -> None:
        """Write queued envelopes to one consumer until told to stop."""
        while True:
            payload = client.queue.get()
            if payload is None:
                return
            try:
                client.sock.sendall(payload)
            except OSError as exc:
                self._drop(client, f"write failed: {exc}")
                return

    def _drop(self, client: _Client, reason: str) -> None:
        """Disconnect one consumer. Safe from any thread, and idempotent."""
        with self._lock:
            if client not in self._clients:
                return
            self._clients.remove(client)
        client.sock.close()
        try:
            client.queue.put_nowait(None)
        except queue.Full:
            pass

    def close(self) -> None:
        """Stop accepting, drain what it can, and release every socket."""
        if self._closed:
            return
        self._closed = True
        self._listener.close()
        self._acceptor.join(self._SHUTDOWN_TIMEOUT)

        with self._lock:
            clients = list(self._clients)
            self._clients.clear()

        for client in clients:
            while True:
                try:
                    client.queue.put_nowait(None)
                    break
                except queue.Full:
                    try:
                        client.queue.get_nowait()
                    except queue.Empty:
                        pass

        deadline = time.monotonic() + self._SHUTDOWN_TIMEOUT
        for client in clients:
            client.thread.join(max(0.0, deadline - time.monotonic()))

        for client in clients:
            client.sock.close()

class CsvReporter(Reporter):
    """Writes each reported step as one row of a CSV file.

    The header is fixed by the first step: its keys, in order, or *keys* if
    given.  A later step writes only those columns, blank where it lacks
    one.  Numbers are written at ten significant figures, strings as they
    are; a value that is neither -- an array, a mapping -- is refused at
    the first step, because a CSV row is a line of scalars.

    With a *clock*, a wall-clock column is written first: the moment each
    step began, accumulated from the step size under *dt_key*.  That is
    what turns a stream that carries ``dt`` back into a file a timestamped
    reader can open, and it drops ``dt`` itself, since the stamps now
    carry it.

    Example:
        >>> with CsvReporter("hourly.csv", clock=datetime(2026, 1, 1)) as out:
        ...     pipe(Averaged(source, interval=3600.0), out)

    Args:
        path: The file to write.  Created or truncated at construction.
        keys: The columns, in order.  None takes the first step's keys.
        clock: Wall-clock moment the first step begins at, or None for no
            time column.
        time_key: Name of the wall-clock column.
        dt_key: Key holding each step's duration, s, which the clock
            advances by.
        precision: Significant figures for a number.

    Raises:
        ValueError: If *precision* is not positive.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        path: str | Path,
        *,
        keys: Iterable[str] | None = None,
        clock: datetime | None = None,
        time_key: str = "Timestamp",
        dt_key: str = "dt",
        precision: int = 10,
    ) -> None:
        if precision < 1:
            raise ValueError(f"precision must be >= 1, got {precision}")
        self.path = Path(path)
        self.keys: tuple[str, ...] | None = (
            None if keys is None else tuple(str(key) for key in keys)
        )
        self.clock = clock
        self.time_key = str(time_key)
        self.dt_key = str(dt_key)
        self.precision = int(precision)
        self._rows = 0
        # Held open for the life of the reporter; a `with` would shut it
        # before the first report.
        self._handle = self.path.open(  # pylint: disable=consider-using-with
            "w", newline="", encoding="utf-8"
        )
        self._writer = csv.writer(self._handle)

    @property
    def rows(self) -> int:
        """How many steps have been written."""
        return self._rows

    def _header(self, state: Mapping[str, Any]) -> tuple[str, ...]:
        """Fix the columns from the first step.

        Raises:
            ValueError: If a column's value is not a scalar.
        """
        keys = tuple(state) if self.keys is None else self.keys
        if self.clock is not None:
            keys = tuple(key for key in keys if key != self.dt_key)
        for key in keys:
            if key in state and not _is_scalar(state[key]):
                raise ValueError(
                    f"CsvReporter writes scalars, and {key!r} is a "
                    f"{type(state[key]).__name__}; leave it out with keys="
                )
        return keys

    def _cell(self, value: Any) -> str:
        """One value, as text."""
        if value is None:
            return ""
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, (int, float)):
            return f"{value:.{self.precision}g}"
        return str(value)

    def report(self, state: Mapping[str, Any]) -> None:
        """Write one row, fixing the header on the first.

        Raises:
            KeyError: If a clock was asked for and the step carries no
                *dt_key* to advance it by.
            ValueError: If a first-step value is not a scalar.
        """
        if self.keys is None or self._rows == 0:
            self.keys = self._header(state)
            head = list(self.keys)
            if self.clock is not None:
                head.insert(0, self.time_key)
            self._writer.writerow(head)
        row = [self._cell(state.get(key)) for key in self.keys]
        if self.clock is not None:
            row.insert(0, self.clock.isoformat(sep=" ", timespec="milliseconds"))
            self.clock = self.clock + timedelta(seconds=float(state[self.dt_key]))
        self._writer.writerow(row)
        self._rows += 1

    def close(self) -> None:
        """Flush and close the file."""
        if not self._handle.closed:
            self._handle.close()

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"CsvReporter({str(self.path)!r}, rows={self._rows})"


def _is_scalar(value: Any) -> bool:
    """Whether *value* fits in one CSV cell."""
    return value is None or isinstance(value, (str, bytes, int, float, bool))


class Sampled(Reporter):
    """One reporter, on its own cadence.

    Wraps any reporter, including a :class:`Reporters` group, so an archive
    can be written every minute while a display sees every step.  ``every``
    and ``interval`` mean what they mean for a component; see
    :class:`~dt_tools.core.rates.Rate`.

    The first step is always kept -- an archive that begins one interval in
    has lost its initial condition -- and so is the last, at :meth:`close`,
    unless *final* says otherwise.

    It samples rather than averages: a peak between two samples is not in
    the archive.

    Args:
        reporter: Where the kept steps go.
        every: Keep every *n*-th step.
        interval: Keep a step once this much model time has passed.
        final: Report the last step at close, if it was not already.  The
            state is held by reference rather than copied, so what is
            reported is that step as it stands at close.  Nothing runs
            between the last step and the close of a
            :func:`~dt_tools.io.runner.run`; copying every skipped step
            instead would cost exactly what the sampling saves.

    Raises:
        ValueError: If the cadence is malformed -- see
            :class:`~dt_tools.core.rates.Rate`.
    """

    def __init__(
        self,
        reporter: Reporter,
        *,
        every: int | None = None,
        interval: float | None = None,
        final: bool = True,
    ) -> None:
        self.reporter = reporter
        self.rate = Rate(every=every, interval=interval)
        self.final = bool(final)
        self._steps = 0
        self._kept = 0
        self._clock = 0.0
        self._last_kept: Ran | None = None
        self._pending: Mapping[str, Any] | None = None

    def report(self, state: Mapping[str, Any]) -> None:
        """Keep this step, or let it pass.

        Args:
            state: The converged context.

        Raises:
            KeyError: If this samples on an interval and the state carries
                no ``dt`` to accumulate model time from.
        """
        self._steps += 1
        self._clock += self._step_time(state)
        if not self.rate.due(self._steps, self._clock, self._last_kept):
            self._pending = state
            return
        self._last_kept = self.rate.ran(
            self._steps, self._clock, self._last_kept
        )
        self._pending = None
        self._kept += 1
        self.reporter.report(state)

    def _step_time(self, state: Mapping[str, Any]) -> float:
        """This step's dt, or zero when the cadence does not need one.

        Args:
            state: The converged context.

        Returns:
            The timestep.

        Raises:
            KeyError: If an interval was asked for and there is no ``dt``.
        """
        if self.rate.interval is None:
            return 0.0
        if "dt" not in state:
            raise KeyError(
                "Sampled(interval=...) accumulates model time from 'dt', "
                "which this state does not carry. Report on every= instead, "
                "or put a dt in the context"
            )
        return float(state["dt"])

    def close(self) -> None:
        """Report the final step if it was missed, then close the reporter."""
        pending, self._pending = self._pending, None
        try:
            if pending is not None and self.final:
                self._kept += 1
                self.reporter.report(pending)
        finally:
            self.reporter.close()

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"Sampled({self.reporter!r}, {self.rate}, "
            f"kept {self._kept} of {self._steps})"
        )


class Translated(Reporter):
    """One reporter, handed a reduction of each step instead of all of it.

    Wraps any reporter, as :class:`Sampled` does: that decides *when* a
    reporter sees a step, and this decides *what* it sees.  *translate* is
    called with each converged context and returns the mapping passed on --
    the handful of numbers a plot needs, the scalars a CSV can hold, a
    profile collapsed out of a field -- and nothing else from the step is
    kept, so a twin publishing a large array costs a reporter only what it
    reduces the array to.

    The two nest either way round::

        Sampled(Translated(Hdf5Reporter("field.h5"), profiles), interval=86400)
        Translated(Sampled(CsvReporter("hourly.csv"), every=2), scalars)

    The first reduces only the steps it keeps; the second reduces every
    step and keeps some.

    Args:
        reporter: Where the reduced steps go.
        translate: ``translate(state) -> mapping``.  Called once per step
            with the read-only context; what it returns is copied into a
            plain dict before it is passed on.

    Raises:
        TypeError: If *translate* is not callable.
    """

    def __init__(
        self,
        reporter: Reporter,
        translate: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    ) -> None:
        if not callable(translate):
            raise TypeError(
                f"translate must be callable, got {type(translate).__name__}"
            )
        self.reporter = reporter
        self.translate = translate

    def report(self, state: Mapping[str, Any]) -> None:
        """Reduce the step and pass the reduction on."""
        self.reporter.report(dict(self.translate(state)))

    def close(self) -> None:
        """Close the wrapped reporter."""
        self.reporter.close()

    def __repr__(self) -> str:
        """Return a string representation."""
        name = getattr(self.translate, "__name__", "...")
        return f"Translated({self.reporter!r}, {name})"


class AtClose(Reporter):
    """One reporter, handed only the last step, when the run ends.

    The third answer to *when* a reporter hears about a run, beside every
    step (a reporter on its own) and every so often (:class:`Sampled`): once,
    at the end.  For a report that summarises the whole run -- written to a
    file, sent over a socket -- whose content is decided at close::

        AtClose(Translated(CsvReporter("summary.csv"), summarise))

    ``summarise`` then runs once, on the final state, and whatever it reads
    beyond that state -- a component's accumulated history -- is read as it
    stands at the end.

    The last step is held by reference rather than copied, as
    :class:`Sampled` holds its final step: nothing runs between the last
    step and the close of a :func:`~dt_tools.io.runner.run`, and copying
    every step to keep one would cost what the wrapper exists to save.

    A run with no steps reports nothing; the wrapped reporter is closed
    either way.

    Args:
        reporter: Where the last step goes.
    """

    def __init__(self, reporter: Reporter) -> None:
        self.reporter = reporter
        self._last: Mapping[str, Any] | None = None

    def report(self, state: Mapping[str, Any]) -> None:
        """Hold the step; only the last one held is ever passed on."""
        self._last = state

    def close(self) -> None:
        """Report the last step, if there was one, and close."""
        if self._last is not None:
            last, self._last = self._last, None
            self.reporter.report(last)
        self.reporter.close()

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"AtClose({self.reporter!r})"

def _pack_default(obj: Any) -> Any:
    """Encode values MessagePack does not handle natively."""
    if getattr(obj, "ndim", None) == 0 and hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return f"<unserializable {type(obj).__name__}>"


class ZmqReporter(Reporter):
    """Publish each converged step on a ZeroMQ PUB socket.

    Every step is sent as a single frame: ``topic`` followed immediately by
    a MessagePack-encoded envelope of the form::

        {
            "seq": 41,
            "timestamp_ns": 1789234567123456789,
            "data": {"TR": 300.0, ...},
        }

    ``seq`` counts published steps from zero. ``timestamp_ns`` is Unix epoch
    time in nanoseconds.

    Args:
        host: Interface to bind (``"*"`` for all) or address to connect to.
        port: TCP port. Pass 0 when binding to let the OS choose, then read
            :attr:`endpoint`.
        bind: Bind the socket instead of connecting.
        topic: Prefix subscribers match on. ``b""`` is received by every
            subscriber. Avoid topics that are prefixes of one another --
            ``b"twin"`` also matches a subscriber filtering ``b"twin_debug"``.
        keys: Context keys to publish. ``None`` publishes the whole context,
            which raises on any value the packer cannot encode.
        hwm: Outbound queue depth per subscriber before messages are dropped.
        linger: Seconds :meth:`close` waits for queued messages to flush.
            Zero discards them, so the tail of a run can go missing.
        warmup: Seconds to sleep after binding, to let already-running
            subscribers finish their handshake before step zero is sent.

    Raises:
        ImportError: If the ZeroMQ dependencies are not installed.
        ValueError: If ``linger`` or ``warmup`` is negative, or ``hwm`` is
            not positive.
    """

    def __init__(
        self,
        host: str = "*",
        port: int = 5555,
        *,
        bind: bool = True,
        topic: bytes = b"",
        keys: Sequence[str] | None = None,
        hwm: int = 50,
        linger: float = 0.0,
        warmup: float = 0.0,
    ) -> None:
        if zmq is None or msgpack is None:
            raise ImportError(
                "ZmqReporter requires pyzmq and msgpack. "
            )

        if hwm <= 0:
            raise ValueError(f"hwm must be > 0, got {hwm}")

        if linger < 0.0:
            raise ValueError(f"linger must be >= 0, got {linger}")

        if warmup < 0.0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")

        self._topic = topic
        self._keys = None if keys is None else tuple(keys)
        self._seq = 0
        self._errors = 0
        self._closed = False

        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.PUB)
        # SNDHWM: outbound queue depth per subscriber. Past it, PUB drops new
        # messages for that subscriber rather than blocking the publisher.
        self._socket.setsockopt(zmq.SNDHWM, hwm)
        # LINGER: milliseconds close() waits for queued messages to flush.
        # 0 discards them immediately; -1 would block forever.
        self._socket.setsockopt(zmq.LINGER, round(linger * 1000))

        endpoint = f"tcp://{host}:{port}"
        if bind:
            self._socket.bind(endpoint)
        else:
            self._socket.connect(endpoint)

        if warmup > 0.0:
            time.sleep(warmup)

    @property
    def endpoint(self) -> str:
        """The endpoint actually in use, with any OS-assigned port resolved."""
        return self._socket.getsockopt_string(zmq.LAST_ENDPOINT)

    @property
    def published(self) -> int:
        """Steps handed to the socket. Not a delivery count -- see the class
        docstring on dropping."""
        return self._seq

    def report(self, state: Mapping[str, Any]) -> None:
        """Publish one converged step.

        Args:
            state: The context, read-only.
        """
        try:
            if self._keys is None:
                data = dict(state)
            else:
                data = {k: state[k] for k in self._keys if k in state}
            payload = msgpack.packb(
                {
                    "seq": self._seq,
                    "timestamp_ns": time.time_ns(),
                    "data": data,
                },
                default=_pack_default,
                use_bin_type=True,
            )
            self._socket.send(self._topic + payload)
        except Exception:
            self._errors += 1
        finally:
            self._seq += 1

    @property
    def errors(self) -> int:
        """Steps that failed to publish."""
        return self._errors

    def close(self) -> None:
        """Close the ZeroMQ socket. Safe to call more than once."""
        if not self._closed:
            self._socket.close()
            self._closed = True


