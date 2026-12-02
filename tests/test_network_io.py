# pylint: disable=too-many-lines
# One module per transport would split the shared helpers across files;
# kept whole until it grows further.
"""Tests for the network sources and reporters.

Everything here runs over the loopback interface with real sockets and
threads, which is why it is kept apart from test_io.py.  Every wait is
bounded, so a regression fails instead of hanging the suite.
"""

from __future__ import annotations

import math
import socket
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest

msgpack = pytest.importorskip("msgpack")

# pylint: disable=wrong-import-position
from dt_tools import Component, Twin
from dt_tools.io import pipe, run
from dt_tools.io.reporters import CallbackReporter, SocketReporter, ZmqReporter
from dt_tools.io import reporters as reporters_module
from dt_tools.io import sources as sources_module
from dt_tools.io.sources import (
    Joined,
    SocketSource,
    Source,
    StaleSampleError,
    ZmqSource,
)

try:
    import zmq
except ImportError:
    zmq = None

needs_zmq = pytest.mark.skipif(zmq is None, reason="pyzmq is not installed")

#: Longest any single wait may take before a test fails, s.
WAIT = 2.0

#: Receive timeout for ZeroMQ sources, s.  Short, because every synced
#: source spends one of these confirming the queue is empty.
ZMQ_TIMEOUT = 0.1


# --- Shared helpers ---------------------------------------------------------


def wait_for(condition, timeout: float = WAIT) -> None:
    """Poll *condition* until it holds, or fail after *timeout*."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"condition not met within {timeout} s")
        time.sleep(0.005)


def poll_until(source, timeout: float = WAIT):
    """Poll *source* until it returns something, or fail after *timeout*."""
    deadline = time.monotonic() + timeout
    while (row := source.poll()) is None:
        if time.monotonic() > deadline:
            raise AssertionError(f"nothing arrived within {timeout} s")
        time.sleep(0.005)
    return row


def envelope(data, *, timestamp_ns: int | None = None, **extra) -> bytes:
    """A well-formed version-1 envelope, packed."""
    return msgpack.packb(
        {
            "v": 1,
            "timestamp_ns": time.time_ns() if timestamp_ns is None else timestamp_ns,
            "data": data,
            **extra,
        },
        use_bin_type=True,
    )


def free_port() -> int:
    """A port with nothing listening on it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ListSource(Source):  # pylint: disable=too-few-public-methods
    """Serves the rows it was given, in order."""

    def __init__(self, rows):
        self.rows = list(rows)

    def read(self):
        """The next row, or None when there are none left."""
        return self.rows.pop(0) if self.rows else None


# --- SocketSource -----------------------------------------------------------


@pytest.fixture(name="sender")
def sender_fixture():
    """A listening socket standing in for the remote sender."""
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(WAIT)
    yield listener
    listener.close()


def connect(sender, **kwargs):
    """A SocketSource connected to *sender*, and the sender's end of it."""
    kwargs.setdefault("timeout", WAIT)
    source = SocketSource(*sender.getsockname(), **kwargs)
    peer, _ = sender.accept()
    return source, peer


class TestSocketSource:
    """Reading envelopes from a TCP sender."""

    def test_it_returns_each_envelopes_data_in_order(self, sender) -> None:
        """Only the data map is returned, not the envelope."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(envelope({"x": 1.0}) + envelope({"x": 2.0}))
            assert source.read() == {"x": 1.0}
            assert source.read() == {"x": 2.0}

    def test_a_clean_close_ends_the_stream(self, sender) -> None:
        """Read returns None, so iteration stops."""
        source, peer = connect(sender)
        with source:
            with peer:
                peer.sendall(envelope({"x": 1.0}))
            assert list(source) == [{"x": 1.0}]

    def test_an_envelope_split_across_sends_is_reassembled(self, sender) -> None:
        """TCP is a byte stream; one envelope may arrive in pieces."""
        payload = envelope({"x": 1.0})
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(payload[:5])
            rest = threading.Timer(0.05, peer.sendall, args=(payload[5:],))
            rest.start()
            assert source.read() == {"x": 1.0}
            rest.join()

    def test_a_sender_closing_mid_envelope_is_an_error(self, sender) -> None:
        """A truncated stream is reported, not mistaken for a clean end."""
        source, peer = connect(sender)
        with source:
            with peer:
                peer.sendall(envelope({"x": 1.0})[:-1])
            with pytest.raises(ConnectionError, match="mid-envelope"):
                source.read()

    @pytest.mark.parametrize(
        "message, match",
        [
            ([1, 2, 3], "MessagePack map"),
            ({"timestamp_ns": 1, "data": {}}, "envelope version"),
            ({"v": 2, "timestamp_ns": 1, "data": {}}, "envelope version"),
            ({"v": 1, "data": {}}, "timestamp_ns"),
            ({"v": 1, "timestamp_ns": 1.5, "data": {}}, "timestamp_ns"),
            ({"v": 1, "timestamp_ns": True, "data": {}}, "timestamp_ns"),
            ({"v": 1, "timestamp_ns": 1, "data": [1]}, "'data'"),
        ],
        ids=[
            "not-a-map",
            "no-version",
            "wrong-version",
            "no-timestamp",
            "float-timestamp",
            "bool-timestamp",
            "data-not-a-map",
        ],
    )
    def test_a_malformed_envelope_is_rejected(self, sender, message, match) -> None:
        """Each field is checked; every violation is a ValueError."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(msgpack.packb(message))
            with pytest.raises(ValueError, match=match):
                source.read()

    def test_invalid_messagepack_is_a_value_error(self, sender) -> None:
        """0xc1 is never valid; callers need not import msgpack to catch it."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(b"\xc1")
            with pytest.raises(ValueError):
                source.read()

    def test_unknown_top_level_fields_are_ignored(self, sender) -> None:
        """So a sender can add fields without breaking older readers."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(envelope({"x": 1.0}, seq=7, origin="console"))
            assert source.read() == {"x": 1.0}

    def test_a_stale_sample_is_rejected(self, sender) -> None:
        """Ten seconds old against a one-second limit."""
        source, peer = connect(sender, max_age=1.0)
        with source, peer:
            old = time.time_ns() - 10 * 10**9
            peer.sendall(envelope({"x": 1.0}, timestamp_ns=old))
            with pytest.raises(StaleSampleError, match="s old"):
                source.read()

    def test_a_fresh_sample_passes_the_age_check(self, sender) -> None:
        """The check must not reject ordinary input."""
        source, peer = connect(sender, max_age=1.0)
        with source, peer:
            peer.sendall(envelope({"x": 1.0}))
            assert source.read() == {"x": 1.0}

    def test_silence_past_the_timeout_raises(self, sender) -> None:
        """A quiet sender is an error once the timeout passes."""
        source, peer = connect(sender, timeout=0.05)
        with source, peer:
            with pytest.raises(TimeoutError, match="Timed out"):
                source.read()

    def test_drain_returns_the_newest_buffered_envelope(self, sender) -> None:
        """Older envelopes already received are discarded."""
        source, peer = connect(sender, drain=True)
        with source, peer:
            peer.sendall(b"".join(envelope({"i": i}) for i in range(5)))
            time.sleep(0.05)  # let every byte arrive before the first recv
            assert source.read() == {"i": 4}

    def test_an_envelope_larger_than_max_buffer_is_refused(self, sender) -> None:
        """Memory held for one envelope is bounded."""
        source, peer = connect(sender, max_buffer=1024)
        with source, peer:
            peer.sendall(envelope({"blob": b"x" * 4096}))
            with pytest.raises(ValueError, match="max_buffer"):
                source.read()

    @pytest.mark.parametrize(
        "kwargs",
        [{"timeout": 0.0}, {"timeout": -1.0}, {"max_age": 0.0}, {"max_buffer": 0}],
    )
    def test_non_positive_limits_are_rejected(self, kwargs) -> None:
        """Checked before any connection; max_buffer=0 would mean unlimited."""
        with pytest.raises(ValueError, match="must be > 0"):
            SocketSource("127.0.0.1", 1, **kwargs)

    def test_no_sender_is_a_connection_error(self) -> None:
        """Raised at construction, not at the first read."""
        with pytest.raises(ConnectionRefusedError):
            SocketSource("127.0.0.1", free_port(), timeout=WAIT)

    def test_poll_returns_none_when_nothing_has_arrived(self, sender) -> None:
        """The contract Source.poll states for a live source."""
        source, peer = connect(sender, timeout=0.05)
        with source, peer:
            assert source.poll() is None

    def test_poll_returns_an_envelope_once_it_has_arrived(self, sender) -> None:
        """One per call, in order."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(envelope({"x": 1.0}) + envelope({"x": 2.0}))
            assert poll_until(source) == {"x": 1.0}
            assert source.poll() == {"x": 2.0}
            assert source.poll() is None

    def test_poll_keeps_a_partial_envelope_for_later(self, sender) -> None:
        """Half an envelope is not an envelope yet, and is not lost."""
        payload = envelope({"x": 1.0})
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(payload[:5])
            time.sleep(0.05)
            assert source.poll() is None
            peer.sendall(payload[5:])
            time.sleep(0.05)
            assert source.poll() == {"x": 1.0}

    def test_poll_after_a_clean_close_returns_none(self, sender) -> None:
        """End of stream reads as nothing available."""
        source, peer = connect(sender)
        with source:
            peer.close()
            time.sleep(0.05)
            assert source.poll() is None
            assert source.poll() is None

    def test_poll_after_a_close_mid_envelope_is_an_error(self, sender) -> None:
        """Truncation is reported by poll as it is by read."""
        source, peer = connect(sender)
        with source:
            with peer:
                peer.sendall(envelope({"x": 1.0})[:-1])
            time.sleep(0.05)
            with pytest.raises(ConnectionError, match="mid-envelope"):
                source.poll()


class TestArrayInputs:
    """Lists of numbers reach the twin as numpy arrays; nothing else changes."""

    @pytest.mark.parametrize(
        "value, dtype, shape",
        [
            ([1.0, 2.5], np.float64, (2,)),
            ([1, 2], np.int64, (2,)),
            ([1, 2.5], np.float64, (2,)),
            ([[1.0, 2.0], [3.0, 4.0]], np.float64, (2, 2)),
            ([True, False], np.bool_, (2,)),
            ([], np.float64, (0,)),
        ],
        ids=["floats", "ints", "mixed", "2-d", "bools", "empty"],
    )
    def test_a_list_of_numbers_becomes_an_array(
        self, sender, value, dtype, shape
    ) -> None:
        """With the dtype numpy infers and the shape of the nesting."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(envelope({"x": value}))
            received = source.read()["x"]
        assert isinstance(received, np.ndarray)
        assert received.dtype == dtype
        assert received.shape == shape
        np.testing.assert_array_equal(received, np.asarray(value))

    @pytest.mark.parametrize(
        "value",
        [["PULSE", "STEADY"], [1, "a"], [[1, 2], [3]], [1.0, None], [{"t": 1}]],
        ids=["strings", "mixed-string", "ragged", "with-none", "maps"],
    )
    def test_anything_else_stays_a_list(self, sender, value) -> None:
        """Converting these would change their values or fail."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(envelope({"x": value}))
            assert source.read()["x"] == value

    def test_arrays_false_keeps_lists(self, sender) -> None:
        """For a twin that wants lists, or has no numpy."""
        source, peer = connect(sender, arrays=False)
        with source, peer:
            peer.sendall(envelope({"x": [1.0, 2.0]}))
            received = source.read()["x"]
        assert received == [1.0, 2.0]
        assert isinstance(received, list)

    @pytest.mark.parametrize("make", ["socket", pytest.param("zmq", marks=needs_zmq)])
    def test_arrays_without_numpy_fails_at_construction(
        self, monkeypatch, make
    ) -> None:
        """Loudly, naming the way out, rather than on the first message."""
        monkeypatch.setattr(sources_module, "np", None)
        cls = SocketSource if make == "socket" else ZmqSource
        with pytest.raises(ImportError, match="arrays=False"):
            cls("127.0.0.1", 1)

    def test_arrays_false_needs_no_numpy(self, sender, monkeypatch) -> None:
        """The option exists so numpy is not a requirement."""
        monkeypatch.setattr(sources_module, "np", None)
        source, peer = connect(sender, arrays=False)
        with source, peer:
            peer.sendall(envelope({"x": [1.0, 2.0]}))
            assert source.read()["x"] == [1.0, 2.0]

    def test_scalars_stay_python_scalars(self, sender) -> None:
        """Only lists are converted."""
        source, peer = connect(sender)
        with source, peer:
            peer.sendall(envelope({"x": 1.5, "n": 2, "mode": "PULSE"}))
            received = source.read()
        assert received == {"x": 1.5, "n": 2, "mode": "PULSE"}
        assert type(received["x"]) is float  # pylint: disable=unidiomatic-typecheck


# --- SocketReporter ---------------------------------------------------------


@pytest.fixture(name="reporter")
def reporter_fixture():
    """A SocketReporter on an OS-assigned port."""
    reporter = SocketReporter("127.0.0.1", 0)
    yield reporter
    reporter.close()


def attach(reporter, count: int = 1) -> list[socket.socket]:
    """Raw consumers, connected and registered by *reporter*."""
    expected = reporter.clients + count
    consumers = [
        socket.create_connection(reporter.endpoint, timeout=WAIT)
        for _ in range(count)
    ]
    wait_for(lambda: reporter.clients == expected)
    return consumers


def park_acceptor(reporter) -> None:
    """Ensure the accept thread is blocked inside accept().

    The close defects below only show once it is, so a test that closes
    straight after construction passes or fails depending on scheduling.
    One accepted consumer proves the thread has gone round its loop.
    """
    consumer = attach(reporter)[0]
    consumer.close()
    time.sleep(0.05)


def reporter_threads(before: set, senders_only: bool = False) -> list[str]:
    """Names of live SocketReporter threads started since *before*.

    Threads already alive at *before* are excluded, so a reporter another
    test left open cannot fail this one.
    """
    prefix = "SocketReporter-send" if senders_only else "SocketReporter"
    return [
        th.name for th in threading.enumerate()
        if th not in before and th.name.startswith(prefix)
    ]


def receive(consumer, count: int | None = None) -> list[dict]:
    """Read *count* envelopes from a raw consumer, or all of them until EOF."""
    unpacker = msgpack.Unpacker(raw=False)
    messages: list[dict] = []
    while count is None or len(messages) < count:
        chunk = consumer.recv(65536)
        if not chunk:
            if count is None:
                break
            raise AssertionError(f"stream ended after {len(messages)} envelopes")
        unpacker.feed(chunk)
        messages.extend(unpacker)
    return messages


class TestSocketReporter:
    """Publishing converged steps to TCP consumers."""

    def test_port_zero_binds_an_ephemeral_port(self, reporter) -> None:
        """The endpoint reports the port actually bound."""
        host, port = reporter.endpoint
        assert host == "127.0.0.1"
        assert port > 0

    def test_each_step_is_sent_as_a_version_1_envelope(self, reporter) -> None:
        """All four fields, with a publish-time timestamp."""
        consumer = attach(reporter)[0]
        with consumer:
            before = time.time_ns()
            reporter.report({"power": 1.5})
            message = receive(consumer, 1)[0]
        assert message["v"] == 1
        assert message["seq"] == 0
        assert message["data"] == {"power": 1.5}
        assert before <= message["timestamp_ns"] <= time.time_ns()

    def test_seq_counts_steps_published_not_delivered(self, reporter) -> None:
        """A late consumer sees the gap, so it can tell it joined late."""
        reporter.report({"x": 0.0})
        reporter.report({"x": 1.0})
        consumer = attach(reporter)[0]
        with consumer:
            reporter.report({"x": 2.0})
            message = receive(consumer, 1)[0]
        assert message["seq"] == 2

    def test_keys_select_what_is_published(self) -> None:
        """Absent keys are skipped rather than raising."""
        with SocketReporter("127.0.0.1", 0, keys=["power", "absent"]) as reporter:
            consumer = attach(reporter)[0]
            with consumer:
                reporter.report({"power": 1.0, "flux": 2.0})
                message = receive(consumer, 1)[0]
        assert message["data"] == {"power": 1.0}

    def test_a_step_that_cannot_be_encoded_raises(self, reporter) -> None:
        """A publishing bug is loud; the step is not sent and seq skips it."""
        consumer = attach(reporter)[0]
        with consumer:
            with pytest.raises(TypeError, match="cannot encode"):
                reporter.report({"bad": object()})
            reporter.report({"x": 1.0})
            message = receive(consumer, 1)[0]
        assert message["seq"] == 1
        assert message["data"] == {"x": 1.0}

    def test_reporting_with_no_consumers_is_harmless(self, reporter) -> None:
        """Nothing connected is the normal state at startup."""
        reporter.report({"x": 1.0})
        assert reporter.clients == 0

    def test_every_consumer_receives_every_step(self, reporter) -> None:
        """Consumers are independent."""
        consumers = attach(reporter, 2)
        for step in range(3):
            reporter.report({"step": step})
        for consumer in consumers:
            with consumer:
                steps = [m["data"]["step"] for m in receive(consumer, 3)]
            assert steps == [0, 1, 2]

    def test_a_consumer_that_stops_reading_is_dropped(self) -> None:
        """Its queue fills, and it is disconnected instead of blocking."""
        blob = b"x" * 256 * 1024
        with SocketReporter("127.0.0.1", 0, queue_depth=1) as reporter:
            consumer = attach(reporter)[0]
            with consumer:
                for _ in range(1000):
                    reporter.report({"blob": blob})
                    if reporter.clients == 0:
                        break
                assert reporter.clients == 0

    def test_a_consumer_that_disconnects_is_dropped(self, reporter) -> None:
        """A failed write removes it; the run is not interrupted."""
        consumer = attach(reporter)[0]
        consumer.close()
        deadline = time.monotonic() + WAIT
        while reporter.clients and time.monotonic() < deadline:
            reporter.report({"x": 1.0})
            time.sleep(0.005)
        assert reporter.clients == 0

    def test_close_sends_what_was_queued_then_ends_the_stream(self) -> None:
        """Nothing reported before close is lost, and the consumer sees EOF."""
        reporter = SocketReporter("127.0.0.1", 0)
        consumer = attach(reporter)[0]
        for step in range(50):
            reporter.report({"step": step})
        reporter.close()
        with consumer:
            messages = receive(consumer)
        assert [m["seq"] for m in messages] == list(range(50))

    def test_close_is_idempotent(self, reporter) -> None:
        """A context manager plus an explicit close is a normal accident."""
        reporter.close()
        reporter.close()

    def test_close_returns_promptly(self) -> None:
        """Closing must not wait out the accept thread's timeout.

        On Linux, closing a listening socket does not wake a thread blocked
        in accept(), so without shutdown() first this takes the full
        _SHUTDOWN_TIMEOUT, 1 s.
        """
        reporter = SocketReporter("127.0.0.1", 0)
        park_acceptor(reporter)
        start = time.monotonic()
        reporter.close()
        assert time.monotonic() - start < 0.5

    def test_after_close_new_connections_are_refused(self) -> None:
        """The port is released, not left accepting into a closed reporter."""
        reporter = SocketReporter("127.0.0.1", 0)
        endpoint = reporter.endpoint
        park_acceptor(reporter)
        reporter.close()
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(endpoint, timeout=WAIT)

    def test_close_is_bounded_when_a_consumer_has_stopped_reading(self) -> None:
        """A consumer that never reads cannot make close() hang.

        Its sender thread is blocked in sendall() with steps still queued.
        close() waits _SHUTDOWN_TIMEOUT for it, then cuts the connection.
        """
        before = set(threading.enumerate())
        with SocketReporter("127.0.0.1", 0, queue_depth=1000) as reporter:
            consumer = attach(reporter)[0]
            with consumer:
                blob = b"x" * 256 * 1024
                for _ in range(100):  # far more than the kernel buffers hold
                    reporter.report({"blob": blob})
                assert reporter.clients == 1  # stuck, not yet dropped
                start = time.monotonic()
                reporter.close()
                limit = 2 * SocketReporter._SHUTDOWN_TIMEOUT  # pylint: disable=protected-access
                assert time.monotonic() - start < limit + 0.5
                wait_for(lambda: not reporter_threads(before))

    def test_close_leaves_no_threads_running(self) -> None:
        """The accept thread and every sender thread exit."""
        before = set(threading.enumerate())
        reporter = SocketReporter("127.0.0.1", 0)
        consumers = attach(reporter, 2)
        reporter.report({"x": 1.0})
        reporter.close()
        for consumer in consumers:
            consumer.close()
        wait_for(lambda: not reporter_threads(before))

    def test_a_dropped_consumer_leaves_no_thread_running(self) -> None:
        """Dropping a consumer wakes a sender thread blocked in sendall().

        First 25 MB are sent slowly enough for the sender to keep up until
        the kernel buffers are full, so it is certainly blocked.  Then the
        queue is filled at full speed to force the drop.
        """
        blob = b"x" * 256 * 1024
        before = set(threading.enumerate())
        with SocketReporter("127.0.0.1", 0, queue_depth=128) as reporter:
            consumer = attach(reporter)[0]
            with consumer:
                for _ in range(100):
                    reporter.report({"blob": blob})
                    time.sleep(0.002)
                assert reporter.clients == 1
                for _ in range(200):
                    reporter.report({"blob": blob})
                    if reporter.clients == 0:
                        break
                assert reporter.clients == 0
                wait_for(lambda: not reporter_threads(before, senders_only=True))

    @pytest.mark.parametrize("depth", [0, -1])
    def test_queue_depth_must_be_positive(self, depth) -> None:
        """Checked before the port is bound."""
        with pytest.raises(ValueError, match="queue_depth"):
            SocketReporter("127.0.0.1", 0, queue_depth=depth)

    def test_a_port_in_use_raises(self, reporter) -> None:
        """Bind failure surfaces at construction."""
        with pytest.raises(OSError):
            SocketReporter("127.0.0.1", reporter.endpoint[1])

    def test_socket_source_reads_what_it_publishes(self) -> None:
        """The two halves of the wire format agree, through pipe()."""
        reporter = SocketReporter("127.0.0.1", 0)
        source = SocketSource(*reporter.endpoint, timeout=WAIT)
        wait_for(lambda: reporter.clients == 1)
        rows = [{"x": float(i), "dt": 1.0} for i in range(5)]
        pipe(ListSource(rows), reporter)  # closes the reporter
        with source:
            assert list(source) == rows


class TestEnvelopeValues:
    """What a value becomes on the wire, for both reporters.

    Both pack through _pack_envelope, so SocketReporter stands in for
    ZmqReporter here.
    """

    @pytest.mark.parametrize(
        "value, expected",
        [
            (np.arange(4.0).reshape(2, 2), [[0.0, 1.0], [2.0, 3.0]]),
            (np.array([0.1], dtype=np.float32), [float(np.float32(0.1))]),
            (np.array([1, 2], dtype=np.int32), [1, 2]),
            (np.array([True, False]), [True, False]),
            (np.array([math.nan, 1.0]), [math.nan, 1.0]),
            (np.array(2.5), 2.5),
            (np.zeros(0), []),
            (np.float32(0.5), 0.5),
            (np.bool_(True), True),
        ],
        ids=[
            "2-d", "float32", "int32", "bool", "nan", "0-d", "empty",
            "float32-scalar", "bool-scalar",
        ],
    )
    def test_numpy_values_arrive_as_plain_values(
        self, reporter, value, expected
    ) -> None:
        """Arrays as nested lists, keeping shape; the dtype is not sent."""
        consumer = attach(reporter)[0]
        with consumer:
            reporter.report({"v": value})
            message = receive(consumer, 1)[0]
        np.testing.assert_equal(message["data"]["v"], expected)  # NaN == NaN

    @pytest.mark.parametrize(
        "value",
        [np.array([1 + 2j]), np.array(["2026-01-01"], dtype="datetime64[s]")],
        ids=["complex", "datetime64"],
    )
    def test_an_unsupported_array_raises_for_the_whole_step(
        self, reporter, value
    ) -> None:
        """No part of the step is sent, other keys included."""
        consumer = attach(reporter)[0]
        with consumer:
            with pytest.raises(TypeError, match="cannot encode"):
                reporter.report({"bad": value, "power": 1.0})
            reporter.report({"power": 2.0})
            message = receive(consumer, 1)[0]
        assert message["data"] == {"power": 2.0}


class TestArguments:
    """Mistakes a caller can make, refused at construction."""

    def test_a_string_of_keys_is_refused(self) -> None:
        """keys="power" would otherwise publish the keys "p", "o", ..."""
        with pytest.raises(TypeError, match="string"):
            SocketReporter("127.0.0.1", 0, keys="power")

    @needs_zmq
    def test_a_string_of_keys_is_refused_by_zmq_reporter(self) -> None:
        """The same check, shared."""
        with pytest.raises(TypeError, match="string"):
            ZmqReporter("127.0.0.1", 0, keys="power")

    @needs_zmq
    def test_a_str_topic_is_refused_by_zmq_reporter(self) -> None:
        """Otherwise every step fails to send, counted only in errors."""
        with pytest.raises(TypeError, match="bytes"):
            ZmqReporter("127.0.0.1", 0, topic="twin")

    @needs_zmq
    def test_a_str_topic_is_refused_by_zmq_source(self) -> None:
        """With a message naming the expected type."""
        with pytest.raises(TypeError, match="bytes"):
            ZmqSource("127.0.0.1", 1, topic="twin")

    def test_keys_may_be_any_sequence(self) -> None:
        """A tuple serves as well as a list."""
        with SocketReporter("127.0.0.1", 0, keys=("power",)) as reporter:
            consumer = attach(reporter)[0]
            with consumer:
                reporter.report({"power": 1.0, "flux": 2.0})
                assert receive(consumer, 1)[0]["data"] == {"power": 1.0}


class TestAfterClose:
    """A reporter closed by the runner may still be handed a step."""

    def test_socket_reporter_discards_it(self) -> None:
        """Nothing is raised; there is no consumer to send to."""
        reporter = SocketReporter("127.0.0.1", 0)
        reporter.close()
        reporter.report({"x": 1.0})
        assert reporter.clients == 0

    @needs_zmq
    def test_zmq_reporter_counts_it_as_an_error(self) -> None:
        """Nothing is raised; the failed send is counted."""
        reporter = ZmqReporter("127.0.0.1", 0)
        reporter.close()
        reporter.report({"x": 1.0})
        assert reporter.errors == 1


class TestPublicNames:
    """What callers import."""

    def test_stale_sample_error_is_exported(self) -> None:
        """Callers catch it, so it belongs in __all__."""
        assert "StaleSampleError" in sources_module.__all__

    def test_sources_and_reporters_agree_on_the_envelope_version(self) -> None:
        """Defined in both modules so each stays self-contained."""
        assert sources_module.ENVELOPE_VERSION == reporters_module.ENVELOPE_VERSION


class TestSocketRoundTrip:
    """SocketReporter to SocketSource, for values a twin publishes."""

    @staticmethod
    def _round_trip(state):
        """Send *state* through a reporter and return what a source reads."""
        reporter = SocketReporter("127.0.0.1", 0)
        source = SocketSource(*reporter.endpoint, timeout=WAIT)
        try:
            wait_for(lambda: reporter.clients == 1)
            reporter.report(state)
            return source.read()
        finally:
            reporter.close()
            source.close()

    def test_a_large_array_arrives_intact(self) -> None:
        """Half a million values span many recv() calls; it arrives as an array."""
        field = np.random.default_rng(0).random(500_000)
        received = self._round_trip({"field": field})["field"]
        assert isinstance(received, np.ndarray)
        np.testing.assert_array_equal(received, field)

    def test_non_ascii_keys_and_strings_arrive_intact(self) -> None:
        """Keys and strings are UTF-8 on the wire."""
        state = {"Δt": 0.5, "mode": "réacteur", "µ": [1.0]}
        received = self._round_trip(state)
        assert received["Δt"] == 0.5 and received["mode"] == "réacteur"
        np.testing.assert_array_equal(received["µ"], [1.0])


# --- ZeroMQ -----------------------------------------------------------------


def synced(send, recv, timeout_error) -> None:
    """Wait out ZeroMQ's slow-joiner window, then empty the queue.

    A PUB socket drops messages until a subscriber's subscription reaches
    it, which takes an unknown few milliseconds after connecting.  Sending
    until one message arrives proves the path is open; reading until a
    timeout discards any extra sync messages still in flight.
    """
    deadline = time.monotonic() + WAIT
    while True:
        send()
        try:
            recv()
            break
        except timeout_error:
            if time.monotonic() > deadline:
                raise AssertionError(f"no subscription within {WAIT} s") from None
    while True:
        try:
            recv()
        except timeout_error:
            return


def port_of(endpoint: str) -> int:
    """The port of a ``tcp://host:port`` endpoint."""
    return int(endpoint.rsplit(":", 1)[1])


def raw_socket(kind, endpoint: str, *, bind: bool, topic: bytes = b""):
    """A plain ZeroMQ socket standing in for an outside program."""
    sock = zmq.Context.instance().socket(kind)
    sock.setsockopt(zmq.LINGER, 0)
    if kind == zmq.SUB:
        sock.setsockopt(zmq.RCVTIMEO, round(ZMQ_TIMEOUT * 1000))
        sock.setsockopt(zmq.SUBSCRIBE, topic)
    if bind:
        sock.bind(endpoint)
    else:
        sock.connect(endpoint)
    return sock


@pytest.fixture(name="pub")
def pub_fixture():
    """An outside sender on a PUB socket."""
    sock = raw_socket(zmq.PUB, "tcp://127.0.0.1:0", bind=True)
    yield sock
    sock.close()


def zmq_source(pub, topic: bytes | None = None, **kwargs) -> ZmqSource:
    """A ZmqSource subscribed to *pub*, past the slow-joiner window."""
    kwargs.setdefault("timeout", ZMQ_TIMEOUT)
    endpoint = pub.getsockopt_string(zmq.LAST_ENDPOINT)
    source = ZmqSource("127.0.0.1", port_of(endpoint), topic=topic, **kwargs)
    frames = [envelope({"sync": True})] if topic is None else [
        topic, envelope({"sync": True})]
    synced(lambda: pub.send_multipart(frames), source.read, TimeoutError)
    return source


def synced_subscriber(reporter, topic: bytes = b""):
    """An outside consumer on *reporter*, past the slow-joiner window."""
    sub = raw_socket(zmq.SUB, reporter.endpoint, bind=False, topic=topic)
    synced(lambda: reporter.report({"sync": True}), sub.recv_multipart, zmq.Again)
    return sub


@needs_zmq
class TestZmqSource:
    """Receiving from an outside sender."""

    def test_a_single_frame_message_is_read(self, pub) -> None:
        """The simplest sender: one frame, no topic."""
        with zmq_source(pub) as source:
            pub.send(envelope({"x": 1.0}))
            assert source.read() == {"x": 1.0}

    def test_without_a_topic_any_topic_is_read(self, pub) -> None:
        """topic=None accepts two-frame messages whatever their topic."""
        with zmq_source(pub) as source:
            pub.send_multipart([b"anything", envelope({"x": 1.0})])
            assert source.read() == {"x": 1.0}

    def test_a_topic_is_matched_exactly(self, pub) -> None:
        """A topic sharing the prefix, and untopiced messages, are skipped."""
        with zmq_source(pub, topic=b"twin") as source:
            pub.send_multipart([b"twin_debug", envelope({"x": 0.0})])
            pub.send(envelope({"x": 0.5}))
            pub.send_multipart([b"twin", envelope({"x": 1.0})])
            assert source.read() == {"x": 1.0}
            assert source.poll() is None

    def test_an_empty_topic_is_matched_exactly_too(self, pub) -> None:
        """topic=b"" is not topic=None: only [b"", payload] is accepted.

        The b"" subscription delivers every message, so the source itself
        must skip single frames and other topics.
        """
        with zmq_source(pub, topic=b"") as source:
            pub.send(envelope({"x": 0.0}))
            pub.send_multipart([b"twin", envelope({"x": 0.5})])
            pub.send_multipart([b"", envelope({"x": 1.0})])
            assert source.read() == {"x": 1.0}
            assert source.poll() is None

    def test_three_frames_are_rejected(self, pub) -> None:
        """A message is one or two frames."""
        with zmq_source(pub) as source:
            pub.send_multipart([b"a", b"b", envelope({"x": 1.0})])
            with pytest.raises(ValueError, match="one or two frames"):
                source.read()

    @pytest.mark.parametrize(
        "payload, match",
        [
            (msgpack.packb([1, 2, 3]), "MessagePack map"),
            (msgpack.packb({"timestamp_ns": 1, "data": {}}), "envelope version"),
            (msgpack.packb({"v": 1, "data": {}}), "timestamp_ns"),
            (msgpack.packb({"v": 1, "timestamp_ns": 1, "data": [1]}), "'data'"),
            (b"\xc1", None),
        ],
        ids=["not-a-map", "no-version", "no-timestamp", "data-not-a-map", "invalid"],
    )
    def test_a_malformed_message_is_a_value_error(self, pub, payload, match) -> None:
        """The checks SocketSource tests in full, and invalid MessagePack."""
        with zmq_source(pub) as source:
            pub.send(payload)
            with pytest.raises(ValueError, match=match):
                source.read()

    def test_a_list_of_numbers_becomes_an_array(self, pub) -> None:
        """The conversion SocketSource tests in full applies here too."""
        with zmq_source(pub) as source:
            pub.send(envelope({"x": [1.0, 2.0]}))
            received = source.read()["x"]
        assert isinstance(received, np.ndarray)

    def test_arrays_false_keeps_lists(self, pub) -> None:
        """The option applies here too."""
        with zmq_source(pub, arrays=False) as source:
            pub.send(envelope({"x": [1.0, 2.0]}))
            assert source.read()["x"] == [1.0, 2.0]

    def test_a_stale_sample_is_rejected(self, pub) -> None:
        """Ten seconds old against a one-second limit."""
        with zmq_source(pub, max_age=1.0) as source:
            old = time.time_ns() - 10 * 10**9
            pub.send(envelope({"x": 1.0}, timestamp_ns=old))
            with pytest.raises(StaleSampleError, match="s old"):
                source.read()

    def test_silence_past_the_timeout_raises(self, pub) -> None:
        """The built-in TimeoutError, not zmq.Again."""
        with zmq_source(pub) as source:
            with pytest.raises(TimeoutError, match="Timed out"):
                source.read()

    def test_poll_returns_none_when_nothing_has_arrived(self, pub) -> None:
        """The contract Source.poll states for a live source."""
        with zmq_source(pub) as source:
            assert source.poll() is None

    def test_poll_returns_a_message_once_it_has_arrived(self, pub) -> None:
        """With the same checks as read."""
        with zmq_source(pub, max_age=1.0) as source:
            pub.send(envelope({"x": 1.0}))
            assert poll_until(source) == {"x": 1.0}
            assert source.poll() is None

    @pytest.mark.parametrize(
        "kwargs", [{"timeout": 0.0}, {"timeout": -1.0}, {"max_age": 0.0}]
    )
    def test_non_positive_limits_are_rejected(self, kwargs) -> None:
        """Checked before any socket is made."""
        with pytest.raises(ValueError, match="must be > 0"):
            ZmqSource("127.0.0.1", 1, **kwargs)


@needs_zmq
class TestZmqReporter:
    """Sending to an outside consumer."""

    @pytest.fixture(name="reporter")
    def reporter_fixture(self):
        """A bound ZmqReporter on an OS-assigned port."""
        reporter = ZmqReporter("127.0.0.1", 0)
        yield reporter
        reporter.close()

    def test_port_zero_binds_an_ephemeral_port(self, reporter) -> None:
        """The endpoint reports the port actually bound."""
        assert reporter.endpoint.startswith("tcp://127.0.0.1:")
        assert port_of(reporter.endpoint) > 0

    def test_each_step_is_two_frames_and_a_version_1_envelope(self, reporter) -> None:
        """Checked by hand, as an outside consumer would read it."""
        with synced_subscriber(reporter) as sub:
            seq = reporter.published
            before = time.time_ns()
            reporter.report({"power": 1.5})
            topic, payload = sub.recv_multipart()
        message = msgpack.unpackb(payload, raw=False)
        assert topic == b""
        assert set(message) == {"v", "seq", "timestamp_ns", "data"}
        assert message["v"] == 1
        assert message["seq"] == seq
        assert message["data"] == {"power": 1.5}
        assert before <= message["timestamp_ns"] <= time.time_ns()

    def test_the_topic_is_the_first_frame(self) -> None:
        """So subscribers can filter on it."""
        with ZmqReporter("127.0.0.1", 0, topic=b"twin") as reporter:
            with synced_subscriber(reporter, b"twin") as sub:
                reporter.report({"x": 1.0})
                topic, _ = sub.recv_multipart()
        assert topic == b"twin"

    def test_keys_select_what_is_published(self) -> None:
        """Absent keys are left out, not raised."""
        with ZmqReporter("127.0.0.1", 0, keys=["power", "absent"]) as reporter:
            with synced_subscriber(reporter) as sub:
                reporter.report({"power": 1.0, "flux": 2.0})
                message = msgpack.unpackb(sub.recv_multipart()[-1])
        assert message["data"] == {"power": 1.0}

    def test_numpy_values_are_sent_as_plain_values(self, reporter) -> None:
        """Arrays as nested lists, numpy scalars as Python scalars."""
        with synced_subscriber(reporter) as sub:
            reporter.report({"field": np.arange(4.0).reshape(2, 2), "n": np.int32(3)})
            message = msgpack.unpackb(sub.recv_multipart()[-1])
        assert message["data"] == {"field": [[0.0, 1.0], [2.0, 3.0]], "n": 3}

    def test_an_unencodable_step_raises(self, reporter) -> None:
        """Not counted as a send failure; the consumer sees a seq gap."""
        with synced_subscriber(reporter) as sub:
            seq = reporter.published
            with pytest.raises(TypeError, match="cannot encode"):
                reporter.report({"obj": object()})
            reporter.report({"x": 1.0})
            message = msgpack.unpackb(sub.recv_multipart()[-1])
        assert reporter.errors == 0
        assert message["seq"] == seq + 1

    def test_a_subscriber_that_stops_reading_does_not_block_report(self) -> None:
        """Past hwm, messages to it are dropped; report() returns promptly."""
        with ZmqReporter("127.0.0.1", 0, hwm=1) as reporter:
            with synced_subscriber(reporter) as sub:
                sub.setsockopt(zmq.RCVHWM, 1)
                blob = b"x" * 256 * 1024
                start = time.monotonic()
                for _ in range(500):  # ~128 MB, never read
                    reporter.report({"blob": blob})
                assert time.monotonic() - start < WAIT
        assert reporter.errors == 0  # dropping is not an error

    def test_published_counts_every_report(self, reporter) -> None:
        """Including with no subscribers, since it is not a delivery count."""
        for _ in range(3):
            reporter.report({"x": 1.0})
        assert reporter.published == 3

    def test_it_can_connect_to_a_bound_consumer(self) -> None:
        """bind=False reverses who listens."""
        with raw_socket(zmq.SUB, "tcp://127.0.0.1:0", bind=True) as sub:
            port = port_of(sub.getsockopt_string(zmq.LAST_ENDPOINT))
            with ZmqReporter("127.0.0.1", port, bind=False) as reporter:
                synced(lambda: reporter.report({"sync": True}),
                       sub.recv_multipart, zmq.Again)
                reporter.report({"x": 1.0})
                message = msgpack.unpackb(sub.recv_multipart()[-1])
        assert message["data"] == {"x": 1.0}

    @pytest.mark.parametrize(
        "kwargs, match",
        [({"hwm": 0}, "hwm"), ({"linger": -1.0}, "linger"), ({"warmup": -1.0}, "warmup")],
    )
    def test_invalid_options_are_rejected(self, kwargs, match) -> None:
        """Checked before any socket is made."""
        with pytest.raises(ValueError, match=match):
            ZmqReporter("127.0.0.1", 0, **kwargs)

    def test_close_is_idempotent(self, reporter) -> None:
        """A context manager plus an explicit close is a normal accident."""
        reporter.close()
        reporter.close()


@needs_zmq
@pytest.mark.parametrize("topic", [b"", b"twin"])
def test_zmq_source_reads_every_step_a_zmq_reporter_sends(topic) -> None:
    """Interoperability: optional, but the two are built to agree."""
    with ZmqReporter("127.0.0.1", 0, topic=topic) as reporter:
        with ZmqSource("127.0.0.1", port_of(reporter.endpoint),
                       topic=topic, timeout=ZMQ_TIMEOUT) as source:
            synced(lambda: reporter.report({"sync": True}), source.read, TimeoutError)
            for step in range(5):
                reporter.report({"step": step})
            assert [source.read()["step"] for _ in range(5)] == list(range(5))


# --- Integration: outside -> source -> twin -> reporter -> outside -----------


class Model(Component):  # pylint: disable=too-few-public-methods
    """A one-line twin: power from a rod position and a step size."""

    name = "model"
    requires = {"rod_TR", "dt"}
    provides = {"power"}

    def execute(self, ctx) -> None:
        """Compute power from the rod position and step size."""
        ctx["power"] = 1000.0 * ctx["rod_TR"] * ctx["dt"]


#: What an outside sender sends, one step per row.
ROWS = [{"rod_TR": 480.0 + step, "dt": 0.5} for step in range(5)]

#: What an outside consumer should receive for ROWS.
EXPECTED = [{**row, "power": 1000.0 * row["rod_TR"] * row["dt"]} for row in ROWS]

#: Keys the reporters publish, so the check does not depend on what else a
#: twin puts in its context.
PUBLISHED = ["rod_TR", "dt", "power"]


@contextmanager
def socket_input(rows):
    """A SocketSource whose outside sender has sent *rows* and hung up."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        source = SocketSource(*server.getsockname(), timeout=WAIT)
        try:
            peer, _ = server.accept()
            with peer:
                peer.sendall(b"".join(envelope(row) for row in rows))
            yield source
        finally:
            source.close()


@contextmanager
def zmq_input(rows):
    """A ZmqSource whose outside sender has published *rows*."""
    pub = raw_socket(zmq.PUB, "tcp://127.0.0.1:0", bind=True)
    try:
        with zmq_source(pub) as source:
            for row in rows:
                pub.send(envelope(row))
            yield source
    finally:
        pub.close()


@contextmanager
def socket_output():
    """A SocketReporter and a function reading what its consumer received."""
    reporter = SocketReporter("127.0.0.1", 0, keys=PUBLISHED)
    consumer = attach(reporter)[0]
    try:
        yield reporter, lambda count: [
            message["data"] for message in receive(consumer, count)
        ]
    finally:
        consumer.close()
        reporter.close()


@contextmanager
def zmq_output():
    """A ZmqReporter and a function reading what its subscriber received.

    linger keeps the steps queued at close long enough to be sent; the
    runner closes the reporter as soon as the last step is reported.
    """
    reporter = ZmqReporter("127.0.0.1", 0, keys=PUBLISHED, linger=1.0)
    sub = synced_subscriber(reporter)
    try:
        yield reporter, lambda count: [
            msgpack.unpackb(sub.recv_multipart()[-1])["data"]
            for _ in range(count)
        ]
    finally:
        sub.close()
        reporter.close()


INPUTS = [
    pytest.param(socket_input, id="socket-in"),
    pytest.param(zmq_input, id="zmq-in", marks=needs_zmq),
]
OUTPUTS = [
    pytest.param(socket_output, id="socket-out"),
    pytest.param(zmq_output, id="zmq-out", marks=needs_zmq),
]


class TestNetworkPipeline:
    """A twin driven over the network and reporting over the network."""

    @pytest.mark.parametrize("make_output", OUTPUTS)
    @pytest.mark.parametrize("make_input", INPUTS)
    def test_every_step_goes_through_the_twin(self, make_input, make_output) -> None:
        """Any source with any reporter: they are independent."""
        with make_input(ROWS) as source, make_output() as (reporter, received):
            taken = run(Twin().add(Model()), source, reporter, steps=len(ROWS))
            assert taken == len(ROWS)
            assert received(len(ROWS)) == EXPECTED

    def test_a_component_doing_numpy_arithmetic_gets_an_array(self) -> None:
        """With a list, flux * 2 would repeat the list instead of doubling it."""

        class Doubler(Component):  # pylint: disable=too-few-public-methods
            """Doubles a flux array."""

            name = "doubler"
            requires = {"flux"}
            provides = {"doubled"}

            def execute(self, ctx) -> None:
                """Double the flux."""
                ctx["doubled"] = ctx["flux"] * 2

        with socket_input([{"flux": [1.0, 2.0]}]) as source:
            history = []
            run(Twin().add(Doubler()), source,
                CallbackReporter(lambda state: history.append(dict(state))))
        np.testing.assert_array_equal(history[0]["doubled"], [2.0, 4.0])

    @needs_zmq
    def test_a_stalled_sender_ends_the_run_with_a_timeout(self) -> None:
        """The run does not hang, and the steps before the stall are kept."""
        with zmq_input(ROWS[:2]) as source, socket_output() as (reporter, received):
            with pytest.raises(TimeoutError):
                run(Twin().add(Model()), source, reporter, steps=3)
            assert received(2) == EXPECTED[:2]

    def test_an_unencodable_output_stops_the_run_but_not_the_others(
        self,
    ) -> None:
        """Reporters isolates the failure: the run raises, others get the step."""

        class Complexify(Component):  # pylint: disable=too-few-public-methods
            """Publishes a value the wire format cannot carry."""

            name = "complexify"
            requires = {"rod_TR"}
            provides = {"impedance"}

            def execute(self, ctx) -> None:
                """Publish a complex number."""
                ctx["impedance"] = complex(ctx["rod_TR"], 1.0)

        kept = []
        with socket_input(ROWS[:1]) as source:
            with pytest.raises(TypeError, match="cannot encode"):
                run(Twin().add(Complexify()), source, [
                    SocketReporter("127.0.0.1", 0),
                    CallbackReporter(lambda state: kept.append(dict(state))),
                ])
        assert kept[0]["impedance"] == complex(ROWS[0]["rod_TR"], 1.0)

    def test_the_sender_hanging_up_ends_the_run(self) -> None:
        """A socket stream is finite, so no step count is needed."""
        with socket_input(ROWS) as source, socket_output() as (reporter, received):
            assert run(Twin().add(Model()), source, reporter) == len(ROWS)
            assert received(len(ROWS)) == EXPECTED

    def test_a_bad_envelope_stops_the_run_and_keeps_the_steps_before_it(
        self,
    ) -> None:
        """The runner closes the reporter on the way out, so nothing is lost."""
        with socket.create_server(("127.0.0.1", 0)) as server:
            source = SocketSource(*server.getsockname(), timeout=WAIT)
            peer, _ = server.accept()
            with peer:
                peer.sendall(envelope(ROWS[0]) + envelope(ROWS[1])
                             + msgpack.packb({"v": 2}))
            with socket_output() as (reporter, received):
                with pytest.raises(ValueError, match="envelope version"):
                    run(Twin().add(Model()), source, reporter)
                assert received(2) == EXPECTED[:2]


# --- Joined with a live event source ------------------------------------------

#: Seconds allowed for a message to cross the loopback before it is polled.
ARRIVAL = 0.1


@contextmanager
def socket_events():
    """A SocketSource of events, and a function that sends rows to it."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        source = SocketSource(*server.getsockname(), timeout=WAIT)
        peer, _ = server.accept()
        try:
            with peer:
                yield source, lambda rows: peer.sendall(
                    b"".join(envelope(row) for row in rows))
        finally:
            source.close()


@contextmanager
def zmq_events():
    """A ZmqSource of events, and a function that sends rows to it."""
    pub = raw_socket(zmq.PUB, "tcp://127.0.0.1:0", bind=True)
    try:
        with zmq_source(pub) as source:
            yield source, lambda rows: [pub.send(envelope(row)) for row in rows]
    finally:
        pub.close()


def windows(*starts: float) -> ListSource:
    """Primary rows covering [start, start + 1) each."""
    return ListSource([{"time": start, "dt": 1.0} for start in starts])


EVENT_SOURCES = [
    pytest.param(socket_events, id="socket"),
    pytest.param(zmq_events, id="zmq", marks=needs_zmq),
]


@pytest.mark.parametrize("make_events", EVENT_SOURCES)
class TestJoinedWithALiveEventSource:
    """Why the network sources implement poll()."""

    def test_a_quiet_event_stream_does_not_stall_the_twin(self, make_events) -> None:
        """Each step is returned at once, with no events, despite a long timeout."""
        with make_events() as (events, _):
            joined = Joined(windows(0.0, 1.0, 2.0), events)
            start = time.monotonic()
            rows = [joined.read() for _ in range(3)]
            assert time.monotonic() - start < 0.5
            assert [row["events"] for row in rows] == [[], [], []]
            joined.close()

    def test_events_are_attached_to_the_step_they_fall_in(self, make_events) -> None:
        """An event stamped in [time, time + dt) joins that step."""
        with make_events() as (events, send):
            send([{"time": 0.5, "note": "a"}, {"time": 1.5, "note": "b"}])
            time.sleep(ARRIVAL)
            joined = Joined(windows(0.0, 1.0, 2.0), events)
            notes = [[e["note"] for e in joined.read()["events"]] for _ in range(3)]
            assert notes == [["a"], ["b"], []]
            joined.close()

    def test_close_collects_queued_events_without_blocking(self, make_events) -> None:
        """Events after the last step go to .unmatched, with a warning."""
        with make_events() as (events, send):
            send([{"time": 5.0, "note": "a"}, {"time": 6.0, "note": "b"}])
            time.sleep(ARRIVAL)
            joined = Joined(windows(0.0), events)
            assert joined.read()["events"] == []
            start = time.monotonic()
            with pytest.warns(UserWarning, match="2 event"):
                joined.close()
            assert time.monotonic() - start < 0.5
            assert [e["note"] for e in joined.unmatched] == ["a", "b"]
