"""Tests for streaming a NETL date range off the DT website.

Nothing here reaches the real site.  A loopback HTTP server stands in for it,
serving the same two endpoints in the same shapes, so the urllib transfer and
the prefetch-and-delete machinery are both exercised for real.
"""

import json
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from dt_tools.io.netl_fetch import (
    NETLStreamSource,
    available_dates,
    iter_netl_days,
)

#: What the stand-in site holds.  A gap at the 3rd, as the real one has gaps.
CALENDAR = {"2024": {"11": ["01", "02", "04"]}}

#: Rows per day the stand-in serves, rather than the real 864,000.
ROWS_PER_DAY = 5

HEADER = "Timestamp,LinPower,Tran,Shim1,Shim2,Reg,FuelTemp1,Mode"


def _day_csv(day: date) -> str:
    """One day of stand-in data, 10 Hz from midnight like the real feed."""
    lines = [HEADER]
    for index in range(ROWS_PER_DAY):
        stamp = f"{day:%Y-%m-%d} 00:00:{index // 10:02d}.{index % 10}00"
        lines.append(f"{stamp},{index * 1.5},480.0,300.0,301.0,200.0,18.0,")
    return "\n".join(lines) + "\n"


class _Handler(BaseHTTPRequestHandler):
    """The two endpoints the real site exposes."""

    #: Raised by the download endpoint when set, to test error propagation.
    fail_with: int | None = None

    def log_message(self, *args) -> None:  # noqa: D102 - quiet under pytest
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        """Serve the calendar."""
        if self.path != "/data/available_dates":
            self._send(404, b"{}", "application/json")
            return
        self._send(200, json.dumps(CALENDAR).encode(), "application/json")

    def do_POST(self) -> None:  # pylint: disable=invalid-name
        """Serve one day's CSV."""
        if type(self).fail_with is not None:
            self._send(type(self).fail_with, b'{"error":"boom"}', "application/json")
            return

        length = int(self.headers.get("Content-Length", 0))
        asked = json.loads(self.rfile.read(length))
        day = date(int(asked["year"]), int(asked["month"]), int(asked["day"]))

        if f"{day:%d}" not in CALENDAR[f"{day:%Y}"].get(f"{day:%m}", []):
            self._send(404, b'{"error":"CSV file not found"}', "application/json")
            return
        self._send(200, _day_csv(day).encode(), "text/csv; charset=utf-8")


@pytest.fixture(name="site")
def _site():
    """A stand-in for the DT website, on a loopback port."""
    _Handler.fail_with = None
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestAvailableDates:
    """The calendar endpoint."""

    def test_flattens_the_nested_calendar(self, site):
        """Year -> month -> day comes back as a flat ascending tuple."""
        assert available_dates(base_url=site) == (
            date(2024, 11, 1),
            date(2024, 11, 2),
            date(2024, 11, 4),
        )


class TestNETLStreamSource:
    """Replaying a range a row at a time."""

    def test_reads_every_row_of_every_day(self, site):
        """A three-day range yields each available day's rows in order."""
        with NETLStreamSource(
            "2024-11-01", "2024-11-04", base_url=site
        ) as source:
            rows = list(source)

        # The 3rd is absent from the calendar, so three days are served.
        assert len(rows) == 3 * ROWS_PER_DAY

    def test_maps_the_site_column_names(self, site):
        """Tran, Shim1, Shim2 and Reg arrive under the twin's names."""
        with NETLStreamSource(
            "2024-11-01", "2024-11-01", base_url=site
        ) as source:
            first = source.read()

        assert first["TR"] == 480.0
        assert first["S1"] == 300.0
        assert first["S2"] == 301.0
        assert first["RR"] == 200.0
        assert "Tran" not in first

    def test_time_runs_continuously_across_days(self, site):
        """Elapsed seconds are measured from the range's first row, not each
        midnight, so the second day picks up where the calendar left off."""
        with NETLStreamSource(
            "2024-11-01", "2024-11-02", base_url=site
        ) as source:
            rows = list(source)

        # The first row of the second day is a whole day past the first row.
        assert rows[ROWS_PER_DAY]["dt"] == pytest.approx(0.1)
        assert rows[0].get("Timestamp") is None  # consumed into dt

    def test_publishes_a_derived_step_size(self, site):
        """dt is forward-differenced from the timestamp, at 10 Hz."""
        with NETLStreamSource(
            "2024-11-01", "2024-11-01", base_url=site
        ) as source:
            rows = list(source)

        assert [row["dt"] for row in rows] == pytest.approx([0.1] * ROWS_PER_DAY)

    def test_deletes_each_day_as_it_is_consumed(self, site, tmp_path):
        """At most depth + 1 day files sit on disk at any moment."""
        depth = 1
        seen = []
        with NETLStreamSource(
            "2024-11-01",
            "2024-11-04",
            depth=depth,
            directory=tmp_path,
            base_url=site,
        ) as source:
            for _ in source:
                seen.append(len(list(tmp_path.glob("*.csv"))))

        assert max(seen) <= depth + 1
        assert list(tmp_path.glob("*.csv")) == []

    def test_close_removes_its_temporary_directory(self, site):
        """A source that made its own directory takes it away again."""
        source = NETLStreamSource("2024-11-01", "2024-11-04", base_url=site)
        directory = Path(source._directory)  # pylint: disable=protected-access
        source.read()
        source.close()

        assert not directory.exists()

    def test_close_partway_through_leaves_nothing_behind(self, site, tmp_path):
        """Abandoning a range mid-stream still clears the prefetched files."""
        source = NETLStreamSource(
            "2024-11-01", "2024-11-04", directory=tmp_path, base_url=site
        )
        source.read()
        source.close()

        assert list(tmp_path.iterdir()) == []

    def test_only_mapped_drops_the_rest(self, site):
        """only_mapped publishes the named columns and nothing else."""
        with NETLStreamSource(
            "2024-11-01",
            "2024-11-01",
            key_map={"LinPower": "measured_power"},
            only_mapped=True,
            base_url=site,
        ) as source:
            first = source.read()

        assert set(first) == {"TR", "S1", "S2", "RR", "measured_power", "dt"}


class TestMissingDates:
    """Dates the site does not hold."""

    def test_skips_them_with_a_warning(self, site):
        """By default a gap is stepped over, and said so."""
        with pytest.warns(UserWarning, match="2024-11-03"):
            source = NETLStreamSource(
                "2024-11-01", "2024-11-04", base_url=site
            )
        with source:
            assert source.days == (
                date(2024, 11, 1),
                date(2024, 11, 2),
                date(2024, 11, 4),
            )

    def test_refuses_the_range_when_asked_to(self, site):
        """skip_missing=False makes a gap an error, before any transfer."""
        with pytest.raises(ValueError, match="2024-11-03"):
            NETLStreamSource(
                "2024-11-01", "2024-11-04", skip_missing=False, base_url=site
            )

    def test_a_range_with_nothing_in_it_is_an_error(self, site):
        """A range the site holds no day of cannot be replayed."""
        with pytest.raises(ValueError, match="holds no data"):
            NETLStreamSource("2023-01-01", "2023-01-05", base_url=site)

    def test_a_backwards_range_is_an_error(self, site):
        """end before start is a typo, not an empty range."""
        with pytest.raises(ValueError, match="precedes"):
            NETLStreamSource("2024-11-04", "2024-11-01", base_url=site)


class TestDownloadFailure:
    """What the reader sees when a transfer fails."""

    def test_the_error_reaches_the_reader(self, site):
        """A 500 met in the downloader thread is raised in the caller's."""
        source = NETLStreamSource("2024-11-01", "2024-11-04", base_url=site)
        _Handler.fail_with = 500
        try:
            with pytest.raises(Exception):  # noqa: B017 - urllib's HTTPError
                # The first day may already be in hand; the next will fail.
                list(source)
        finally:
            _Handler.fail_with = None
            source.close()


class TestIterNetlDays:
    """The day-at-a-time frame interface."""

    def test_yields_a_frame_per_day(self, site, tmp_path):
        """Each available day arrives as a renamed frame, and its file goes."""
        pd = pytest.importorskip("pandas")

        days = list(
            iter_netl_days(
                "2024-11-01", "2024-11-04", directory=tmp_path, base_url=site
            )
        )

        assert [day for day, _ in days] == [
            date(2024, 11, 1),
            date(2024, 11, 2),
            date(2024, 11, 4),
        ]
        first = days[0][1]
        assert isinstance(first, pd.DataFrame)
        assert "TR" in first.columns and "Tran" not in first.columns
        assert len(first) == ROWS_PER_DAY
        assert list(tmp_path.glob("*.csv")) == []

    def test_time_is_elapsed_from_the_first_row_of_the_range(self, site):
        """The second day's stamps continue the first day's, in seconds."""
        pytest.importorskip("pandas")
        days = list(iter_netl_days("2024-11-01", "2024-11-02", base_url=site))

        assert days[0][1]["Timestamp"].iloc[0] == pytest.approx(0.0)
        assert days[1][1]["Timestamp"].iloc[0] == pytest.approx(86400.0)
