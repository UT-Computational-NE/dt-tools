"""Tests for averaging a NETL recording down to a coarser NETL CSV."""

from datetime import date

import pytest

from dt_tools.io import NETLSource
from dt_tools.io.average_csv import (
    SITE_NAMES,
    _default_out,
    main,
    parse_date,
    parse_interval,
)

HEADER = "Timestamp,LinPower,Tran,Shim1,Shim2,Reg,FuelTemp1,Mode"


def _write_day(directory, day: date, *, seconds: int, step: float = 0.5):
    """A day's worth of rows at *step* seconds, power ramping by the row."""
    lines = [HEADER]
    count = int(seconds / step)
    for index in range(count):
        total = index * step
        hours, rest = divmod(total, 3600)
        minutes, secs = divmod(rest, 60)
        stamp = f"{day:%Y-%m-%d} {int(hours):02d}:{int(minutes):02d}:{secs:06.3f}"
        mode = "PULSE" if index == count - 1 else ""
        lines.append(f"{stamp},{float(index)},{100 + index},200,300,400,20.5,{mode}")
    path = directory / f"{day:%Y_%m_%d}.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestParsers:
    """The two argument parsers."""

    @pytest.mark.parametrize("text, seconds", [
        ("30m", 1800.0), ("1h", 3600.0), ("90s", 90.0), ("2d", 172800.0),
        ("3600", 3600.0), ("1.5h", 5400.0), (" 15 m ", 900.0),
    ])
    def test_intervals(self, text, seconds) -> None:
        """A number with an optional unit."""
        assert parse_interval(text) == pytest.approx(seconds)

    @pytest.mark.parametrize("text", ["", "abc", "30x", "-1h", "0m", "1h30m"])
    def test_bad_intervals_are_rejected(self, text) -> None:
        """Anything else says so."""
        with pytest.raises(ValueError):
            parse_interval(text)

    def test_dates_both_ways(self) -> None:
        """ISO or month/day/year."""
        assert parse_date("2026-01-09") == date(2026, 1, 9)
        assert parse_date("01/09/2026") == date(2026, 1, 9)

    def test_a_bad_date_is_rejected(self) -> None:
        """Day-first is ambiguous, so it is refused rather than guessed."""
        with pytest.raises(ValueError, match="YYYY-MM-DD or MM/DD/YYYY"):
            parse_date("09-01-2026")

    def test_the_default_name_says_what_the_file_holds(self) -> None:
        """Range and window, in the largest whole unit."""
        assert _default_out(date(2026, 1, 1), date(2026, 9, 19), 1800.0).name \
            == "netl_2026_01_01_2026_09_19_30m.csv"
        assert _default_out(date(2026, 1, 1), date(2026, 1, 1), 3600.0).name \
            == "netl_2026_01_01_2026_01_01_1h.csv"
        assert _default_out(date(2026, 1, 1), date(2026, 1, 1), 90.0).name \
            == "netl_2026_01_01_2026_01_01_90s.csv"


class TestMain:
    """The command, on local files."""

    def test_writes_windows_in_the_site_format(self, tmp_path) -> None:
        """Timestamped rows under the site's own column names."""
        _write_day(tmp_path, date(2026, 3, 1), seconds=60)
        out = tmp_path / "out.csv"
        rows = main(["--files", str(tmp_path / "2026_03_*.csv"),
                     "--start", "03/01/2026", "--interval", "20s",
                     "--out", str(out)])
        lines = out.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "Timestamp,LinPower,Tran,Shim1,Shim2,Reg,FuelTemp1,Mode"
        # 60 s of 0.5 s rows, the last row's dt reused: three 20 s windows.
        assert rows == 3
        first = lines[1].split(",")
        assert first[0] == "2026-03-01 00:00:00.000"
        # Rows 0..39 at 0.5 s each: power is the row index, so its mean is 19.5.
        assert float(first[1]) == pytest.approx(19.5)
        assert lines[2].split(",")[0] == "2026-03-01 00:00:20.000"

    def test_the_result_reads_back_through_the_netl_reader(self, tmp_path) -> None:
        """Which is the point of writing it in the site's format."""
        _write_day(tmp_path, date(2026, 3, 1), seconds=60)
        out = tmp_path / "out.csv"
        main(["--files", str(tmp_path / "2026_03_*.csv"), "--start", "2026-03-01",
              "--interval", "30s", "--out", str(out)])
        with NETLSource(str(out)) as source:
            back = list(source)
        assert back[0]["dt"] == pytest.approx(30.0)
        assert back[0]["TR"] == pytest.approx(100 + 29.5)
        assert back[-1]["Mode"] == "PULSE"

    def test_spread_adds_a_column_beside_each_mean(self, tmp_path) -> None:
        """Under the column name with _spread appended."""
        _write_day(tmp_path, date(2026, 3, 1), seconds=60)
        out = tmp_path / "out.csv"
        main(["--files", str(tmp_path / "*.csv"), "--start", "2026-03-01",
              "--interval", "1m", "--spread", "--out", str(out)])
        header = out.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert "LinPower_spread" in header and "Shim1_spread" in header
        assert "Mode_spread" not in header

    def test_the_default_output_name(self, tmp_path, monkeypatch) -> None:
        """Named after the range and the window, in the working directory."""
        _write_day(tmp_path, date(2026, 3, 1), seconds=30)
        monkeypatch.chdir(tmp_path)
        main(["--files", "*.csv", "--start", "2026-03-01", "--interval", "15s"])
        assert (tmp_path / "netl_2026_03_01_2026_03_01_15s.csv").exists()

    def test_end_before_start_is_refused(self, tmp_path) -> None:
        """argparse exits on it."""
        with pytest.raises(SystemExit):
            main(["--files", str(tmp_path / "*.csv"), "--start", "2026-03-02",
                  "--end", "2026-03-01"])

    def test_site_names_map_each_rod_to_itself(self) -> None:
        """So the reader's rename is undone."""
        assert SITE_NAMES == {"Tran": "Tran", "Shim1": "Shim1",
                              "Shim2": "Shim2", "Reg": "Reg"}
