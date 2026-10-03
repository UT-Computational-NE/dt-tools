"""Tests for ChainedCsvSource: a run split across CSV files, read as one."""

from pathlib import Path

import pytest

from dt_tools.io import ChainedCsvSource


def _write(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


@pytest.fixture(name="two_days")
def _two_days(tmp_path):
    """Two files of a plant that names its own columns, 10 Hz stamps."""
    header = "when,rod,flux"
    _write(tmp_path / "b.csv", header, [
        "2026-03-18 00:00:00.000,12.0,2.0",
        "2026-03-18 00:00:00.100,13.0,2.1",
    ])
    _write(tmp_path / "a.csv", header, [
        "2026-03-17 23:59:59.800,10.0,1.0",
        "2026-03-17 23:59:59.900,11.0,1.1",
    ])
    return tmp_path


def test_the_files_read_as_one_run_in_glob_order(two_days):
    """A glob is sorted, and every row of every file comes through."""
    with ChainedCsvSource(str(two_days / "*.csv"), time_column="when") as src:
        rows = list(src)
    assert [row["rod"] for row in rows] == [10.0, 11.0, 12.0, 13.0]
    assert [path.name for path in src.files] == ["a.csv", "b.csv"]


def test_the_columns_are_mapped_at_construction(two_days):
    """The plant's names become the twin's; unmapped columns keep theirs."""
    with ChainedCsvSource(str(two_days / "*.csv"), time_column="when",
                          key_map={"rod": "rod_TR"}) as src:
        row = src.read()
    assert row["rod_TR"] == 10.0 and row["flux"] == 1.0
    assert "rod" not in row and "when" not in row


def test_only_mapped_drops_the_rest(two_days):
    """Only the columns the map names, and the step size, are published."""
    with ChainedCsvSource(str(two_days / "*.csv"), time_column="when",
                          key_map={"rod": "rod_TR"}, only_mapped=True) as src:
        row = src.read()
    assert set(row) == {"rod_TR", "dt"}


def test_time_runs_on_across_the_file_boundary(two_days):
    """A stamp in the next file continues the run, it does not restart it,
    and a tenth of a second stays a tenth of a second at 10 Hz."""
    with ChainedCsvSource(str(two_days / "*.csv"), time_column="when",
                          time_key="time") as src:
        rows = list(src)
    assert [row["dt"] for row in rows] == pytest.approx([0.1] * 4, abs=1e-12)
    times = [row["time"] for row in rows]
    assert times[2] - times[1] == pytest.approx(0.1, abs=1e-6)


def test_a_time_column_in_seconds_works_the_same(tmp_path):
    """A column of seconds, rather than stamps, is differenced as is."""
    _write(tmp_path / "run.csv", "t,power", ["100.0,1.0", "100.5,2.0", "101.5,3.0"])
    with ChainedCsvSource(tmp_path / "run.csv", time_column="t",
                          time_key="time") as src:
        rows = list(src)
    assert [row["dt"] for row in rows] == pytest.approx([0.5, 1.0, 1.0])
    assert [row["time"] for row in rows] == pytest.approx([100.0, 100.5, 101.5])


def test_stamps_and_seconds_do_not_mix(tmp_path):
    """One file in stamps and the next in seconds is not one run."""
    _write(tmp_path / "a.csv", "t,x", ["2026-03-17 00:00:00,1", "2026-03-17 00:00:01,2"])
    _write(tmp_path / "b.csv", "t,x", ["5.0,3", "6.0,4"])
    with ChainedCsvSource(str(tmp_path / "*.csv"), time_column="t") as src:
        with pytest.raises(ValueError, match="mixes stamps and seconds"):
            list(src)


def test_matching_nothing_is_an_error(tmp_path):
    """No files is a mistake in the pattern, not an empty run."""
    with pytest.raises(FileNotFoundError, match="No CSV files"):
        ChainedCsvSource(str(tmp_path / "*.csv"), time_column="t")


def test_a_subclass_can_supply_and_release_its_own_files(two_days):
    """files=None, with the files handed over one at a time and released
    once read -- how a downloader streams a range it fetches as it goes."""
    released = []

    class Streamed(ChainedCsvSource):
        """Hands over two files, and records each once it is read."""

        def __init__(self) -> None:
            super().__init__(None, time_column="when")
            self._queue = [two_days / "a.csv", two_days / "b.csv"]

        def _next_file(self):
            return self._queue.pop(0) if self._queue else None

        def _release(self, path):
            released.append(path.name)

    with Streamed() as src:
        rows = list(src)
    assert len(rows) == 4 and not src.files
    assert released == ["a.csv", "b.csv"]


def test_the_settings_are_read_only(two_days):
    """What the source was built with is reported, not reassigned."""
    src = ChainedCsvSource(str(two_days / "*.csv"), time_column="when",
                           key_map={"rod": "rod_TR"}, dt_key="step")
    src.close()
    assert (src.time_column, src.dt_key) == ("when", "step")
    assert src.key_map == {"rod": "rod_TR"}
    with pytest.raises(AttributeError):
        src.dt_key = "dt"
