"""Tests for a NETL run spread over several CSV files on disk.

Nothing here touches a network; the files are written into a tmp_path.  The
download side lives in test_netl_fetch.py.
"""

from datetime import date, timedelta

import pytest

from dt_tools import Component, Twin
from dt_tools.io import MemoryReporter, NETLSource, run

HEADER = "Timestamp,LinPower,Tran,Shim1,Shim2,Reg,FuelTemp1,Mode"

#: Rows per file, rather than a real day's 864,000.
ROWS_PER_FILE = 4


def _write_day(directory, day: date, rows: int = ROWS_PER_FILE):
    """Write one day's stand-in file, 10 Hz from midnight."""
    lines = [HEADER]
    for index in range(rows):
        stamp = f"{day:%Y-%m-%d} 00:00:{index // 10:02d}.{index % 10}00"
        lines.append(f"{stamp},{index * 1.5},480.0,300.0,301.0,200.0,18.0,")
    path = directory / f"{day:%Y_%m_%d}.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture(name="run_files")
def _run_files(tmp_path):
    """Three consecutive days, written out of order to test sorting."""
    first = date(2024, 11, 8)
    for offset in (2, 0, 1):
        _write_day(tmp_path, first + timedelta(days=offset))
    return tmp_path


class Model(Component):
    """A one-line twin driven by a rod position and a step size."""

    name = "model"
    requires = {"TR", "dt"}
    provides = {"power"}

    def execute(self, ctx) -> None:
        ctx["power"] = 1000.0 * ctx["TR"] * ctx["dt"]


class TestFileSelection:
    """Which files a source ends up reading, in which order."""

    def test_a_glob_is_sorted(self, run_files):
        """Glob matches are read in sorted order, not the filesystem's."""
        with NETLSource(str(run_files / "*.csv")) as source:
            assert [path.name for path in source.files] == [
                "2024_11_08.csv",
                "2024_11_09.csv",
                "2024_11_10.csv",
            ]

    def test_an_iterable_keeps_its_own_order(self, run_files):
        """An explicit list is read in the order given."""
        given = [run_files / "2024_11_10.csv", run_files / "2024_11_08.csv"]
        with NETLSource(given) as source:
            assert [path.name for path in source.files] == [
                "2024_11_10.csv",
                "2024_11_08.csv",
            ]

    def test_matching_nothing_is_an_error(self, tmp_path):
        """A pattern with no matches is a mistake worth reporting at once."""
        with pytest.raises(FileNotFoundError, match="No NETL CSV files"):
            NETLSource(str(tmp_path / "nothing_*.csv"))


class TestRowStream:
    """Reading the run a row at a time, as Source requires."""

    def test_reads_every_row_of_every_file(self, run_files):
        """The files are one continuous run, not three separate ones."""
        with NETLSource(str(run_files / "*.csv")) as source:
            rows = list(source)

        assert len(rows) == 3 * ROWS_PER_FILE

    def test_maps_the_site_column_names(self, run_files):
        """Tran, Shim1, Shim2 and Reg arrive under the twin's names."""
        with NETLSource(str(run_files / "*.csv")) as source:
            first = source.read()

        assert first["TR"] == 480.0
        assert first["S1"] == 300.0
        assert first["S2"] == 301.0
        assert first["RR"] == 200.0
        assert "Tran" not in first

    def test_publishes_a_derived_step_size(self, run_files):
        """dt is forward-differenced from the timestamp, at 10 Hz."""
        with NETLSource(str(run_files / "*.csv")) as source:
            rows = list(source)

        assert [row["dt"] for row in rows] == pytest.approx([0.1] * len(rows))

    def test_time_does_not_restart_at_each_file(self, run_files):
        """Elapsed seconds run from the first row of the first file, so the
        step across a file boundary stays sane rather than going negative."""
        with NETLSource(
            str(run_files / "*.csv"), key_map={}, only_mapped=False
        ) as source:
            rows = list(source)

        # Every dt is positive; a per-file epoch would make the boundary step
        # jump backwards by a day.
        assert all(row["dt"] > 0 for row in rows)

    def test_only_mapped_drops_the_rest(self, run_files):
        """only_mapped publishes the named columns and nothing else."""
        with NETLSource(
            str(run_files / "*.csv"),
            key_map={"LinPower": "measured_power"},
            only_mapped=True,
        ) as source:
            first = source.read()

        assert set(first) == {"TR", "S1", "S2", "RR", "measured_power", "dt"}

    def test_drives_a_twin_through_run(self, run_files):
        """The whole point of the Source contract: run() terminates."""
        twin = Twin()
        twin.add(Model())
        history = MemoryReporter()

        with NETLSource(
            str(run_files / "*.csv"),
            key_map={"TR": "TR"},
            only_mapped=True,
        ) as source:
            run(twin, source, history)

        assert len(history.history) == 3 * ROWS_PER_FILE
        assert history.history[0]["power"] == pytest.approx(1000.0 * 480.0 * 0.1)


class TestKeyMap:
    """The three ways a caller can name the columns.

    The empty map is the interesting one: it is the documented escape hatch,
    and merging it over the defaults would silently make it a no-op.
    """

    def test_none_takes_the_site_defaults(self, run_files):
        """No map at all renames the rods and nothing else."""
        with NETLSource(str(run_files / "*.csv")) as source:
            first = source.read()

        assert first["TR"] == 480.0
        assert "Tran" not in first
        # An unnamed column is published untouched.
        assert first["LinPower"] == 0.0

    def test_an_empty_map_keeps_the_site_names(self, run_files):
        """``{}`` means no renaming, which is what the docstring promises."""
        with NETLSource(str(run_files / "*.csv"), key_map={}) as source:
            first = source.read()

        assert first["Tran"] == 480.0
        assert first["Shim1"] == 300.0
        assert first["Shim2"] == 301.0
        assert first["Reg"] == 200.0
        assert not {"TR", "S1", "S2", "RR"} & set(first)

    def test_a_partial_map_still_gets_the_rod_names(self, run_files):
        """Naming one column must not cost the defaults."""
        with NETLSource(
            str(run_files / "*.csv"), key_map={"LinPower": "measured_power"}
        ) as source:
            first = source.read()

        assert first["measured_power"] == 0.0
        assert first["TR"] == 480.0
        assert "Tran" not in first

    def test_a_partial_map_can_override_a_default(self, run_files):
        """The caller's entry wins over the site default for that column."""
        with NETLSource(
            str(run_files / "*.csv"), key_map={"Tran": "rod_TR"}
        ) as source:
            first = source.read()

        assert first["rod_TR"] == 480.0
        assert "TR" not in first
        # The other three defaults survive.
        assert first["S1"] == 300.0

    def test_an_empty_map_with_only_mapped_publishes_no_columns(
        self, run_files
    ):
        """Nothing is named, so nothing but the derived step survives."""
        with NETLSource(
            str(run_files / "*.csv"), key_map={}, only_mapped=True
        ) as source:
            first = source.read()

        assert set(first) == {"dt"}


class TestFrame:
    """The whole run in one pandas frame."""

    def test_concatenates_every_file(self, run_files):
        """frame() is the bulk counterpart to iterating the source."""
        pd = pytest.importorskip("pandas")

        frame = NETLSource(str(run_files / "*.csv")).frame()

        assert isinstance(frame, pd.DataFrame)
        assert len(frame) == 3 * ROWS_PER_FILE
        assert "TR" in frame.columns and "Tran" not in frame.columns

    def test_time_is_elapsed_from_the_first_row(self, run_files):
        """Timestamp becomes seconds, measured across the whole run."""
        pytest.importorskip("pandas")

        frame = NETLSource(str(run_files / "*.csv")).frame()

        assert frame["Timestamp"].iloc[0] == pytest.approx(0.0)
        # The second file starts a day after the first.
        assert frame["Timestamp"].iloc[ROWS_PER_FILE] == pytest.approx(86400.0)

    def test_takes_pandas_kwargs(self, run_files):
        """read_csv options go to frame(), which is the one that reads.

        They used to be forwarded to CsvSource.__init__, which rejects them.
        """
        pytest.importorskip("pandas")

        frame = NETLSource(str(run_files / "*.csv")).frame(
            usecols=["Timestamp", "LinPower"]
        )

        assert list(frame.columns) == ["Timestamp", "LinPower"]

    def test_the_constructor_does_not_take_them(self, run_files):
        """Passing a pandas option to the source is a mistake, and says so."""
        with pytest.raises(TypeError):
            NETLSource(str(run_files / "*.csv"), usecols=["Timestamp"])
