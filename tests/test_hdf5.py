"""Tests for the HDF5 archive.

Every assertion reopens the file with h5py rather than trusting the writer's
own bookkeeping, so the layout is checked as a reader would see it.
"""

import numpy as np
import pytest

import dt_tools
from dt_tools import Component, Twin
from dt_tools.io import CsvSource, Reporters, run

h5py = pytest.importorskip("h5py", reason="the hdf5 extra is not installed")

# The archive is optional by design, so the import has to follow the skip
# guard rather than sit at the top: without the hdf5 extra this module is
# skipped, and a top-level import would fail collection instead.
# pylint: disable=wrong-import-position,import-error
from dt_tools.io.hdf5 import (  # noqa: E402
    Hdf5Reporter,
    read_series,
    step_group_name,
)


class Spectral(Component):
    """Publishes a scalar and an array, reusing one buffer on purpose."""

    name = "spectral"
    requires = {"rod_TR", "dt"}
    provides = {"power", "flux"}

    def __init__(self) -> None:
        self.buffer = np.zeros(3)

    def execute(self, ctx) -> None:
        ctx["power"] = 1000.0 * ctx["rod_TR"] * ctx["dt"]
        self.buffer[:] = ctx["rod_TR"]
        ctx["flux"] = self.buffer


PLANT_CSV = """t,TR
0.0,480.0
0.5,481.0
1.0,482.0
2.0,483.0
"""


@pytest.fixture(name="archive")
def archive_fixture(tmp_path):
    """A four-step archive written from a recorded run."""
    csv_path = tmp_path / "plant.csv"
    csv_path.write_text(PLANT_CSV, encoding="utf-8")
    out = tmp_path / "run.h5"
    source = CsvSource(csv_path, key_map={"TR": "rod_TR"}, time_column="t")
    with Hdf5Reporter(out) as reporter:
        run(Twin().add(Spectral()), source, reporter, close=False)
    return out


class TestGroupNaming:
    """STATE_0001 upward, counting from one."""

    @pytest.mark.parametrize(
        "step,expected",
        [(1, "STATE_0001"), (42, "STATE_0042"), (9999, "STATE_9999"),
         (10000, "STATE_10000")],
    )
    def test_names(self, step, expected) -> None:
        """Four digits, widening past 9999 rather than wrapping."""
        assert step_group_name(step) == expected

    def test_the_first_step_is_one(self) -> None:
        """Not zero, as specified."""
        assert step_group_name(1).endswith("0001")

    @pytest.mark.parametrize("step", [0, -1])
    def test_zero_and_below_are_rejected(self, step) -> None:
        """There is no step zero."""
        with pytest.raises(ValueError, match="numbered from 1"):
            step_group_name(step)

    def test_lexical_order_matches_step_order(self) -> None:
        """h5py lists groups lexically, so the padding has to hold."""
        names = [step_group_name(n) for n in range(1, 21)]
        assert sorted(names) == names


class TestLayout:
    """One group per step, context keys inside."""

    def test_one_group_per_step(self, archive) -> None:
        """Named in order, counting from one."""
        with h5py.File(archive, "r") as handle:
            assert sorted(handle) == [
                "STATE_0001", "STATE_0002", "STATE_0003", "STATE_0004"
            ]

    def test_the_context_is_inside_the_group(self, archive) -> None:
        """As key/value datasets."""
        with h5py.File(archive, "r") as handle:
            group = handle["STATE_0001"]
            assert set(group) == {"rod_TR", "dt", "power", "flux"}

    def test_shapes_and_dtypes_survive(self, archive) -> None:
        """A scalar stays a scalar and an array keeps its shape."""
        with h5py.File(archive, "r") as handle:
            group = handle["STATE_0001"]
            assert group["power"].shape == ()
            assert group["flux"].shape == (3,)
            assert group["flux"].dtype == np.float64

    def test_values_are_right(self, archive) -> None:
        """The first step: 1000 * 480 * 0.5."""
        with h5py.File(archive, "r") as handle:
            assert handle["STATE_0001/power"][()] == pytest.approx(240000.0)
            assert handle["STATE_0001/dt"][()] == pytest.approx(0.5)

    def test_root_attributes_record_provenance(self, archive) -> None:
        """Enough to know what wrote the file and how much is in it."""
        with h5py.File(archive, "r") as handle:
            assert handle.attrs["format"] == "dt_tools/hdf5-state-groups"
            assert handle.attrs["steps"] == 4
            assert handle.attrs["dt_tools_version"] == dt_tools.__version__
            assert "T" in handle.attrs["created"]  # ISO 8601

    def test_a_reused_buffer_is_not_aliased(self, archive) -> None:
        """The hazard this copies to avoid.

        Spectral writes into one array every step and publishes the same
        object. Without a copy the whole archive would read as the last step.
        """
        with h5py.File(archive, "r") as handle:
            first = handle["STATE_0001/flux"][()]
            last = handle["STATE_0004/flux"][()]
        assert first == pytest.approx([480.0, 480.0, 480.0])
        assert last == pytest.approx([483.0, 483.0, 483.0])

    def test_a_partial_run_is_readable(self, tmp_path) -> None:
        """Written incrementally, so an interrupted run is not lost."""
        out = tmp_path / "partial.h5"
        reporter = Hdf5Reporter(out, flush_every=1)
        reporter.report({"power": 1.0})
        reporter.report({"power": 2.0})
        # Deliberately not closed: simulate a crash.
        with h5py.File(out, "r") as handle:
            assert sorted(handle) == ["STATE_0001", "STATE_0002"]
        reporter.close()

    def test_a_key_may_change_shape_between_steps(self, tmp_path) -> None:
        """A group-per-step layout has no fixed dataset to disagree with."""
        out = tmp_path / "ragged.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"flux": np.zeros(2)})
            reporter.report({"flux": np.zeros(5)})
        with h5py.File(out, "r") as handle:
            assert handle["STATE_0001/flux"].shape == (2,)
            assert handle["STATE_0002/flux"].shape == (5,)


class TestSelectionAndOptions:
    """What gets recorded, and how."""

    def test_keys_restrict_what_is_written(self, tmp_path) -> None:
        """A context can be wide and most of it uninteresting."""
        out = tmp_path / "narrow.h5"
        with Hdf5Reporter(out, keys={"power"}) as reporter:
            reporter.report({"power": 1.0, "flux": np.zeros(3), "dt": 0.5})
        with h5py.File(out, "r") as handle:
            assert set(handle["STATE_0001"]) == {"power"}

    def test_compression_is_applied(self, tmp_path) -> None:
        """Worth it for arrays, and the reader does not need to know."""
        out = tmp_path / "gz.h5"
        with Hdf5Reporter(out, compression="gzip") as reporter:
            reporter.report({"flux": np.arange(100.0)})
        with h5py.File(out, "r") as handle:
            assert handle["STATE_0001/flux"].compression == "gzip"
            assert handle["STATE_0001/flux"][()] == pytest.approx(
                np.arange(100.0)
            )

    def test_steps_counts_what_was_written(self, tmp_path) -> None:
        """Available without reopening the file."""
        out = tmp_path / "count.h5"
        reporter = Hdf5Reporter(out)
        assert reporter.steps == 0
        reporter.report({"x": 1.0})
        assert reporter.steps == 1
        reporter.close()

    @pytest.mark.parametrize("flush_every", [0, 1, 10])
    def test_flush_policies_all_produce_the_same_file(
        self, tmp_path, flush_every
    ) -> None:
        """The policy trades crash exposure for speed, not correctness."""
        out = tmp_path / f"flush{flush_every}.h5"
        with Hdf5Reporter(out, flush_every=flush_every) as reporter:
            for step in range(5):
                reporter.report({"x": float(step)})
        assert read_series(out, "x") == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])

    def test_a_negative_flush_interval_is_rejected(self, tmp_path) -> None:
        """Zero means "only on close"; below that means nothing."""
        with pytest.raises(ValueError, match="flush_every must be >= 0"):
            Hdf5Reporter(tmp_path / "bad.h5", flush_every=-1)

    def test_repr_reports_the_state(self, tmp_path) -> None:
        """Path, step count, and whether it is still open."""
        reporter = Hdf5Reporter(tmp_path / "r.h5")
        reporter.report({"x": 1.0})
        assert "1 steps" in repr(reporter) and "open" in repr(reporter)
        reporter.close()
        assert "closed" in repr(reporter)


class TestRefusals:
    """What it will not silently do."""

    def test_a_non_numeric_value_is_refused(self, tmp_path) -> None:
        """Dropping part of a run quietly would be worse than failing."""
        out = tmp_path / "strings.h5"
        with Hdf5Reporter(out) as reporter:
            with pytest.raises(TypeError, match="only numeric values"):
                reporter.report({"mode": "STARTUP"})

    def test_the_message_names_the_key_and_the_way_out(
        self, tmp_path
    ) -> None:
        """So a wide context is fixable without guessing."""
        with Hdf5Reporter(tmp_path / "s.h5") as reporter:
            with pytest.raises(TypeError) as info:
                reporter.report({"mode": "STARTUP"})
        assert "'mode'" in str(info.value)
        assert "keys=" in str(info.value)

    def test_a_refused_value_leaves_the_archive_untouched(
        self, tmp_path
    ) -> None:
        """Every value is converted before the group is created.

        Otherwise a state whose fourth key is a string leaves a group
        holding the first three -- a step that looks complete and is not --
        and advances the counter past it.
        """
        out = tmp_path / "atomic.h5"
        reporter = Hdf5Reporter(out)
        with pytest.raises(TypeError):
            reporter.report({"a": 1.0, "mode": "STARTUP", "z": 2.0})
        assert reporter.steps == 0

        reporter.report({"a": 3.0, "z": 4.0})
        reporter.close()
        with h5py.File(out, "r") as handle:
            assert list(handle) == ["STATE_0001"]
            assert sorted(handle["STATE_0001"]) == ["a", "z"]

    def test_a_reused_buffer_is_safe_without_a_copy(self, tmp_path) -> None:
        """create_dataset writes through, so no copy of our own is needed.

        The copy this used to make was redundant, not protective -- verified
        by writing from one buffer that is mutated between steps.
        """
        out = tmp_path / "nocopy.h5"
        buffer = np.zeros(3)
        with Hdf5Reporter(out) as reporter:
            for step in range(3):
                buffer[:] = step
                reporter.report({"flux": buffer})
        stored = read_series(out, "flux")
        assert stored[0] == pytest.approx([0.0, 0.0, 0.0])
        assert stored[2] == pytest.approx([2.0, 2.0, 2.0])

    def test_a_value_numpy_cannot_shape_is_refused(self, tmp_path) -> None:
        """A ragged nested list has no array form, and says so by key."""
        with Hdf5Reporter(tmp_path / "ragged.h5") as reporter:
            with pytest.raises(TypeError, match="'mesh'"):
                reporter.report({"mesh": [[1.0, 2.0], [3.0]]})

    def test_selecting_keys_avoids_the_refusal(self, tmp_path) -> None:
        """The documented remedy has to work."""
        out = tmp_path / "mixed.h5"
        with Hdf5Reporter(out, keys={"power"}) as reporter:
            reporter.report({"power": 1.0, "mode": "STARTUP"})
        assert read_series(out, "power") == pytest.approx([1.0])

    def test_writing_after_close_is_refused(self, tmp_path) -> None:
        """Rather than reopening and truncating what was there."""
        reporter = Hdf5Reporter(tmp_path / "closed.h5")
        reporter.close()
        with pytest.raises(RuntimeError, match="is closed"):
            reporter.report({"x": 1.0})

    def test_close_is_idempotent(self, tmp_path) -> None:
        """A context manager plus an explicit close is a normal accident."""
        reporter = Hdf5Reporter(tmp_path / "twice.h5")
        reporter.close()
        reporter.close()


class TestNestedValues:
    """A value that is itself a set of named arrays."""

    def set_like(self):
        """A mapping of names to arrays, in a deliberate non-alphabetical order."""
        return {
            "XSTR": np.array([0.24, 0.83]),
            "XSS": np.array([[0.50, 0.03], [0.00, 1.10]]),
            "CHI": np.array([1.0, 0.0]),
        }

    def test_it_is_written_as_a_subgroup(self, tmp_path) -> None:
        """One dataset per entry, so the shapes survive."""
        out = tmp_path / "nested.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"xsset": self.set_like(), "power": 1.0})
        with h5py.File(out, "r") as handle:
            group = handle["STATE_0001/xsset"]
            assert sorted(group) == ["CHI", "XSS", "XSTR"]
            assert group["XSS"].shape == (2, 2)
            assert group["XSTR"][()] == pytest.approx([0.24, 0.83])

    def test_the_entry_order_is_kept(self, tmp_path) -> None:
        """A group lists members alphabetically; a set has its own order."""
        out = tmp_path / "order.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"xsset": self.set_like()})
        with h5py.File(out, "r") as handle:
            stored = list(handle["STATE_0001/xsset"].attrs["keys"])
        assert [str(name) for name in stored] == ["XSTR", "XSS", "CHI"]

    def test_read_series_returns_the_entries_in_that_order(
        self, tmp_path
    ) -> None:
        """Because XSSet.from_array rebuilds from the set's own order."""
        out = tmp_path / "read.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"xsset": self.set_like()})
            reporter.report({"xsset": self.set_like()})
        series = read_series(out, "xsset")
        assert len(series) == 2
        assert list(series[0]) == ["XSTR", "XSS", "CHI"]
        assert series[0]["XSS"] == pytest.approx(
            np.array([[0.50, 0.03], [0.00, 1.10]])
        )

    def test_the_number_of_groups_key_is_kept_when_there_is_one(
        self, tmp_path
    ) -> None:
        """What XSSet.from_array needs, beyond the keys and the shapes."""

        class SetLike(dict):
            """Shaped like an xs_tools XSSet."""

            num_groups_key = "XSTR"

        out = tmp_path / "meta.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"xsset": SetLike(self.set_like())})
        with h5py.File(out, "r") as handle:
            attributes = handle["STATE_0001/xsset"].attrs
            assert attributes["num_groups_key"] == "XSTR"

    def test_an_object_that_is_not_a_mapping_is_unaffected(
        self, tmp_path
    ) -> None:
        """Arrays still land as datasets, not as one-entry groups."""
        out = tmp_path / "plain.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"flux": np.array([1.0, 2.0])})
        with h5py.File(out, "r") as handle:
            assert isinstance(handle["STATE_0001/flux"], h5py.Dataset)

    def test_a_mapping_keyed_by_numbers_is_still_refused(
        self, tmp_path
    ) -> None:
        """HDF5 names entries with strings; this is not a set."""
        with Hdf5Reporter(tmp_path / "keys.h5") as reporter:
            with pytest.raises(TypeError, match="only numeric values"):
                reporter.report({"lookup": {1.0: 2.0}})

    def test_a_non_numeric_entry_names_itself(self, tmp_path) -> None:
        """Which entry of which key, rather than just the key."""
        with Hdf5Reporter(tmp_path / "bad.h5") as reporter:
            with pytest.raises(TypeError, match="xsset/CHI"):
                reporter.report({"xsset": {"CHI": "not a spectrum"}})


class TestReadSeries:
    """The cost of the layout, paid in one place."""

    def test_it_reads_a_scalar_series(self, archive) -> None:
        """In step order, unwrapped to floats."""
        assert read_series(archive, "power") == pytest.approx(
            [240000.0, 240500.0, 482000.0, 483000.0]
        )

    def test_it_reads_an_array_series(self, archive) -> None:
        """Keeping each step's shape."""
        flux = read_series(archive, "flux")
        assert len(flux) == 4
        assert flux[0] == pytest.approx([480.0] * 3)

    def test_a_missing_key_names_the_step(self, tmp_path) -> None:
        """Which usually means it appeared part way through a run."""
        out = tmp_path / "grew.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"power": 1.0})
            reporter.report({"power": 2.0, "flux": np.zeros(2)})
        with pytest.raises(KeyError, match="STATE_0001"):
            read_series(out, "flux")

    def test_order_follows_the_steps(self, tmp_path) -> None:
        """Past ten groups, where naive sorting would go wrong."""
        out = tmp_path / "many.h5"
        with Hdf5Reporter(out) as reporter:
            for step in range(12):
                reporter.report({"x": float(step)})
        assert read_series(out, "x") == pytest.approx(
            [float(n) for n in range(12)]
        )

    def test_order_holds_past_the_padding_width(self, tmp_path) -> None:
        """The case the four-digit name does not cover.

        STATE_10000 sorts *before* STATE_9998 lexically, so reading by
        sorted name returns a scrambled series. At 20 Hz step 9999 arrives
        after eight minutes, so this is the first thing a real run hits --
        and a twelve-step test sits entirely inside the padding and never
        sees it.
        """
        out = tmp_path / "wide.h5"
        reporter = Hdf5Reporter(out)
        reporter._steps = 9997  # pylint: disable=protected-access
        for step in range(6):
            reporter.report({"x": float(step)})
        reporter.close()

        with h5py.File(out, "r") as handle:
            listed = list(handle)      # h5py lists lexically
        step_order = [step_group_name(n) for n in range(9998, 10004)]
        assert sorted(listed) == listed
        assert listed != step_order    # so lexical is not step order here
        assert read_series(out, "x") == pytest.approx(
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        )

    def test_a_foreign_group_is_reported(self, tmp_path) -> None:
        """Sorting by parsed number means a stray name cannot be ignored."""
        out = tmp_path / "foreign.h5"
        with Hdf5Reporter(out) as reporter:
            reporter.report({"x": 1.0})
        with h5py.File(out, "a") as handle:
            handle.create_group("notes")
        with pytest.raises(ValueError, match="is not a step group"):
            read_series(out, "x")


class TestWithTheRunner:
    """End to end, which is how it will be used."""

    def test_csv_to_twin_to_archive(self, tmp_path) -> None:
        """The whole path, with no network and no hand-written loop."""
        csv_path = tmp_path / "plant.csv"
        csv_path.write_text(PLANT_CSV, encoding="utf-8")
        out = tmp_path / "run.h5"
        source = CsvSource(csv_path, key_map={"TR": "rod_TR"}, time_column="t")
        taken = run(
            Twin().add(Spectral()), source, Hdf5Reporter(out, keys={"power"})
        )
        assert taken == 4
        assert read_series(out, "power")[0] == pytest.approx(240000.0)

    def test_it_archives_alongside_another_reporter(self, tmp_path) -> None:
        """The case multiple reporters exist for."""
        from dt_tools.io import MemoryReporter  # pylint: disable=import-outside-toplevel

        csv_path = tmp_path / "plant.csv"
        csv_path.write_text(PLANT_CSV, encoding="utf-8")
        out = tmp_path / "both.h5"
        history = MemoryReporter(keys={"power"})
        source = CsvSource(csv_path, key_map={"TR": "rod_TR"}, time_column="t")
        run(
            Twin().add(Spectral()),
            source,
            Reporters([Hdf5Reporter(out, keys={"power"}), history]),
        )
        assert read_series(out, "power") == pytest.approx(
            history.series("power")
        )

    def test_the_archive_is_closed_by_the_runner(self, tmp_path) -> None:
        """So the file is complete without an explicit close."""
        csv_path = tmp_path / "plant.csv"
        csv_path.write_text(PLANT_CSV, encoding="utf-8")
        out = tmp_path / "closed.h5"
        source = CsvSource(csv_path, key_map={"TR": "rod_TR"}, time_column="t")
        reporter = Hdf5Reporter(out)
        run(Twin().add(Spectral()), source, reporter)
        with pytest.raises(RuntimeError, match="is closed"):
            reporter.report({"x": 1.0})
        with h5py.File(out, "r") as handle:
            assert handle.attrs["steps"] == 4
