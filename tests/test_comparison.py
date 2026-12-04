"""Scoring a twin against the measurements it was handed."""

import csv
import enum
import io
import json
import math
import random
import statistics
from dataclasses import fields
from datetime import date

import pytest

from dt_tools import Component, Twin
from dt_tools.io import (
    Agreement,
    ComparisonReporter,
    PairSpec,
    Source,
    run,
)


def _score(pairs=(("power", "measured"),), **kwargs) -> ComparisonReporter:
    """A reporter writing to a buffer, scoring power against measured."""
    kwargs.setdefault("stream", io.StringIO())
    return ComparisonReporter(list(pairs), **kwargs)


def _steps(predicted, measured, dt=1.0, **extra):
    """Converged contexts, one per (predicted, measured) value."""
    return [
        {"power": p, "measured": m, "dt": dt,
         **{key: values[index] for key, values in extra.items()}}
        for index, (p, m) in enumerate(zip(predicted, measured))
    ]


def _feed(score: ComparisonReporter, steps) -> ComparisonReporter:
    """Report every step, and hand the reporter back."""
    for step in steps:
        score.report(step)
    return score


class TestStatistics:
    """The numbers themselves."""

    def test_each_statistic_matches_a_direct_computation(self) -> None:
        """Streamed sums agree with the statistics module on the whole series."""
        rng = random.Random(7)
        measured = [100.0 + 10.0 * math.sin(k / 20.0) for k in range(500)]
        predicted = [m * 1.02 + rng.gauss(0.5, 1.0) for m in measured]
        errors = [p - m for p, m in zip(predicted, measured)]

        result = _feed(_score(), _steps(predicted, measured)).agreement("power")

        rmse = math.sqrt(statistics.fmean(e * e for e in errors))
        assert result.n == 500
        assert result.bias == pytest.approx(statistics.fmean(errors))
        assert result.std == pytest.approx(statistics.pstdev(errors))
        assert result.mae == pytest.approx(statistics.fmean(map(abs, errors)))
        assert result.rmse == pytest.approx(rmse)
        assert result.max_abs == pytest.approx(max(map(abs, errors)))
        assert result.nrmse == pytest.approx(
            rmse / statistics.fmean(map(abs, measured))
        )
        assert result.r == pytest.approx(
            statistics.correlation(predicted, measured)
        )

    def test_a_small_error_on_a_large_value_is_kept(self) -> None:
        """Summing squares of 1e9 would lose a millimetre-sized spread."""
        measured = [1e9 + k for k in range(1000)]
        predicted = [m + (1e-3 if k % 2 else -1e-3)
                     for k, m in enumerate(measured)]
        result = _feed(_score(), _steps(predicted, measured)).agreement("power")
        assert result.bias == pytest.approx(0.0, abs=1e-6)
        assert result.std == pytest.approx(1e-3, rel=1e-3)

    def test_what_cannot_be_computed_is_none(self) -> None:
        """A flat prediction has no correlation; a zero plant no scale."""
        flat = _feed(_score(), _steps([5.0] * 4, [1.0, 2.0, 3.0, 4.0]))
        assert flat.agreement("power").r is None
        zero = _feed(_score(), _steps([1.0, 2.0], [0.0, 0.0]))
        assert zero.agreement("power").nrmse is None

        empty = _score().agreement("power")
        assert empty.n == 0
        assert empty.bias is None and empty.rmse is None and empty.r is None

    def test_r_is_kept_within_one(self) -> None:
        """A perfectly linear series can round past 1 in the running sums."""
        measured = [2.0985124453651727, 3.853979112650403, 1.9506031439111238,
                    3.9560066706558352, 5.626807809272817]
        predicted = [2.0 * m + 1.0 for m in measured]
        result = _feed(_score(), _steps(predicted, measured)).agreement("power")
        assert result.r == 1.0

    def test_time_is_the_model_time_scored(self) -> None:
        """Summed from dt, over the scored steps only."""
        score = _feed(
            _score(gates={"on": lambda s: s["on"]}),
            _steps([1.0] * 4, [1.0] * 4, dt=30.0, on=[True, False, True, True]),
        )
        assert score.agreement("power", "on").time == pytest.approx(90.0)

    def test_time_is_none_without_dt(self) -> None:
        """No dt in the steps, no time to report."""
        score = _feed(_score(), [{"power": 1.0, "measured": 1.0}] * 3)
        assert score.agreement("power").time is None
        assert score.agreement("power").n == 3


class TestPairs:
    """What is scored against what."""

    def test_a_tuple_is_a_pair_named_for_its_prediction(self) -> None:
        """The shorthand, and the name it gets."""
        score = _score([("power", "measured")])
        assert score.pairs == [PairSpec("power", "measured")]
        assert score.pairs[0].name == "power"
        assert PairSpec("power", "measured", label="P").name == "P"

    def test_transforms_bring_both_sides_into_one_unit(self) -> None:
        """A model in kelvin, a thermocouple in Celsius."""
        pair = PairSpec("fuel_temp", "tc", units="C",
                        predicted_transform=lambda k: k - 273.15)
        score = _feed(_score([pair]),
                      [{"fuel_temp": 573.15, "tc": 298.0, "dt": 1.0}])
        assert score.agreement("fuel_temp").bias == pytest.approx(2.0)

    def test_two_pairs_score_independently(self) -> None:
        """Each pair its own sums, under the same gates."""
        score = _feed(
            _score([("power", "measured"), PairSpec("t", "tc", label="temp")]),
            [{"power": 2.0, "measured": 1.0, "t": 5.0, "tc": 5.0, "dt": 1.0}],
        )
        assert score.agreement("power").bias == pytest.approx(1.0)
        assert score.agreement("temp").bias == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("pairs", "error"),
        [
            ([], ValueError),
            ([("power", "a"), ("power", "b")], ValueError),
            ([("power",)], TypeError),
            ([("power", "a", "b")], TypeError),
            (["power"], TypeError),
            ([(5, "b")], TypeError),
        ],
    )
    def test_malformed_pairs_are_refused(self, pairs, error) -> None:
        """No pairs, two with one name, or something that is not a pair."""
        with pytest.raises(error):
            _score(pairs)

    def test_a_label_tells_two_pairs_on_one_key_apart(self) -> None:
        """One prediction, scored against two detectors."""
        score = _score([PairSpec("power", "a", label="vs a"),
                        PairSpec("power", "b", label="vs b")])
        assert [pair.name for pair in score.pairs] == ["vs a", "vs b"]

    def test_the_prediction_must_be_a_key(self) -> None:
        """A number there would be scored as a constant prediction."""
        with pytest.raises(TypeError, match="predicted"):
            PairSpec(5, "b")

    def test_a_transform_must_be_callable(self) -> None:
        """Refused when the pair is made, not at the first step."""
        with pytest.raises(TypeError):
            PairSpec("power", "measured", predicted_transform=1000.0)

    def test_a_number_is_a_reference_scored_on_every_step(self) -> None:
        """A residual that should vanish, scored against zero."""
        score = _feed(
            _score([("rho_total", 0.0)]),
            [{"rho_total": value, "dt": 1.0} for value in (0.002, -0.001)],
        )
        result = score.agreement("rho_total")
        assert result.bias == pytest.approx(0.0005)
        assert result.rmse == pytest.approx(math.sqrt(2.5e-6))
        assert result.nrmse is None and result.r is None
        assert "rho_total vs 0" in score.summary()

    def test_a_reference_takes_the_measured_transform(self) -> None:
        """Given in the units the measurement would have been."""
        pair = PairSpec("t", 573.15, measured_transform=lambda k: k - 273.15,
                        predicted_transform=lambda k: k - 273.15)
        score = _feed(_score([pair]), [{"t": 575.15, "dt": 1.0}])
        assert score.agreement("t").bias == pytest.approx(2.0)
        assert score.agreement("t").nrmse == pytest.approx(2.0 / 300.0)

    @pytest.mark.parametrize(
        ("measured", "error"),
        [(float("nan"), ValueError), (math.inf, ValueError),
         (True, TypeError), (None, TypeError)],
    )
    def test_a_reference_must_be_a_finite_number(self, measured,
                                                 error) -> None:
        """Every step would be skipped against NaN; a bool is not a number."""
        with pytest.raises(error):
            PairSpec("rho_total", measured)

    def test_a_key_missing_from_the_first_step_is_a_misspelling(self) -> None:
        """Raised at once, naming it, rather than skipping every step."""
        score = _score([("power", "Measured")])
        with pytest.raises(KeyError, match="Measured.*first step"):
            score.report({"power": 1.0, "measured": 1.0, "dt": 1.0})


class TestSkipped:
    """Steps a gate passes, with nothing to score."""

    @pytest.mark.parametrize("bad",
                             [float("nan"), math.inf, None, "OFFLINE", True])
    def test_a_value_that_is_not_a_finite_number(self, bad) -> None:
        """Counted as skipped, and kept out of every statistic."""
        score = _feed(_score(), _steps([1.0, 2.0, 3.0], [1.0, bad, 3.0]))
        result = score.agreement("power")
        assert (result.n, result.skipped) == (2, 1)
        assert result.max_abs == 0.0

    @pytest.mark.parametrize("bad", [float("nan"), None, "OFFLINE"])
    @pytest.mark.parametrize("side", ["fuel_temp", "tc"])
    def test_a_transform_is_handed_numbers_only(self, side, bad) -> None:
        """A value to be skipped never reaches it, on either side."""
        pair = PairSpec("fuel_temp", "tc", units="C",
                        predicted_transform=lambda k: k - 273.15,
                        measured_transform=lambda k: k - 273.15)
        step = {"fuel_temp": 573.15, "tc": 573.15, "dt": 1.0}
        score = _feed(_score([pair]), [step, {**step, side: bad}])
        result = score.agreement("fuel_temp")
        assert (result.n, result.skipped) == (1, 1)

    def test_a_key_missing_after_the_first_step(self) -> None:
        """A dropped sample, not a misspelling."""
        score = _feed(_score(), [{"power": 1.0, "measured": 1.0, "dt": 1.0},
                                 {"power": 1.0, "dt": 1.0}])
        assert score.agreement("power").skipped == 1

    def test_a_transform_that_gives_no_finite_number(self) -> None:
        """Judged after the transform as well as before it."""
        pair = PairSpec("power", "measured",
                        measured_transform=lambda v: -math.inf if v <= 0
                        else math.log10(v))
        score = _feed(_score([pair]), _steps([1.0, 1.0], [10.0, 0.0]))
        assert score.agreement("power").skipped == 1

    @pytest.mark.parametrize("result", [None, "x", float("nan")])
    def test_a_transform_that_gives_no_number(self, result) -> None:
        """On a later step, as a value that is not a number would be."""
        pair = PairSpec("power", "measured",
                        predicted_transform=lambda v: result if v < 0 else v)
        score = _feed(_score([pair]), _steps([1.0, -1.0, 1.0], [1.0] * 3))
        assert (score.agreement("power").n,
                score.agreement("power").skipped) == (2, 1)

    def test_a_transform_that_raises_is_not_hidden(self) -> None:
        """A bug in the caller's own code, so it surfaces."""
        pair = PairSpec("power", "measured",
                        predicted_transform=lambda v: 1.0 / v)
        score = _feed(_score([pair]), _steps([1.0], [1.0]))
        with pytest.raises(ZeroDivisionError):
            score.report({"power": 0.0, "measured": 1.0, "dt": 1.0})

    def test_the_summary_says_how_many(self) -> None:
        """Under each gate that skipped any."""
        score = _feed(_score(), _steps([1.0, 1.0], [1.0, float("nan")]))
        assert "skipped, a value missing or not finite: all 1" in (
            score.summary()
        )


class TestGates:
    """The conditions a step is scored under."""

    def test_every_step_is_scored_by_default(self) -> None:
        """One gate, "all", with no condition."""
        score = _feed(_score(), _steps([1.0] * 5, [1.0] * 5))
        assert [a.gate for a in score.results] == ["all"]
        assert score.agreement("power", "all").n == 5

    def test_gates_are_scored_side_by_side(self) -> None:
        """Each its own sums; a step one refuses still counts in the others."""
        measured = [0.0, 50.0, 200.0, 300.0]
        score = _feed(
            _score(gates={"all": None,
                          "at power": lambda s: s["measured"] > 100.0}),
            _steps([m + 1.0 if m > 100.0 else m + 5.0 for m in measured],
                   measured),
        )
        assert score.agreement("power", "all").n == 4
        at_power = score.agreement("power", "at power")
        assert at_power.n == 2
        assert at_power.bias == pytest.approx(1.0)

    def test_a_gate_may_read_the_prediction(self) -> None:
        """The condition is handed the whole step."""
        score = _feed(_score(gates={"high": lambda s: s["power"] > 1.5}),
                      _steps([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]))
        assert score.agreement("power", "high").n == 2

    def test_a_condition_must_be_callable(self) -> None:
        """A threshold alone is not a condition."""
        with pytest.raises(TypeError, match="at power"):
            _score(gates={"at power": 1e5})

    def test_there_must_be_a_gate(self) -> None:
        """An empty mapping would score nothing."""
        with pytest.raises(ValueError):
            _score(gates={})

    def test_an_unknown_gate_is_named_in_the_error(self) -> None:
        """agreement() lists the gates there are."""
        with pytest.raises(KeyError, match="all"):
            _score().agreement("power", "at power")
        with pytest.raises(KeyError, match="power"):
            _score().agreement("temp")


class TestSettle:
    """Time left unscored each time a gate opens."""

    def test_each_opening_skips_the_settle_time(self) -> None:
        """Three minutes of one-minute steps, after each of two openings."""
        on = [True] * 10 + [False] + [True] * 5
        score = _feed(
            _score(gates={"on": lambda s: s["on"]}, settle=180.0),
            _steps(range(16), [0.0] * 16, dt=60.0, on=on),
        )
        result = score.agreement("power", "on")
        assert result.n == 7 + 2
        assert result.max_abs == pytest.approx(15.0)
        assert result.time == pytest.approx(9 * 60.0)

    def test_summed_steps_short_by_a_rounding_still_settle(self) -> None:
        """Ten steps of 0.1 s sum to 0.9999999999999999, and that is 1 s."""
        score = _feed(
            _score(gates={"on": lambda s: True}, settle=1.0),
            _steps([1.0] * 20, [1.0] * 20, dt=0.1),
        )
        assert score.agreement("power", "on").n == 10

    def test_one_number_leaves_an_ungated_entry_alone(self) -> None:
        """"all" means every step, settled or not."""
        score = _feed(
            _score(gates={"all": None, "on": lambda s: True}, settle=2.0),
            _steps([1.0] * 5, [1.0] * 5),
        )
        assert score.agreement("power", "all").n == 5
        assert score.agreement("power", "on").n == 3

    def test_a_mapping_sets_it_by_gate(self) -> None:
        """A gate the mapping does not name does not settle."""
        score = _feed(
            _score(gates={"a": lambda s: True, "b": lambda s: True},
                   settle={"a": 3.0}),
            _steps([1.0] * 5, [1.0] * 5),
        )
        assert score.agreement("power", "a").n == 2
        assert score.agreement("power", "b").n == 5

    @pytest.mark.parametrize(
        "settle", [{"all": 1.0}, {"nonesuch": 1.0}, -1.0, {"on": -1.0},
                   math.nan, math.inf, {"on": math.nan}]
    )
    def test_a_settle_that_cannot_apply_is_refused(self, settle) -> None:
        """A gate with no condition, one not there, negative or not finite."""
        with pytest.raises(ValueError):
            _score(gates={"all": None, "on": lambda s: True}, settle=settle)

    @pytest.mark.parametrize("settle", [-1.0, math.nan])
    def test_a_bad_number_is_refused_with_no_gate_to_settle(
        self, settle
    ) -> None:
        """Checked as given, not only once mapped over the gates."""
        with pytest.raises(ValueError, match="settle"):
            _score(settle=settle)

    @pytest.mark.parametrize("settle", ["abc", None, True, {"on": "abc"}])
    def test_a_settle_that_is_not_a_number_is_refused(self, settle) -> None:
        """With or without a gate to settle."""
        with pytest.raises(TypeError, match="settle"):
            _score(gates={"on": lambda s: True}, settle=settle)
        if not isinstance(settle, dict):
            with pytest.raises(TypeError, match="settle"):
                _score(settle=settle)

    def test_settling_needs_a_dt(self) -> None:
        """Model time is summed from dt; without it, say so on step one."""
        score = _score(gates={"on": lambda s: True}, settle=10.0)
        with pytest.raises(KeyError, match="dt"):
            score.report({"power": 1.0, "measured": 1.0})

        score = _score(gates={"on": lambda s: True}, settle=0.0)
        _feed(score, [{"power": 1.0, "measured": 1.0}] * 2)
        assert score.agreement("power", "on").n == 2

    @pytest.mark.parametrize("bad", [None, math.nan, math.inf, "x"])
    def test_a_later_step_without_a_dt_holds_the_clock(self, bad) -> None:
        """Neither advanced nor restarted; a settled gate still scores it."""
        dts = [1.0, 1.0, bad, 1.0, 1.0, 1.0]
        steps = [{"power": 1.0, "measured": 1.0, "dt": dt} for dt in dts]
        if bad is None:
            del steps[2]["dt"]
        score = _feed(_score(gates={"on": lambda s: True}, settle=1.0), steps)
        result = score.agreement("power", "on")
        assert result.n == 5
        assert result.time == pytest.approx(4.0)
        assert score.summary().splitlines()[0].endswith("6 steps, 5 s")

    def test_a_held_clock_does_not_settle_the_gate(self) -> None:
        """A step without a dt adds no time toward the settle."""
        dts = [1.0, None, 1.0, 1.0]
        steps = [{"power": 1.0, "measured": 1.0, "dt": dt} for dt in dts]
        del steps[1]["dt"]
        score = _feed(_score(gates={"on": lambda s: True}, settle=2.0), steps)
        assert score.agreement("power", "on").n == 1

    def test_a_ungated_entry_needs_no_settle_line(self) -> None:
        """Only a gate that settles gets one."""
        score = _score(gates={"all": None, "on": lambda s: True}, settle=6.0)
        lines = score.summary().splitlines()
        assert lines[1:3] == ["  on: scored once held 6 s", ""]

    def test_the_summary_says_how_long(self) -> None:
        """One line per settling gate, under the title."""
        score = _score(gates={"all": None, "at power": lambda s: True},
                       settle=600.0)
        assert "at power: scored once held 10.0 min" in score.summary()


class TestGroups:
    """Every gate, scored per group as well as overall."""

    def test_each_group_and_the_whole_run(self) -> None:
        """Groups in the order first seen, then the total."""
        score = _feed(
            _score(group_by=lambda s: s["day"]),
            _steps([2.0, 2.0, 5.0], [1.0, 1.0, 1.0], day=[3, 3, 1]),
        )
        assert [a.group for a in score.results] == [3, 1, None]
        assert score.agreement("power", group=3).bias == pytest.approx(1.0)
        assert score.agreement("power", group=1).bias == pytest.approx(4.0)
        assert score.agreement("power").n == 3

    def test_a_group_of_none_counts_toward_the_total_only(self) -> None:
        """A step outside every experiment."""
        score = _feed(
            _score(group_by=lambda s: s["run"]),
            _steps([1.0] * 3, [1.0] * 3, run=["a", None, "a"]),
        )
        assert [(a.group, a.n) for a in score.results] == [("a", 2), (None, 3)]

    def test_a_group_a_gate_never_scored_has_no_steps(self) -> None:
        """Where another gate scored it, it is empty rather than missing."""
        score = _feed(
            _score(gates={"all": None, "on": lambda s: s["on"]},
                   group_by=lambda s: s["day"]),
            _steps([1.0, 1.0], [1.0, 1.0], on=[True, False], day=[1, 2]),
        )
        assert score.agreement("power", "on", group=2).n == 0
        assert [(a.gate, a.group) for a in score.results] == [
            ("all", 1), ("all", 2), ("all", None), ("on", 1), ("on", None),
        ]

    def test_a_group_no_gate_scored_is_named_in_the_error(self) -> None:
        """A mistyped group, caught rather than read as empty."""
        score = _feed(_score(group_by=lambda s: s["day"]),
                      _steps([1.0, 1.0], [1.0, 1.0], day=[1, 2]))
        with pytest.raises(KeyError, match=r"\[1, 2\]"):
            score.agreement("power", group=3)

    def test_group_by_is_called_on_every_step(self) -> None:
        """Even where no gate is open, so a counting group_by keeps count."""
        seen = []
        _feed(_score(gates={"off": lambda s: False},
                     group_by=lambda s: seen.append(1)),
              _steps([1.0] * 4, [1.0] * 4))
        assert len(seen) == 4

    def test_group_by_must_be_callable(self) -> None:
        """A key name is not a grouping."""
        with pytest.raises(TypeError):
            _score(group_by="day")

    def test_the_summary_has_a_row_per_group_and_a_total(self) -> None:
        """The gate named once, on its first row."""
        score = _feed(
            _score(group_by=lambda s: f"day {s['day']}"),
            _steps([1.0] * 2, [1.0] * 2, day=[1, 2]),
        )
        rows = score.summary().splitlines()[-3:]
        assert rows[0].split()[:3] == ["all", "day", "1"]
        assert rows[1].split()[:2] == ["day", "2"]
        assert rows[2].split()[0] == "total"
        assert rows[2].index("total") == rows[1].index("day")

    def test_the_group_column_is_left_justified(self) -> None:
        """A label column, like the gate, not a number column."""
        score = _feed(
            _score(group_by=lambda s: s["run"]),
            _steps([1.0] * 2, [1.0] * 2, run=["a", "bb"]),
        )
        lines = score.summary().splitlines()
        head = next(line for line in lines if line.split()[:1] == ["gate"])
        column = head.index("group")
        rows = [line[column:column + 5] for line in lines[-3:]]
        assert rows == ["a    ", "bb   ", "total"]


class TestLag:
    """A prediction scored against a later step's measurement."""

    def test_a_twin_that_predicts_the_next_row(self) -> None:
        """Exact at lag 1, a step's change off at lag 0."""
        measured = [float(k * k) for k in range(10)]
        predicted = measured[1:] + [100.0]
        steps = _steps(predicted, measured)

        assert _feed(_score(lag=1), steps).agreement("power").max_abs == 0.0
        assert _feed(_score(), steps).agreement("power").max_abs > 0.0
        assert _feed(_score(lag=1), steps).agreement("power").n == 9

    def test_the_gate_is_the_measurements_step(self) -> None:
        """As are the group and the dt."""
        score = _feed(
            _score(lag=1, gates={"on": lambda s: s["on"]}),
            _steps([1.0, 2.0, 3.0], [0.0, 1.0, 9.0], dt=1.0,
                   on=[True, True, False]),
        )
        result = score.agreement("power", "on")
        assert (result.n, result.bias) == (1, 0.0)

    def test_a_longer_lag(self) -> None:
        """Two steps back, the first two measurements unscored."""
        measured = [float(k * k) for k in range(10)]
        predicted = measured[2:] + [100.0, 121.0]
        score = _feed(_score(lag=2), _steps(predicted, measured))
        assert score.agreement("power").max_abs == 0.0
        assert score.agreement("power").n == 8

    def test_a_negative_lag_is_refused(self) -> None:
        """A prediction cannot be scored against the past."""
        with pytest.raises(ValueError):
            _score(lag=-1)

    @pytest.mark.parametrize("lag", [1.7, True, "1"])
    def test_a_lag_is_a_whole_number_of_steps(self, lag) -> None:
        """Not truncated, and not a flag."""
        with pytest.raises(TypeError, match="lag"):
            _score(lag=lag)

    def test_a_numpy_integer_lag(self) -> None:
        """Scored as the same lag, such as one found by np.argmax."""
        np = pytest.importorskip("numpy")
        measured = [float(k * k) for k in range(10)]
        steps = _steps(measured[1:] + [100.0], measured)

        score = _feed(_score(lag=np.int64(1)), steps)
        plain = _feed(_score(lag=1), steps)

        assert score.agreement("power") == plain.agreement("power")
        assert (score.summary().splitlines()[0]
                == plain.summary().splitlines()[0])

    def test_a_numpy_integer_lag_is_kept_as_an_int(self) -> None:
        """So reporter.lag is a plain int whatever was passed."""
        np = pytest.importorskip("numpy")
        assert isinstance(_score(lag=np.int64(1)).lag, int)

    def test_an_int_subclass_lag_is_kept_as_a_plain_int(self) -> None:
        """Not as the subclass, such as an IntEnum member."""
        lag = enum.IntEnum("Lag", {"ONE": 1}).ONE
        assert _score(lag=lag).lag.__class__ is int

    def test_a_negative_numpy_integer_lag_is_refused(self) -> None:
        """As a negative int is."""
        np = pytest.importorskip("numpy")
        with pytest.raises(ValueError, match="lag"):
            _score(lag=np.int64(-1))

    def test_the_summary_says_so(self) -> None:
        """On the title line."""
        assert "lag 2 steps" in _score(lag=2).summary().splitlines()[0]
        assert _score(lag=1).summary().splitlines()[0].endswith(", lag 1 step")


class TestPrintout:
    """What close prints."""

    def test_close_prints_once(self) -> None:
        """A with-block around a run that closes its reporters."""
        stream = io.StringIO()
        with _score(stream=stream) as score:
            _feed(score, _steps([1.0], [1.0]))
            score.close()
        assert stream.getvalue().count("Twin against measurement") == 1

    def test_standard_output_by_default(self, capsys) -> None:
        """The summary is a result, not progress."""
        score = ComparisonReporter([("power", "measured")])
        _feed(score, _steps([1.0], [1.0]))
        score.close()
        assert "Twin against measurement" in capsys.readouterr().out

    def test_what_a_table_shows(self) -> None:
        """Title, run length, the pair, its keys, a row per gate."""
        score = _feed(
            _score([PairSpec("power", "measured", label="P", units="kW")],
                   gates={"all": None, "never": lambda s: False},
                   title="August"),
            _steps([1.5, 2.5], [1.0, 2.0], dt=1800.0),
        )
        text = score.summary()
        assert text.splitlines()[0] == "August   2 steps, 60.0 min"
        assert "P [kW]   power vs measured" in text
        assert "+0.5000" in text
        never = next(line for line in text.splitlines()
                     if line.split()[:1] == ["never"])
        assert never.split()[1:] == ["0", "0", "s"] + ["--"] * 7

    def test_a_column_shares_its_decimals(self) -> None:
        """Right-aligned to one count of decimals, so the points line up."""
        score = _feed(
            _score(gates={"all": None, "small": lambda s: s["measured"] < 1}),
            _steps([0.51, 12.0], [0.5, 1.0]),
        )
        rows = score.summary().splitlines()[-2:]
        bias = [row.split()[4] for row in rows]     # after "2 s" of time
        assert bias == ["+5.505", "+0.010"]
        assert len({len(row) for row in rows}) == 1

    def test_no_units_no_brackets(self) -> None:
        """The heading is the name, then the keys."""
        score = _feed(_score([("power", "measured"), ("rho", 0.5)]),
                      [{"power": 1.0, "measured": 1.0, "rho": 0.5,
                        "dt": 1.0}])
        lines = score.summary().splitlines()
        assert "power   power vs measured" in lines
        assert "rho   rho vs 0.5" in lines

    def test_a_reference_prints_in_short_form(self) -> None:
        """Zero as 0, not 0.0."""
        score = _feed(_score([("rho_total", 0.0)]),
                      [{"rho_total": 1e-3, "dt": 1.0}])
        assert "rho_total   rho_total vs 0" in score.summary().splitlines()

    def test_a_column_of_zeros_has_no_decimals(self) -> None:
        """Perfect agreement prints as 0, not in exponent form."""
        score = _feed(_score(), _steps([1.0, 2.0], [1.0, 2.0]))
        row = score.summary().splitlines()[-1].split()
        assert row[4:9] == ["+0", "0", "0", "0", "0"]

    def test_a_large_column_is_in_exponent_form(self) -> None:
        """Watts at a megawatt."""
        score = _feed(_score(), _steps([1.2e6], [1.0e6]))
        assert "+2.000e+05" in score.summary()

    def test_a_statistic_no_row_has_is_left_out(self) -> None:
        """r and NRMSE against zero, in that table only, still aligned."""
        score = _feed(
            _score([("power", "measured"), ("rho_total", 0.0)]),
            [{"power": 2.0, "measured": 1.0, "rho_total": 1e-3, "dt": 1.0},
             {"power": 3.0, "measured": 2.0, "rho_total": -1e-3, "dt": 1.0}],
        )
        lines = score.summary().splitlines()
        heads = [line for line in lines if line.split()[:1] == ["gate"]]
        assert heads[0].split()[-2:] == ["NRMSE", "r"]
        assert heads[1].split()[-1] == "max|e|"
        assert heads[1] == heads[0][:len(heads[1])]

    def test_an_empty_run_prints_rather_than_raises(self) -> None:
        """A source with nothing in it."""
        score = _score()
        score.close()
        assert "0 steps" in score.stream.getvalue()


class TestFiles:
    """The results, written at close."""

    def test_csv(self, tmp_path) -> None:
        """A row per pair, gate and group, blank where None."""
        path = tmp_path / "out" / "agreement.csv"
        score = _feed(
            _score(gates={"all": None, "never": lambda s: False},
                   group_by=lambda s: s["day"], path=path),
            _steps([2.0, 3.0], [1.0, 1.0], day=[1, 2]),
        )
        score.close()
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        assert reader.fieldnames == [field.name for field in fields(Agreement)]
        assert [(row["gate"], row["group"], row["n"]) for row in rows] == [
            ("all", "1", "1"), ("all", "2", "1"), ("all", "", "2"),
            ("never", "", "0"),
        ]
        assert float(rows[2]["bias"]) == pytest.approx(1.5)
        assert rows[3]["bias"] == ""

    def test_json(self, tmp_path) -> None:
        """The same records, null where None, a date group as text."""
        path = tmp_path / "agreement.json"
        score = _feed(
            _score(group_by=lambda s: date(2026, 8, 1), path=path),
            _steps([1.0, 1.0], [1.0, 1.0]),
        )
        score.close()
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert [row["group"] for row in rows] == ["2026-08-01", None]
        assert rows[0]["r"] is None
        assert rows[1]["n"] == 2

    def test_another_suffix_is_refused(self, tmp_path) -> None:
        """At construction, not at the end of a long run."""
        with pytest.raises(ValueError, match="csv"):
            _score(path=tmp_path / "agreement.txt")


class _Doubler(Component):
    """A twin that predicts twice the rod position."""

    name = "doubler"
    requires = {"rod"}
    provides = {"power"}

    def execute(self, ctx) -> None:
        ctx["power"] = 2.0 * ctx["rod"]


class _Rows(Source):
    """Serves the rows it was given."""

    def __init__(self, rows):
        self.rows = list(rows)

    def read(self):
        return self.rows.pop(0) if self.rows else None


class TestRun:
    """In the loop, beside the twin."""

    def test_the_prediction_and_the_measurement_meet_in_the_step(self) -> None:
        """The source's row is in the context the twin's output is."""
        twin = Twin()
        twin.add(_Doubler())
        stream = io.StringIO()
        score = ComparisonReporter(
            [("power", "measured")],
            gates={"all": None, "high": lambda s: s["measured"] > 3.0},
            stream=stream,
        )
        run(twin, _Rows({"rod": float(k), "measured": 2.0 * k + 0.5, "dt": 1.0}
                        for k in range(4)), score)

        assert score.steps == 4
        assert score.agreement("power").bias == pytest.approx(-0.5)
        assert score.agreement("power", "high").n == 2
        assert "power vs measured" in stream.getvalue()

    def test_repr(self) -> None:
        """For a readable run log."""
        assert repr(_score()) == "ComparisonReporter(1 pairs, 1 gates, 0 steps)"
