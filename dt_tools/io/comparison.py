"""The twin scored against the plant, as the run goes, and printed at the end.

    run(twin, source, [archive, ComparisonReporter([("power", "LinPower")])])

A source's row is seeded into the context, so a converged step holds each
measurement beside the prediction made from it, and scoring one against the
other needs nothing wired into the twin.  A residual that should vanish is
scored against a number instead: ``("rho_total", 0.0)``.

The statistics are running sums, so memory does not grow with the run: a
month at 10 Hz costs what an hour does.  It follows that there is no median.

Standard library only.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from numbers import Integral, Real
from pathlib import Path
from typing import Any, TextIO, Union

from dt_tools.io.progress import clock
from dt_tools.io.reporters import Reporter

__all__ = ["Agreement", "ComparisonReporter", "PairSpec"]

#: Fraction of the settle time a gate may fall short by, against float error
#: in the summed steps.
_SLACK = 1e-9

#: The file formats a summary is written in, by suffix.
_FORMATS = (".csv", ".json")

#: The printout's statistic columns, after the gate and the group.
_COLUMNS = ("n", "time", "bias", "std", "MAE", "RMSE", "max|e|", "NRMSE", "r")

#: A gate's condition, ``when(state) -> bool``, or None for every step.
Condition = Union[Callable[[Mapping[str, Any]], Any], None]


def _is_number(value: Any) -> bool:
    """Whether *value* is a number rather than a key, a bool being neither."""
    return isinstance(value, Real) and not isinstance(value, bool)


def _finite(value: Any) -> float | None:
    """*value* as a finite number, or None where it is not one."""
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class PairSpec:
    """One prediction, and the measurement it is scored against.

    Args:
        predicted: Context key the twin writes.
        measured: Context key the source seeds, or a number to score
            against on every step -- 0.0 for a residual.
        label: Name in the summary.  The predicted key if not given.
        units: Shown beside the name, in the units the transforms give.
        predicted_transform: Applied to each predicted value before it is
            scored, such as ``lambda kelvin: kelvin - 273.15``.  What it
            returns is skipped if it is not a finite number; what it raises
            propagates.
        measured_transform: The same, for each measured value.

    Raises:
        TypeError: If *predicted* is not a key, *measured* is neither a key
            nor a number, or a transform is not callable.
        ValueError: If *measured* is a number that is not finite.
    """

    predicted: str
    measured: str | float
    label: str | None = None
    units: str = ""
    predicted_transform: Callable[[float], float] | None = None
    measured_transform: Callable[[float], float] | None = None

    def __post_init__(self) -> None:
        """Refuse a key, a reference or a transform that cannot be used."""
        if not isinstance(self.predicted, str):
            raise TypeError(
                f"predicted is a context key, got "
                f"{type(self.predicted).__name__}"
            )
        if _is_number(self.measured):
            if not math.isfinite(self.measured):
                raise ValueError(
                    f"a reference must be finite, got {self.measured!r}"
                )
        elif not isinstance(self.measured, str):
            raise TypeError(
                f"measured is a context key or a number, got "
                f"{type(self.measured).__name__}"
            )
        for transform in (self.predicted_transform, self.measured_transform):
            if transform is not None and not callable(transform):
                raise TypeError(
                    f"a transform must be callable, got "
                    f"{type(transform).__name__}"
                )

    @property
    def name(self) -> str:
        """The label, or the predicted key."""
        return self.predicted if self.label is None else self.label


@dataclass(frozen=True)
class Agreement:  # pylint: disable=too-many-instance-attributes
    """One pair's statistics, under one gate, over one group or the whole run.

    The error is predicted minus measured, and every scored step counts
    alike, whatever its ``dt``.  The deviation is the population one, so
    ``rmse**2 == bias**2 + std**2``.  A statistic with nothing to compute
    it from is None.

    Attributes:
        pair: The pair's name.
        units: The pair's units.
        gate: The gate's name.
        group: The group, or None for the whole run.
        n: Steps scored.
        skipped: Steps the gate passed with a value missing, not a number,
            or not finite.
        time: Model time scored, s.  None if the steps carry no ``dt``.
        bias: Mean error.
        std: Standard deviation of the error.
        mae: Mean absolute error.
        rmse: Root-mean-square error.
        max_abs: Largest absolute error.
        nrmse: RMSE over the mean absolute measurement.
        r: Pearson correlation of the prediction with the measurement.  It
            measures how the two move together, so it means little where
            the plant holds steady.
    """

    pair: str
    units: str
    gate: str
    group: Hashable | None
    n: int
    skipped: int
    time: float | None
    bias: float | None
    std: float | None
    mae: float | None
    rmse: float | None
    max_abs: float | None
    nrmse: float | None
    r: float | None


class _Running:  # pylint: disable=too-many-instance-attributes
    """One pair's running sums, under one gate, over one group.

    Welford's update, for the error and for the two series together, so a
    small error on a large value is not lost to cancellation.
    """

    __slots__ = ("n", "skipped", "time", "_mean", "_m2", "_abs", "_max",
                 "_scale", "_mean_p", "_mean_m", "_m2_p", "_m2_m", "_co")

    def __init__(self) -> None:
        self.n = 0
        self.skipped = 0
        self.time = 0.0
        self._mean = 0.0      # the error's mean, and its squared deviations
        self._m2 = 0.0
        self._abs = 0.0       # sum of |error|
        self._max = 0.0
        self._scale = 0.0     # sum of |measured|
        self._mean_p = 0.0    # the two series and their co-moment, for r
        self._mean_m = 0.0
        self._m2_p = 0.0
        self._m2_m = 0.0
        self._co = 0.0

    def add(self, predicted: float, measured: float, dt: float | None) -> None:
        """Score one step."""
        self.n += 1
        n = self.n
        if dt is not None:
            self.time += dt
        error = predicted - measured
        off = error - self._mean
        self._mean += off / n
        self._m2 += off * (error - self._mean)
        size = abs(error)
        self._abs += size
        self._max = max(self._max, size)
        self._scale += abs(measured)
        off_p = predicted - self._mean_p
        off_m = measured - self._mean_m
        self._mean_p += off_p / n
        self._mean_m += off_m / n
        self._m2_p += off_p * (predicted - self._mean_p)
        self._m2_m += off_m * (measured - self._mean_m)
        self._co += off_p * (measured - self._mean_m)

    def stats(self) -> dict[str, float | None]:
        """The statistics, as :class:`Agreement` names them."""
        if not self.n:
            return dict.fromkeys(
                ("bias", "std", "mae", "rmse", "max_abs", "nrmse", "r")
            )
        n = self.n
        variance = self._m2 / n
        rmse = math.sqrt(self._mean * self._mean + variance)
        scale = self._scale / n
        spread = self._m2_p * self._m2_m
        return {
            "bias": self._mean,
            "std": math.sqrt(variance),
            "mae": self._abs / n,
            "rmse": rmse,
            "max_abs": self._max,
            "nrmse": rmse / scale if scale > 0.0 else None,
            "r": (max(-1.0, min(1.0, self._co / math.sqrt(spread)))
                  if spread > 0.0 else None),
        }


class _Gate:
    """One named condition, its settle clock, and what it has scored."""

    __slots__ = ("name", "when", "settle", "held", "pairs", "total", "groups")

    def __init__(self, name: str, when: Condition, settle: float, pairs: int) -> None:
        self.name = name
        self.when = when
        self.settle = settle
        self.held = 0.0
        self.pairs = pairs
        self.total = [_Running() for _ in range(pairs)]
        self.groups: dict[Hashable, list[_Running]] = {}

    def passes(self, state: Mapping[str, Any], dt: float | None) -> bool:
        """Whether this step is scored, advancing the settle clock.

        A step with no *dt* holds the clock: it adds no time toward the
        settle, and a gate that had settled still scores it.
        """
        if self.when is None:
            return True
        if not self.when(state):
            self.held = 0.0
            return False
        settled = self.held >= self.settle * (1.0 - _SLACK)
        if dt is not None:
            self.held += dt
        return settled

    def score(
        self,
        group: Hashable | None,
        predicted: list[float | None],
        measured: list[float | None],
        dt: float | None,
    ) -> None:
        """Add one step to the total, and to *group*'s sums unless None."""
        tallies = [self.total]
        if group is not None:
            if group not in self.groups:
                self.groups[group] = [_Running() for _ in range(self.pairs)]
            tallies.append(self.groups[group])
        for sums in tallies:
            for running, p, m in zip(sums, predicted, measured):
                if p is None or m is None:
                    running.skipped += 1
                else:
                    running.add(p, m, dt)


def _as_pair(pair: PairSpec | tuple[str, str]) -> PairSpec:
    """A pair as given, or a ``(predicted, measured)`` tuple made into one.

    Raises:
        TypeError: If *pair* is neither.
    """
    if isinstance(pair, PairSpec):
        return pair
    if isinstance(pair, tuple) and len(pair) == 2:
        return PairSpec(*pair)
    raise TypeError(
        f"a pair is a PairSpec or a (predicted, measured) tuple, got {pair!r}"
    )


def _settle_time(settle: Any) -> float:
    """One settle time, checked.

    Raises:
        TypeError: If it is not a number.
        ValueError: If it is negative or not finite.
    """
    if not _is_number(settle):
        raise TypeError(
            f"settle is a number of seconds, got {type(settle).__name__}"
        )
    if not 0.0 <= settle < math.inf:
        raise ValueError(f"settle must be finite and >= 0, got {settle!r}")
    return float(settle)


def _settles(
    gates: Mapping[str, Condition], settle: float | Mapping[str, float]
) -> dict[str, float]:
    """Each gate's settle time, from one number or a mapping of them.

    Raises:
        TypeError: If a time is not a number.
        ValueError: If a time is negative or not finite, or the mapping
            names a gate that has no condition to settle.
    """
    if isinstance(settle, Mapping):
        loose = [name for name in settle if gates.get(name) is None]
        if loose:
            raise ValueError(
                f"settle names {loose}, which are not gates with a condition"
            )
        return {name: _settle_time(settle.get(name, 0.0)) for name in gates}
    time = _settle_time(settle)
    return {name: 0.0 if when is None else time for name, when in gates.items()}


def _value(
    state: Mapping[str, Any],
    key: str | float,
    transform: Callable[[float], float] | None,
) -> float | None:
    """One side of a pair as a finite number, or None where it is not one.

    An exception the transform raises propagates.
    """
    if _is_number(key):
        value = float(key)
    elif key in state:
        value = _finite(state[key])
    else:
        return None
    if value is None or transform is None:
        return value
    return _finite(transform(value))


def _places(values: Iterable[float | None], figures: int) -> int | None:
    """Decimals that show the largest of *values* to *figures* figures.

    One count for a whole column, so its points line up.  None past a
    hundred thousand or under a thousandth, for exponent form.
    """
    largest = max((abs(value) for value in values if value is not None),
                  default=0.0)
    if largest == 0.0:
        return 0
    exponent = math.floor(math.log10(largest))
    if not -3 <= exponent < 5:
        return None
    return max(0, figures - 1 - exponent)


def _number(value: float | None, places: int | None, sign: str = "") -> str:
    """A statistic, to the column's decimals."""
    if value is None:
        return "--"
    if places is None:
        return f"{value:{sign}.3e}"
    return f"{value:{sign}.{places}f}"


def _cells(agreements: list[Agreement]) -> list[list[str]]:
    """One pair's rows of the printout, after the gate and the group."""
    places = {key: _places((getattr(a, key) for a in agreements), 4)
              for key in ("bias", "std", "mae", "rmse", "max_abs")}
    percent = _places((None if a.nrmse is None else 100.0 * a.nrmse
                       for a in agreements), 3)
    return [
        [
            f"{a.n:,}",
            "--" if a.time is None else clock(a.time),
            _number(a.bias, places["bias"], "+"),
            _number(a.std, places["std"]),
            _number(a.mae, places["mae"]),
            _number(a.rmse, places["rmse"]),
            _number(a.max_abs, places["max_abs"]),
            "--" if a.nrmse is None
            else _number(100.0 * a.nrmse, percent) + "%",
            "--" if a.r is None else f"{a.r:.4f}",
        ]
        for a in agreements
    ]


# A comparison is a bundle of independent settings -- what to score, under
# what, split how, written where -- and each is a parameter a caller may want.
class ComparisonReporter(Reporter):  # pylint: disable=too-many-instance-attributes
    """Scores the twin's predictions against the measurements it was handed.

    Each pair names a key the twin writes and a key the source seeds, and a
    step's error is the one minus the other.  At :meth:`close` the summary
    is printed, and written to *path* if one was given; :attr:`results`
    holds the same numbers for code to read at any point in the run.

    **Gates** are the conditions a step is scored under, each scored
    separately and printed side by side.  None scores every step::

        gates={"all": None, "at power": lambda s: s["LinPower"] > 1e5}

    A step a gate refuses is not scored under it.  One it passes with a
    value missing, not a number or not finite is counted as skipped, as is
    one a transform turns into no finite number.  An exception a transform
    raises propagates.

    **Settling.**  *settle* seconds of model time are left unscored each
    time a gate opens, so the ramp to power is not scored as being at
    power.  A step outside the gate restarts the clock.  A later step whose
    ``dt`` is missing, not a number or not finite holds it: no time is
    added, toward the settle or the run, and a gate that had settled still
    scores the step.

    **Groups.**  *group_by* puts each step in a group -- a day, an
    experiment -- and every gate is scored per group as well as over the
    whole run.  A group of None counts toward the totals only.  The files
    write a group as text, a tuple as a JSON list, and the whole run's
    group as an empty CSV cell, so a group of ``""`` reads back as the
    total.

    **Lag.**  A source's ``dt`` is forward-differenced, so a twin stepping a
    recording predicts the row after the one it was handed.  ``lag=1``
    scores each measurement against the prediction one step before it, and
    the gate, the group and the ``dt`` are the measurement's step's.  The
    default, 0, suits a twin that steps windows to a steady state.

    Example:
        >>> score = ComparisonReporter(
        ...     [PairSpec("power", "LinPower", units="W"),
        ...      PairSpec("fuel_temp", "FuelTemp1", label="fuel temp",
        ...               units="C", predicted_transform=lambda k: k - 273.15)],
        ...     gates={"all": None, "at power": lambda s: s["LinPower"] > 1e5},
        ...     settle=600.0,
        ...     group_by=lambda s: int(s["t"] // 86400),
        ...     path="agreement.csv")
        >>> run(twin, source, [archive, score])

    Args:
        pairs: What to score: :class:`PairSpec`, or ``(predicted,
            measured)`` tuples, *measured* a key or a number.
        gates: Gate name to condition, ``when(state) -> bool``, or None to
            score every step.
        settle: Seconds a gate must have held before a step is scored.  One
            number applies to every gate with a condition; a mapping sets
            it by gate name.
        group_by: ``group_by(state) -> hashable``, called once per step.
        lag: Steps from a prediction to the measurement it is scored
            against.
        path: Also write :attr:`results` here at close, as ``.csv`` or
            ``.json``.
        title: The printout's first line.
        dt_key: Context key holding each step's duration, s.
        stream: Where the printout goes.  Standard output by default.

    Raises:
        TypeError: If a pair is malformed, a condition or *group_by* is
            not callable, a *settle* is not a number, or *lag* is not an
            integer.
        ValueError: If there are no pairs or no gates, two pairs share a
            name, a *settle* is negative or not finite, *lag* is negative,
            *settle* names a gate with no condition, or *path* is neither
            ``.csv`` nor ``.json``.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        pairs: Iterable[PairSpec | tuple[str, str]],
        *,
        gates: Mapping[str, Condition] | None = None,
        settle: float | Mapping[str, float] = 0.0,
        group_by: Callable[[Mapping[str, Any]], Hashable] | None = None,
        lag: int = 0,
        path: str | Path | None = None,
        title: str = "Twin against measurement",
        dt_key: str = "dt",
        stream: TextIO | None = None,
    ) -> None:
        self.pairs = [_as_pair(pair) for pair in pairs]
        if not self.pairs:
            raise ValueError("give at least one pair to score")
        names = [pair.name for pair in self.pairs]
        if len(set(names)) != len(names):
            raise ValueError(
                f"two pairs share a name in {names}; tell them apart with "
                "label="
            )
        gates = {"all": None} if gates is None else dict(gates)
        if not gates:
            raise ValueError("give at least one gate, or None for every step")
        for name, when in gates.items():
            if when is not None and not callable(when):
                raise TypeError(
                    f"gate {name!r} must be callable or None, got "
                    f"{type(when).__name__}"
                )
        if group_by is not None and not callable(group_by):
            raise TypeError(
                f"group_by must be callable, got {type(group_by).__name__}"
            )
        if not isinstance(lag, Integral) or isinstance(lag, bool):
            raise TypeError(
                f"lag is a whole number of steps, got {type(lag).__name__}"
            )
        if lag < 0:
            raise ValueError(f"lag must be >= 0, got {lag}")
        if path is not None and Path(path).suffix.lower() not in _FORMATS:
            raise ValueError(
                f"path must end in one of {_FORMATS}, got {str(path)!r}"
            )

        times = _settles(gates, settle)
        self._gates = [_Gate(name, when, times[name], len(self.pairs))
                       for name, when in gates.items()]
        self.group_by = group_by
        self.lag = int(lag)
        self.path = None if path is None else Path(path)
        self.title = title
        self.dt_key = dt_key
        self.stream = stream
        self._steps = 0
        self._time: float | None = None
        self._past: deque[list[float | None]] = deque(maxlen=max(self.lag, 1))
        self._closed = False

    # -- Reporter contract --------------------------------------------

    def report(self, state: Mapping[str, Any]) -> None:
        """Score one step under every gate it passes.

        Raises:
            KeyError: On the first step, if it lacks a pair's key, or a
                ``dt`` that a settling gate needs.
        """
        if not self._steps:
            self._check(state)
        self._steps += 1
        dt = _finite(state.get(self.dt_key))
        if dt is not None:
            self._time = dt + (self._time or 0.0)
        group = None if self.group_by is None else self.group_by(state)
        scoring = [gate for gate in self._gates if gate.passes(state, dt)]
        if self.lag:
            predicted = (self._past[0] if len(self._past) == self.lag
                         else None)
            self._past.append(self._predictions(state))
        elif scoring:
            predicted = self._predictions(state)
        else:
            return
        if predicted is None or not scoring:
            return
        measured = [_value(state, pair.measured, pair.measured_transform)
                    for pair in self.pairs]
        for gate in scoring:
            gate.score(group, predicted, measured, dt)

    def close(self) -> None:
        """Print the summary, and write it to *path*.  Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        stream = sys.stdout if self.stream is None else self.stream
        stream.write(self.summary() + "\n")
        stream.flush()
        if self.path is not None:
            self._write(self.path)

    def _check(self, state: Mapping[str, Any]) -> None:
        """Fail on the first step for a key that is not there at all.

        Later steps may lack a value -- a dropped sample -- and are counted
        as skipped; a key missing from the first is a misspelling.
        """
        missing = sorted({key for pair in self.pairs
                          for key in (pair.predicted, pair.measured)
                          if not _is_number(key) and key not in state})
        if missing:
            raise KeyError(
                f"ComparisonReporter scores {missing}, which the first step "
                f"does not carry"
            )
        if self.dt_key not in state and any(g.settle for g in self._gates):
            raise KeyError(
                f"settle is model time, summed from {self.dt_key!r}, which "
                f"the first step does not carry"
            )

    def _predictions(self, state: Mapping[str, Any]) -> list[float | None]:
        """This step's predicted values, one per pair."""
        return [_value(state, pair.predicted, pair.predicted_transform)
                for pair in self.pairs]

    # -- Results ------------------------------------------------------

    @property
    def steps(self) -> int:
        """Steps reported so far, scored or not."""
        return self._steps

    @property
    def results(self) -> list[Agreement]:
        """Every pair under every gate: each group, then the whole run."""
        return [agreement for index in range(len(self.pairs))
                for agreement in self._agreements(index)]

    def _agreements(self, index: int) -> Iterable[Agreement]:
        """One pair under every gate: each group, then the whole run."""
        pair = self.pairs[index]
        for gate in self._gates:
            for group, tallies in gate.groups.items():
                yield self._agreement(pair, gate, group, tallies[index])
            yield self._agreement(pair, gate, None, gate.total[index])

    def agreement(
        self, pair: str, gate: str = "all", group: Hashable | None = None
    ) -> Agreement:
        """One pair's statistics under one gate.

        Args:
            pair: The pair's name.
            gate: The gate's name.
            group: A group, or None for the whole run.  A group another
                gate scored, but this one never did, has ``n == 0``.

        Returns:
            The statistics.

        Raises:
            KeyError: If no pair or no gate has that name, or no gate has
                scored that group.
        """
        names = [spec.name for spec in self.pairs]
        if pair not in names:
            raise KeyError(f"no pair named {pair!r}; the pairs are {names}")
        index = names.index(pair)
        if group is not None and not any(group in candidate.groups
                                         for candidate in self._gates):
            known = list(dict.fromkeys(name for candidate in self._gates
                                       for name in candidate.groups))
            raise KeyError(f"no gate has scored group {group!r}; the groups "
                           f"are {known}")
        for candidate in self._gates:
            if candidate.name == gate:
                tallies = (candidate.total if group is None
                           else candidate.groups.get(group))
                running = _Running() if tallies is None else tallies[index]
                return self._agreement(self.pairs[index], candidate, group,
                                       running)
        raise KeyError(
            f"no gate named {gate!r}; the gates are "
            f"{[candidate.name for candidate in self._gates]}"
        )

    def _agreement(
        self, pair: PairSpec, gate: _Gate, group: Hashable | None,
        running: _Running,
    ) -> Agreement:
        """One set of running sums, as statistics."""
        return Agreement(
            pair=pair.name, units=pair.units, gate=gate.name, group=group,
            n=running.n, skipped=running.skipped,
            time=None if self._time is None else running.time,
            **running.stats(),
        )

    # -- Output -------------------------------------------------------

    def summary(self) -> str:
        """The printout as it stands, without writing it.

        Returns:
            One table per pair, a row per gate -- and per group, when
            grouped -- aligned across tables.  NRMSE and r are left out of
            a table where no row has them, as against a fixed reference.
        """
        span = f"{self._steps:,} steps"
        if self._time is not None:
            span += f", {clock(self._time)}"
        if self.lag:
            span += f", lag {self.lag} step{'s' if self.lag > 1 else ''}"
        lines = [f"{self.title}   {span}"]
        lines.extend(f"  {gate.name}: scored once held {clock(gate.settle)}"
                     for gate in self._gates if gate.settle)

        lead = 2 if self.group_by else 1
        tables = [self._rows(index) for index in range(len(self.pairs))]
        everything = [row for head, rows in tables for row in (head, *rows)]
        widths = [max((len(row[col]) for row in everything if col < len(row)),
                      default=0)
                  for col in range(lead + len(_COLUMNS))]

        def line(row: list[str]) -> str:
            return "  " + "  ".join(
                cell.ljust(width) if col < lead else cell.rjust(width)
                for col, (cell, width) in enumerate(zip(row, widths))
            ).rstrip()

        for index, (pair, (head, rows)) in enumerate(zip(self.pairs, tables)):
            name = pair.name + (f" [{pair.units}]" if pair.units else "")
            against = (f"{pair.measured:g}" if _is_number(pair.measured)
                       else pair.measured)
            lines += ["", f"{name}   {pair.predicted} vs {against}",
                      line(head), *(line(row) for row in rows)]
            skipped = [f"{gate.name} {gate.total[index].skipped:,}"
                       for gate in self._gates if gate.total[index].skipped]
            if skipped:
                lines.append("  skipped, a value missing or not finite: "
                             + ", ".join(skipped))
        return "\n".join(lines)

    def _rows(self, index: int) -> tuple[list[str], list[list[str]]]:
        """One pair's header and cells: per gate, each group then the total."""
        agreements = list(self._agreements(index))
        leads = []
        for at, agreement in enumerate(agreements):
            first = not at or agreements[at - 1].gate != agreement.gate
            label = agreement.gate if first else ""
            if self.group_by is None:
                leads.append([label])
            else:
                leads.append([label, "total" if agreement.group is None
                              else str(agreement.group)])
        head = ["gate", *(("group",) if self.group_by else ()), *_COLUMNS]
        rows = [lead + cells for lead, cells in zip(leads, _cells(agreements))]
        for column, key in (("r", "r"), ("NRMSE", "nrmse")):
            if all(getattr(agreement, key) is None for agreement in agreements):
                at = head.index(column)
                del head[at]
                for row in rows:
                    del row[at]
        return head, rows

    def _write(self, path: Path) -> None:
        """Write :attr:`results` as CSV or JSON, by the suffix."""
        rows = [asdict(agreement) for agreement in self.results]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".json":
            path.write_text(json.dumps(rows, indent=2, default=str) + "\n",
                            encoding="utf-8")
            return
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=[field.name for field in fields(Agreement)]
            )
            writer.writeheader()
            writer.writerows(rows)      # None is written as an empty cell

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"ComparisonReporter({len(self.pairs)} pairs, "
            f"{len(self._gates)} gates, {self._steps} steps)"
        )
