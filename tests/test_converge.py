"""Tests for what a sweep's residual says about the answer."""

import pytest

from dt_tools import Component, ConvergenceError, DivergenceError, Twin
from dt_tools.core.converge import ESTIMATE, RESIDUAL, Progress
from dt_tools.core.sweep import JACOBI


class Coupled(Component):
    """One key of a cycle that reads every key, including its own."""

    def __init__(self, name, writes, function):
        self._name, self._writes, self.function = name, {writes}, function

    name = property(lambda self: self._name)
    requires = property(lambda self: {"x1", "x2"})
    provides = property(lambda self: self._writes)

    def execute(self, ctx):
        """Publish this component's key."""
        (write,) = self._writes
        ctx[write] = self.function(float(ctx["x1"]), float(ctx["x2"]))


def non_normal(**settings):
    """A convergent cycle whose worst key grows for many sweeps.

    ``x1 <- 0.9 x1 + 60 x2``, ``x2 <- 0.9 x2 + 1e-4 x1 + 1``.  The spectral
    radius is 0.977, so it converges -- on (15000, 25), a long way from the
    seed, which is why x1 moves further every sweep on the way there.
    """
    settings.setdefault("atol", 1e-6)
    settings.setdefault("rtol", 1e-8)
    settings.setdefault("max_iterations", 2000)
    return (
        Twin(**settings)
        .add(Coupled("a", "x1", lambda x1, x2: 0.9 * x1 + 60.0 * x2))
        .add(Coupled("b", "x2", lambda x1, x2: 0.9 * x2 + 1e-4 * x1 + 1.0))
    )


class Leg(Component):
    """One half of a cycle: ``out <- gain * in + shift``."""

    def __init__(self, name, reads, writes, gain, shift):
        self._name, self._reads, self._writes = name, {reads}, {writes}
        self.gain, self.shift = gain, shift
        self.calls = 0

    name = property(lambda self: self._name)
    requires = property(lambda self: self._reads)
    provides = property(lambda self: self._writes)

    def execute(self, ctx):
        """Apply the affine map."""
        self.calls += 1
        (read,), (write,) = self._reads, self._writes
        ctx[write] = self.gain * float(ctx[read]) + self.shift


def cycle(gain_a=0.97, gain_b=0.99, **settings):
    """A cycle, its counting leg, and where it actually sits."""
    leg = Leg("a", "q", "p", gain_a, 0.1)
    settings.setdefault("max_iterations", 5000)
    twin = (
        Twin(**settings).add(leg).add(Leg("b", "p", "q", gain_b, 0.2))
    )
    exact = (gain_a * 0.2 + 0.1) / (1.0 - gain_a * gain_b)
    return twin, leg, exact


class TestTheCriterion:
    """What the tolerance buys under each one."""

    def test_a_residual_test_stops_short_on_a_slow_group(self) -> None:
        """The measurement behind the option: 1e-8 asked, 1e-7 delivered."""
        twin, _, exact = cycle()
        reached = twin.run({"p": 0.0, "q": 0.0})["p"]
        assert abs(reached - exact) / exact > 20 * twin.rtol

    def test_the_estimate_delivers_the_tolerance(self) -> None:
        """Which is the whole point of asking for it."""
        twin, _, exact = cycle(criterion=ESTIMATE)
        reached = twin.run({"p": 0.0, "q": 0.0})["p"]
        assert abs(reached - exact) / exact < 2 * twin.rtol

    def test_it_costs_sweeps_only_where_it_is_needed(self) -> None:
        """A fast group's correction is small, so it never costs sweeps.

        It may save one: at a rate of 0.25 the estimated error is a third
        of the residual, so the group may stop a little sooner -- and still
        lands inside the tolerance, which is the point.
        """
        slow_residual, slow_estimate = [], []
        for criterion, taken in (
            (RESIDUAL, slow_residual), (ESTIMATE, slow_estimate)
        ):
            twin, leg, _ = cycle(criterion=criterion)
            twin.run({"p": 0.0, "q": 0.0})
            taken.append(leg.calls)

        fast = {}
        for criterion in (RESIDUAL, ESTIMATE):
            twin, leg, _ = cycle(0.5, 0.5, criterion=criterion)
            twin.run({"p": 0.0, "q": 0.0})
            fast[criterion] = leg.calls

        assert slow_estimate[0] > slow_residual[0]
        assert slow_estimate[0] < 2 * slow_residual[0]
        assert fast[ESTIMATE] <= fast[RESIDUAL]

    def test_an_unknown_criterion_is_rejected(self) -> None:
        """Naming what is allowed."""
        with pytest.raises(ValueError, match="estimate"):
            Twin(criterion="residuals")

    def test_it_is_checked_again_per_solve(self) -> None:
        """Otherwise a typo assigned later silently reverts the choice."""
        twin, _, _ = cycle()
        twin.criterion = "residuals"
        with pytest.raises(ValueError, match="estimate"):
            twin.run({"p": 0.0, "q": 0.0})


class TestDivergence:
    """Stopping something that is getting worse."""

    def test_it_stops_early_and_says_so(self) -> None:
        """Rather than burning the whole iteration budget."""
        twin, leg, _ = cycle(-1.05, 1.0, max_iterations=400)
        with pytest.raises(DivergenceError) as caught:
            twin.run({"p": 0.0, "q": 0.0})
        assert leg.calls < 20
        assert "diverged" in str(caught.value)
        assert "1.05" in str(caught.value)
        assert "relaxation" in str(caught.value)

    def test_it_is_a_convergence_error(self) -> None:
        """So existing handling still catches it."""
        twin, _, _ = cycle(-1.05, 1.0, max_iterations=400)
        with pytest.raises(ConvergenceError):
            twin.run({"p": 0.0, "q": 0.0})

    def test_growth_is_judged_unnormalised(self) -> None:
        """The bug this was written against.

        The normalised error divides the change by the value, and in a
        divergent run both grow together -- so the normalised ratio sits at
        exactly 1.0 and exponential blow-up looks merely stuck.
        """
        progress = Progress(patience=3)
        for step in range(6):
            # Change and value both grow: normalised score stays flat.
            progress.observe(1.0, 0.2 * 1.05 ** step)
        assert progress.diverging
        assert progress.growth == pytest.approx(1.05, rel=1e-6)
        # The score never moved, so on that alone this looks merely stuck.
        assert progress.rate == pytest.approx(1.0)

    def test_a_transient_does_not_trip_it(self) -> None:
        """Growth for a few sweeps then convergence is not divergence."""
        progress = Progress(patience=10)
        for change in (0.1, 0.2, 0.4, 0.8, 1.6, 0.5, 0.1, 0.01):
            progress.observe(change, change)
        assert not progress.diverging

    def test_a_converging_group_is_never_called_divergent(self) -> None:
        """End to end, on the slow cycle."""
        twin, _, _ = cycle()
        twin.run({"p": 0.0, "q": 0.0})

    def test_growth_towards_a_distant_answer_is_not_divergence(self) -> None:
        """Growth alone was enough, and this run is converging.

        The score comes down every sweep while the raw change climbs, which
        is what a key heading for a fixed point far from its seed does.
        """
        progress = Progress(patience=3)
        for step in range(8):
            progress.observe(100.0 * 0.5 ** step, 0.2 * 1.05 ** step)
        assert not progress.diverging

    def test_a_non_normal_cycle_still_converges(self) -> None:
        """End to end: this used to raise after eleven sweeps."""
        result = non_normal().run({"x1": 0.0, "x2": 0.0})
        assert result["x1"] == pytest.approx(15000.0, rel=1e-6)
        assert result["x2"] == pytest.approx(25.0, rel=1e-6)

    def test_it_converges_under_jacobi_too(self) -> None:
        """The sweep order is not what the heuristic was tripping on."""
        result = non_normal(sweep=JACOBI).run({"x1": 0.0, "x2": 0.0})
        assert result["x1"] == pytest.approx(15000.0, rel=1e-6)
        assert result["x2"] == pytest.approx(25.0, rel=1e-6)

    def test_a_growing_score_still_diverges(self) -> None:
        """Growth with the score getting worse is the real thing."""
        progress = Progress(patience=3)
        for step in range(6):
            progress.observe(1.0 * 1.05 ** step, 0.2 * 1.05 ** step)
        assert progress.diverging


class TestTheMessage:
    """What a failed solve tells you."""

    def test_it_projects_the_sweeps_still_needed(self) -> None:
        """Actionable, where a bare iteration count is not."""
        twin, _, _ = cycle(0.999, 0.9999, max_iterations=60)
        with pytest.raises(ConvergenceError) as caught:
            twin.run({"p": 0.0, "q": 0.0})
        message = str(caught.value)
        assert "observed rate" in message
        assert "more sweeps" in message

    def test_it_is_unchanged_without_a_history(self) -> None:
        """One sweep says nothing about a rate."""
        error = ConvergenceError(
            group_names=["a"], iterations=1, residual=5.0
        )
        assert "observed rate" not in str(error)


class TestTheRateIsScaleFree:
    """Why the rate is measured on the score and not the raw change."""

    def test_a_hand_over_is_not_a_change_of_rate(self) -> None:
        """The failure this is written against.

        Measured on the raw change, a worst key handing over from a 1e6
        scale to a 1 scale reads as a rate of 0.015 rather than the 0.3
        the group is actually managing -- and the estimate, which is what
        `criterion="estimate"` stops on, goes optimistic by 28x.
        """
        raw = Progress()
        for change in (1e6, 3e5, 9e4, 2.7e4, 1.0, 0.99):
            raw.observe(1.0, change)
        assert raw.growth is not None and raw.growth < 0.05

        scored = Progress()
        # The same run, scored: each key's change over its own allowance,
        # so the hand-over is invisible and the rate is the real one.
        for score in (1.0, 0.3, 0.09, 0.027, 0.0081, 0.00243):
            scored.observe(score, score)
        assert scored.rate == pytest.approx(0.3, rel=1e-6)
        assert scored.estimate == pytest.approx(0.00243 * 0.3 / 0.7, rel=1e-6)

    def test_the_two_rates_are_reported_separately(self) -> None:
        """One extrapolates, the other diagnoses."""
        progress = Progress()
        progress.observe(1.0, 100.0)
        progress.observe(0.5, 200.0)
        assert progress.rate == pytest.approx(0.5)
        assert progress.growth == pytest.approx(2.0)


class TestProgress:
    """The residual history, on its own."""

    def test_the_rate_is_a_geometric_mean(self) -> None:
        """The per-sweep factor whose repetition gives the same reduction."""
        progress = Progress(window=2)
        for change in (1.0, 0.5, 0.125):
            progress.observe(change, change)
        # Ratios 0.5 and 0.25; their geometric mean is 0.3536.
        assert progress.rate == pytest.approx(0.125 ** 0.5)

    def test_the_estimate_sums_the_steps_still_to_come(self) -> None:
        """error * r / (1 - r), which is where the factor of 24 came from."""
        progress = Progress(window=1)
        progress.observe(1.0, 1.0)
        progress.observe(0.5, 0.5)
        assert progress.rate == pytest.approx(0.5)
        assert progress.estimate == pytest.approx(0.5)

    def test_there_is_no_estimate_without_a_rate(self) -> None:
        """The first sweep has nothing to compare against."""
        progress = Progress()
        progress.observe(3.0, 3.0)
        assert progress.rate is None
        assert progress.estimate == 3.0

    def test_a_non_contracting_rate_has_no_finite_estimate(self) -> None:
        """There is no fixed point in sight to measure a distance to."""
        progress = Progress(window=1)
        progress.observe(1.0, 1.0)
        progress.observe(2.0, 2.0)
        assert progress.estimate == float("inf")

    def test_the_projection_is_none_when_it_cannot_be_made(self) -> None:
        """No rate, no contraction, or already there."""
        progress = Progress()
        assert progress.remaining() is None
        progress.observe(0.5, 0.5)
        assert progress.remaining() is None

    def test_the_projection_counts_the_sweeps(self) -> None:
        """Halving from 8 reaches 1 in three more."""
        progress = Progress(window=1)
        progress.observe(16.0, 16.0)
        progress.observe(8.0, 8.0)
        assert progress.remaining() == pytest.approx(3.0)

    def test_its_settings_are_checked(self) -> None:
        """Zero of either would mean nothing."""
        with pytest.raises(ValueError, match="window"):
            Progress(window=0)
        with pytest.raises(ValueError, match="patience"):
            Progress(patience=0)
