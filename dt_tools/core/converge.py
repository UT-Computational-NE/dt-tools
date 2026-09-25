"""What a sweep's residual says about the answer.

A Gauss-Seidel or Jacobi sweep is a map ``G``, and the change it makes to
the group's exchanged keys is the residual of the fixed-point problem,
``F(x) = G(x) - x``.  That residual is what
:func:`~dt_tools.core.twin._convergence_metric` scores, and it is not the
same thing as the distance to the answer.

For a contraction of rate *r* the two differ by a factor ``r / (1 - r)``:

======  =================  ==============================================
r       error / residual
======  =================  ==============================================
0.25    0.33               a residual test is conservative
0.96    24                 ask for 1e-8, get 2.4e-7
0.99    99                 ask for 1e-8, get 1e-6
======  =================  ==============================================

The rate is observable -- successive residuals give it -- so the correction
is available for the asking.  :class:`Progress` tracks it, and
``Twin(criterion="estimate")`` converges on the corrected figure instead of
the raw one.  It costs 20-30% more sweeps where the coupling is strong and
nothing where it is not, because a small rate makes a small correction.

The same rate answers two other questions a stuck model raises: whether the
iteration is growing rather than shrinking, and how many more sweeps it
would need at the rate it is managing.
"""

from __future__ import annotations

import math

#: Converge when the sweep's residual is within tolerance.  Conservative
#: for a fast iteration, optimistic for a slow one.
RESIDUAL = "residual"
#: Converge when the *estimated distance to the fixed point* is within
#: tolerance, which is the residual corrected by the observed rate.
ESTIMATE = "estimate"
#: What ``Twin.criterion`` accepts.
CRITERIA = (RESIDUAL, ESTIMATE)


def _geometric_mean(ratios: list[float]) -> float | None:
    """The per-sweep factor whose repetition gives the same total change.

    Args:
        ratios: Successive ratios, most recent last.

    Returns:
        Their geometric mean, or None if there are none.
    """
    if not ratios:
        return None
    product = 1.0
    for ratio in ratios:
        product *= max(ratio, 0.0)
    return product ** (1.0 / len(ratios))


class Progress:
    """The residual history of one solve, and what it implies.

    Two numbers per sweep, and two rates measured from them.

    The *score* is the normalised error :func:`_convergence_metric`
    returns -- each key's change over the change allowed for it -- so
    "converged" means below one.  It is what :attr:`estimate` extrapolates,
    and it must be: the score is scale-free, so it stays comparable when
    the worst key hands over from one quantity to another.  Measuring the
    rate on the raw movement instead reads that hand-over as a change of
    rate, and a hand-over from a large-scale key to a small one makes the
    estimate optimistic by whatever the two scales differ by.

    The *change* is the worst key's unnormalised movement, and it decides
    :attr:`diverging` only.  Normalising divides by the value as well, so a
    run whose values are growing exponentially reports a normalised rate of
    exactly one and looks merely stuck rather than divergent.  Growth alone
    is not divergence, though: a key climbing towards a fixed point far
    from where it started moves further every sweep for as long as it takes
    to get there.  :attr:`diverging` needs the score to have stopped
    improving on its best as well.

    One belongs to one solve: a rate measured across two of them describes
    neither.

    Args:
        window: Residual ratios to average the rate over.  More is
            steadier and slower to notice a change; the worst key can move
            between sweeps, so some averaging is needed.
        patience: Consecutive sweeps that both grow and fail to improve
            the score before the iteration is called divergent.  One is
            noise; ten in a row is a direction, and the cost of being wrong
            -- failing a run that would have converged after a transient --
            is worse than the sweeps it saves.

    Raises:
        ValueError: If *window* or *patience* is less than one.
    """

    def __init__(self, window: int = 3, patience: int = 10) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.window = int(window)
        self.patience = int(patience)
        self._errors: list[float] = []
        self._changes: list[float] = []
        self._ratios: list[float] = []
        self._growing = 0
        self._growth: list[float] = []
        self._best_error = math.inf

    def observe(self, error: float, change: float | None = None) -> None:
        """Record one sweep.

        Args:
            error: The normalised score for the sweep just taken.
            change: The worst key's unnormalised movement.  Defaults to the
                score, which is right only when the values are steady.
        """
        change = error if change is None else float(change)
        if self._errors and self._errors[-1] > 0.0:
            self._ratios.append(error / self._errors[-1])
        if self._changes and self._changes[-1] > 0.0:
            growth = change / self._changes[-1]
            self._growth.append(growth)
            # Growth alone is not divergence: values climbing towards a
            # fixed point far from their seed move further every sweep
            # while the score that measures them comes down.  The score
            # must have stopped improving as well -- measured against its
            # best rather than the sweep before, because a divergent
            # oscillation alternates and would reset any per-sweep test
            # every other sweep.
            improved = error < self._best_error
            self._growing = (
                self._growing + 1 if growth > 1.0 and not improved else 0
            )
        self._errors.append(error)
        self._changes.append(change)
        self._best_error = min(self._best_error, error)

    @property
    def error(self) -> float:
        """The last sweep's normalised error, or infinity before any."""
        return self._errors[-1] if self._errors else math.inf

    @property
    def rate(self) -> float | None:
        """The observed contraction rate, or None before it is measurable.

        Measured on the normalised score, so a change of scale is not read
        as a change of rate.  The geometric mean of the last *window*
        ratios, which is the right average for a rate: it is the per-sweep
        factor whose repetition gives the same total reduction.
        """
        return _geometric_mean(self._ratios[-self.window:])

    @property
    def growth(self) -> float | None:
        """The observed rate of the unnormalised change, or None.

        What :attr:`diverging` is judged on, and what an error message
        should quote when the answer is running away rather than settling.
        """
        return _geometric_mean(self._growth[-self.window:])

    @property
    def estimate(self) -> float:
        """Estimated distance to the fixed point, normalised.

        ``error * r / (1 - r)`` for an observed rate *r*, which is the sum
        of the steps still to come if the rate holds.  Falls back to the
        error itself when there is no rate yet, and to infinity when the
        iteration is not contracting -- there is no fixed point in sight to
        estimate a distance to.
        """
        rate = self.rate
        if rate is None:
            return self.error
        if rate >= 1.0:
            return math.inf
        return self.error * rate / (1.0 - rate)

    @property
    def diverging(self) -> bool:
        """Whether the residual has grown *patience* sweeps running.

        Grown *and* not improved on the best normalised score, so a run
        heading for a distant fixed point is not mistaken for one running
        away.
        """
        return self._growing >= self.patience

    def remaining(self, target: float = 1.0) -> float | None:
        """Sweeps still needed at the observed rate.

        Args:
            target: The normalised error to reach.

        Returns:
            The projected count, or None when there is no rate, the rate
            is not contracting, or the target is already met.
        """
        rate = self.rate
        if rate is None or rate >= 1.0 or self.error <= target:
            return None
        return math.log(target / self.error) / math.log(rate)

    def summary(self) -> str:
        """One line on the rate and what it implies, for an error message."""
        rate = self.rate
        if rate is None:
            return ""
        if self.diverging or rate >= 1.0:
            growth = self.growth if self.diverging else rate
            return (
                f"  the residual is growing, rate {growth:.4f} per sweep: "
                "this is not converging. Damp it with relaxation=, or set "
                "acceleration='anderson'"
            )
        remaining = self.remaining()
        estimate = self.estimate
        if remaining is None:
            return f"  observed rate {rate:.4f} per sweep"
        return (
            f"  observed rate {rate:.4f} per sweep: about {remaining:.0f} "
            f"more sweeps to converge, estimated error {estimate:.3e}"
        )
