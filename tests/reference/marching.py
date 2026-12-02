"""Marching and fitting helpers shared by the suites and the report figures.

Numpy and dt_tools only: the report's figures and the tests that assert on
them must be driven by the same code, so nothing here may depend on
matplotlib or on pytest.
"""

from __future__ import annotations

import numpy as np

from dt_tools.core.rates import Rate


def observed_order(sizes, errors) -> float:
    """Observed convergence order: the least-squares slope on log--log.

    Args:
        sizes: Step sizes or cell widths -- the quantity being refined, not
            a cell count, so that the slope is the order itself.
        errors: The matching errors.

    Returns:
        The slope.
    """
    return float(
        np.polyfit(np.log(np.asarray(sizes, dtype=float)),
                   np.log(np.asarray(errors, dtype=float)), 1)[0]
    )


def error_ratios(errors) -> list[float]:
    """Coarse-over-fine error ratios, one per refinement."""
    errors = np.asarray(errors, dtype=float)
    return [float(coarse / fine) for coarse, fine in zip(errors, errors[1:])]


def relaxation_time(generator: np.ndarray) -> float:
    """The slowest relaxation time of a linear system, analytically.

    A transition between two steady states of ``dx/dt = A x + S`` decays at
    the eigenvalues of ``A``; the approach is governed by the slowest of
    them, so ``1 / min |Re lambda|`` over the decaying modes is the time
    constant the transient must be seen to have.

    Args:
        generator: The system matrix.

    Returns:
        The time constant, seconds.
    """
    real = np.real(np.linalg.eigvals(generator))
    decaying = -real[real < -1e-30]
    return float(1.0 / decaying.min())


def log_slope(times, values) -> float:
    """The exponential rate of *values*, by regression on their logarithm."""
    return float(np.polyfit(np.asarray(times, dtype=float),
                            np.log(np.asarray(values, dtype=float)), 1)[0])


def decay_rate(times, values, target: float, *, after: float = 0.0,
               band: tuple[float, float] = (1.0, 0.0)) -> float:
    """The rate at which a trace approaches *target*, fitted.

    Args:
        times: Sample times.
        values: The trace.
        target: The value being approached.
        after: Ignore samples before this time, so that faster modes are
            out of the window.
        band: Keep samples whose residual lies between these fractions of
            the largest residual in the window.  The lower bound is what
            keeps the double-precision floor out of the fit.

    Returns:
        The positive decay rate, 1/s.
    """
    times = np.asarray(times, dtype=float)
    residual = np.abs(np.asarray(values, dtype=float) - target)
    window = times >= after
    largest = residual[window].max()
    keep = (window & (residual <= band[0] * largest)
            & (residual >= band[1] * largest) & (residual > 0.0))
    return -log_slope(times[keep], residual[keep])


def crossing_time(times, values, fraction: float = 1.0 - 1.0 / np.e) -> float:
    """When a trace first covers *fraction* of its total excursion.

    Args:
        times: Sample times.
        values: The trace.
        fraction: How much of the way, 1 - 1/e by default.

    Returns:
        The time, by linear interpolation between samples.
    """
    values = np.asarray(values, dtype=float)
    start, end = values[0], values[-1]
    if end == start:
        return float("nan")
    covered = (values - start) / (end - start)
    index = int(np.argmax(covered >= fraction))
    if index == 0:
        return float(times[0])
    span = covered[index] - covered[index - 1]
    weight = 0.0 if span == 0 else (fraction - covered[index - 1]) / span
    return float(times[index - 1] + weight * (times[index] - times[index - 1]))


def staged_march(step, stages):
    """March a component over several step sizes, on one time axis.

    A transient with widely separated timescales cannot be followed at a
    single step size: too coarse and the fast stage has finished before the
    first sample, too fine and the slow stage is out of reach.  So the same
    transient is marched in stages, coarsening as it settles, and the times
    are accumulated.

    Args:
        step: ``step(dt, count) -> array`` of the quantity per step.
        stages: ``(dt, count)`` pairs, in order.

    Returns:
        ``(times, values)``.
    """
    times, values, clock = [], [], 0.0
    for dt, count in stages:
        block = np.asarray(step(dt, count), dtype=float)
        times.append(clock + np.arange(1, len(block) + 1) * dt)
        values.append(block)
        clock = times[-1][-1]
    return np.concatenate(times), np.concatenate(values)


def rate_firing_steps(interval: float, dt: float, steps: int) -> list[int]:
    """The steps a :class:`~dt_tools.core.rates.Rate` fires on.

    Args:
        interval: The rate's interval, s.
        dt: The step size, s.
        steps: How many steps to run.

    Returns:
        The firing steps, counted from one.
    """
    rate = Rate(interval=interval)
    last, fired = None, []
    for step in range(1, steps + 1):
        clock = step * dt
        if rate.due(step, clock, last):
            fired.append(step)
            last = rate.ran(step, clock, last)
    return fired
