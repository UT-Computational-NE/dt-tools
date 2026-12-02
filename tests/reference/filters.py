"""Closed forms for the scalar Kalman recursion in ``dt_tools.core.filters``.

``ScalarKalman`` implements the constant model -- transition ``F`` and
observation ``H`` both one by default, i.e. a random walk observed
directly::

    predict   x' = F x           P' = F P F + Q
    update    K  = P' H / (H P' H + R)
              x  = x' + K (z - H x')
              P  = (1 - K H) P'

Everything below is written for ``F = H = 1``, which is the case every test
in ``tests/test_component_verification.py`` exercises; nothing here needs
the general ``F``/``H`` form the class also supports.

The posterior variance recursion does not depend on the measurements at
all -- only on ``Q``, ``R`` and ``P0`` -- so both the sequence and its fixed
point can be written down and solved for directly.  Nothing here may import
matplotlib or pytest.
"""

from __future__ import annotations

import numpy as np

#: The filter the Kalman closed-form tests run, shared with the report.
KALMAN_PROCESS, KALMAN_MEASUREMENT, KALMAN_INITIAL = 1e-2, 0.25, 1.0
#: The filter, and the length, of the step-response test.
STEP_PROCESS, STEP_MEASUREMENT, STEP_STEPS = 0.05, 0.5, 12


def kalman_variance_step(variance: float, process_variance: float,
                         measurement_variance: float) -> float:
    """One posterior-variance update, ``F = H = 1``.

    Args:
        variance: The previous posterior variance, ``P``.
        process_variance: ``Q``.
        measurement_variance: ``R``.

    Returns:
        The next posterior variance.
    """
    predicted = variance + process_variance
    gain = predicted / (predicted + measurement_variance)
    return (1.0 - gain) * predicted


def kalman_variance_sequence(initial_variance: float, process_variance: float,
                             measurement_variance: float,
                             steps: int) -> np.ndarray:
    """``P_0 .. P_steps``, by iterating the recursion from ``P_0``.

    ``P_0`` is *not* updated by the recursion: it is the variance the code
    carries after its first sample, which ``ScalarKalman`` initialises
    straight from the measurement without touching the variance at all.
    Every entry after that is one application of :func:`kalman_variance_step`.

    Args:
        initial_variance: ``P_0``, the variance held after the first sample.
        process_variance: ``Q``.
        measurement_variance: ``R``.
        steps: How many further recursion steps to take.

    Returns:
        An array of ``steps + 1`` variances, ``[P_0, ..., P_steps]``.
    """
    variances = [float(initial_variance)]
    for _ in range(steps):
        variances.append(kalman_variance_step(
            variances[-1], process_variance, measurement_variance
        ))
    return np.array(variances)


def kalman_fixed_point(process_variance: float,
                       measurement_variance: float) -> float:
    """The posterior fixed point ``P*``.

    Solves ``P = (P+Q) R / (P+Q+R)``, which rearranges to the quadratic
    ``P^2 + Q P - Q R = 0``, whose positive root is

        P* = (-Q + sqrt(Q^2 + 4 Q R)) / 2 .

    Args:
        process_variance: ``Q``.
        measurement_variance: ``R``.

    Returns:
        ``P*``.
    """
    q, r = float(process_variance), float(measurement_variance)
    return (-q + np.sqrt(q * q + 4.0 * q * r)) / 2.0


def kalman_steady_gain(process_variance: float,
                       measurement_variance: float) -> float:
    """The steady-state Kalman gain, ``K* = (P*+Q) / (P*+Q+R)``.

    This is the gain the recursion applies once the variance has settled at
    :func:`kalman_fixed_point` -- the derivative of the estimate update with
    respect to the measurement, at the fixed point.

    Args:
        process_variance: ``Q``.
        measurement_variance: ``R``.

    Returns:
        ``K*``.
    """
    p_star = kalman_fixed_point(process_variance, measurement_variance)
    predicted = p_star + process_variance
    return predicted / (predicted + measurement_variance)


def kalman_estimate_sequence(measurements, process_variance: float,
                             measurement_variance: float,
                             initial_variance: float) -> np.ndarray:
    """The scalar recursion, written out longhand, matching the code exactly.

    Args:
        measurements: The measurement stream, ``z_1, z_2, ...``.
        process_variance: ``Q``.
        measurement_variance: ``R``.
        initial_variance: ``P`` before the first sample.

    Returns:
        The estimate after each measurement.
    """
    estimate = None
    variance = float(initial_variance)
    out = []
    for z in measurements:
        z = float(z)
        if estimate is None:
            estimate = z
        else:
            predicted_variance = variance + process_variance
            gain = predicted_variance / (predicted_variance + measurement_variance)
            estimate = estimate + gain * (z - estimate)
            variance = (1.0 - gain) * predicted_variance
        out.append(estimate)
    return np.array(out)


def kalman_step_response(process_variance: float, measurement_variance: float,
                         steps: int) -> np.ndarray:
    """The exact response to a unit step, once the gain is at steady state.

    Assumes the filter is already sitting at its posterior fixed point with
    an estimate of exactly zero -- which is what feeding a single
    zero-valued measurement into a filter constructed with
    ``initial_variance = kalman_fixed_point(...)`` gives, since the first
    sample sets the estimate to the measurement without touching the
    variance at all.  Every gain from then on is the constant ``K*``, so the
    response to a subsequent unit measurement is the deterministic geometric
    approach

        x_k = 1 - (1 - K*)^k .

    Args:
        process_variance: ``Q``.
        measurement_variance: ``R``.
        steps: How many post-step measurements to give the sequence for.

    Returns:
        ``x_1 .. x_steps``.
    """
    gain = kalman_steady_gain(process_variance, measurement_variance)
    k = np.arange(1, steps + 1)
    return 1.0 - (1.0 - gain) ** k
