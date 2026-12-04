"""Point kinetics: the closed forms, the component and the march.

The exact solutions live here so that ``test_verification.py``,
``test_transitions.py`` and the report all check the same reference rather
than three hand-copies of it.
"""

from __future__ import annotations

import numpy as np

from dt_tools.components import (
    KineticsParameters,
    PointKinetics,
    U235_THERMAL_6GROUP,
)

#: The parameters the benchmarks are written against: typical thermal-core
#: values, not any one reactor's.
BETA = 0.0070
GENERATION = 46e-6
SOURCE = 0.15

FRACTIONS = np.asarray(U235_THERMAL_6GROUP.fractions, dtype=float)
DECAY = np.asarray(U235_THERMAL_6GROUP.decay_constants, dtype=float)


def kinetics_matrix(reactivity: float) -> np.ndarray:
    """The point kinetics generator ``A`` in ``dx/dt = A x + S``.

    Row 0 is the neutron balance, ``((rho - beta)/Lambda) n + sum_i
    lambda_i C_i``; row *i+1* is the precursor balance ``(beta_i/Lambda) n -
    lambda_i C_i``.

    Args:
        reactivity: Delta-k/k, absolute.

    Returns:
        A ``(groups + 1, groups + 1)`` array.
    """
    groups = len(FRACTIONS)
    matrix = np.zeros((groups + 1, groups + 1))
    matrix[0, 0] = (reactivity - BETA) / GENERATION
    matrix[0, 1:] = DECAY
    matrix[1:, 0] = FRACTIONS * BETA / GENERATION
    matrix[1:, 1:] = -np.diag(DECAY)
    return matrix


def kinetics_exact(reactivity: float, start: np.ndarray, seconds: float,
                   source: float = 0.0) -> np.ndarray:
    """The exact solution of the point kinetics equations at constant rho.

    With ``A`` constant the system is linear, so

        x(t) = exp(A t) (x0 + A^-1 S) - A^-1 S

    and ``exp(A t)`` follows from the eigendecomposition.  This is the
    analytic solution, evaluated to machine precision -- not another
    integrator.

    Args:
        reactivity: Delta-k/k, held constant.
        start: Initial state, power then precursors.
        seconds: How far to propagate.
        source: Neutron source, in the power's units.

    Returns:
        The state at *seconds*.
    """
    matrix = kinetics_matrix(reactivity)
    forcing = np.zeros(len(start))
    forcing[0] = source
    offset = np.linalg.solve(matrix, forcing)
    values, vectors = np.linalg.eig(matrix)
    weights = np.linalg.solve(vectors, start + offset)
    return np.real(vectors @ (np.exp(values * seconds) * weights)) - offset


def critical_state(power: float) -> np.ndarray:
    """Power and precursors in balance at zero reactivity.

    ``dC_i/dt = 0`` gives ``C_i = beta_i n / (lambda_i Lambda)``.

    Args:
        power: Neutron population.

    Returns:
        The state vector.
    """
    return np.concatenate(
        [[power], FRACTIONS * BETA * power / (DECAY * GENERATION)]
    )


def precursor_balance(power: float) -> np.ndarray:
    """``C_i = beta_i n / (lambda_i Lambda)`` at a given power."""
    return FRACTIONS * BETA * power / (DECAY * GENERATION)


def source_equilibrium(reactivity: float) -> float:
    """``n = -S Lambda / rho``, the source-driven steady power.

    Setting every derivative to zero gives ``C_i = beta_i n/(lambda_i
    Lambda)``, and substituting that into the neutron balance cancels the
    whole delayed term: ``(rho/Lambda) n + S = 0``.  So the equilibrium
    power does not depend on the group structure at all -- not on the
    fractions, not on the decay constants -- which is what makes it worth
    testing against.

    Args:
        reactivity: Delta-k/k, negative.

    Returns:
        The steady power.
    """
    return -SOURCE * GENERATION / reactivity


def inhour(reactivity: float) -> float:
    """The asymptotic rate ``omega`` solving the inhour equation.

    Taken as the largest real eigenvalue of the generator, which is what
    the inhour equation's dominant root is.

    Args:
        reactivity: Delta-k/k.

    Returns:
        The rate, 1/s.
    """
    return float(np.max(np.real(np.linalg.eigvals(kinetics_matrix(reactivity)))))


def point_kinetics(source: float = 0.0) -> PointKinetics:
    """A bare point-kinetics component at the benchmark parameters.

    Args:
        source: External neutron source, in the power's units.

    Returns:
        The component, uncommitted.
    """
    return PointKinetics(
        KineticsParameters(
            U235_THERMAL_6GROUP, beta_eff=BETA,
            generation_time=GENERATION, source=source,
        ),
        efold_limit=None,
    )


def source_kinetics(reactivity: float) -> PointKinetics:
    """A subcritical reactor held up by its source, at equilibrium."""
    return point_kinetics(SOURCE).equilibrium(reactivity)


def march_kinetics(component, reactivity, dt: float,
                   steps: int | None = None) -> np.ndarray:
    """Integrate at a fixed step, returning the power after every step.

    Args:
        component: The kinetics component, already committed to a state.
        reactivity: One value held for *steps* steps, or a schedule.
        dt: Step size, s.
        steps: How many steps, when *reactivity* is a single value.

    Returns:
        The power trace, one entry per step.
    """
    if np.ndim(reactivity) == 0:
        schedule = np.full(int(steps), float(reactivity))
    else:
        schedule = np.asarray(reactivity, dtype=float)
    trace = np.empty(len(schedule))
    ctx: dict = {"dt": dt}
    for index, rho in enumerate(schedule):
        ctx["rho_total"] = float(rho)
        component.execute(ctx)
        component.finalize_step(ctx)
        trace[index] = ctx["power"]
    return trace
