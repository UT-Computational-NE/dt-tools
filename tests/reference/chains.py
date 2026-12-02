"""Decay-chain closed forms: pure decay, two-nuclide Bateman, saturation."""

from __future__ import annotations

import numpy as np

from dt_tools.components.bateman import (
    ChainBatemanComponent,
    DecayChain,
    Nuclide,
    Transition,
)

#: A parent and its daughter, with half-lives of 60 s and 200 s.
LAMBDA_A = float(np.log(2.0) / 60.0)
LAMBDA_B = float(np.log(2.0) / 200.0)
PAIR_START = 1.0e12

#: A fission product removed by decay and by capture, at power.
X_DECAY = 2.1e-5
X_CAPTURE = 2.65e-18
X_YIELD = 0.0663
X_FISSION = 0.13


class _Pair(ChainBatemanComponent):
    """A two-nuclide decay chain."""

    name = "pair"


class _Single(ChainBatemanComponent):
    """One nuclide, fed by fission."""

    name = "single"


def pair_chain() -> DecayChain:
    """``a -> b``, both decaying, no flux."""
    return DecayChain(
        [Nuclide("a", decay_constant=LAMBDA_A),
         Nuclide("b", decay_constant=LAMBDA_B)],
        [Transition("a", "b")],
        fission_xs=0.0,
    )


def pair_component(start: float = PAIR_START) -> ChainBatemanComponent:
    """The pair, with all of the inventory in the parent."""
    return _Pair(pair_chain(), {"a": float(start), "b": 0.0})


def pure_decay(seconds: float, start: float = PAIR_START) -> float:
    """``N_a = N_a(0) exp(-lambda_a t)``."""
    return start * float(np.exp(-LAMBDA_A * seconds))


def bateman_daughter(seconds: float, start: float = PAIR_START) -> float:
    """``N_b = N_a(0) la/(lb - la) (exp(-la t) - exp(-lb t))``.

    The classical Bateman solution for a daughter that starts empty.

    Args:
        seconds: Elapsed time.
        start: Initial parent inventory.

    Returns:
        The daughter inventory.
    """
    return start * LAMBDA_A / (LAMBDA_B - LAMBDA_A) * float(
        np.exp(-LAMBDA_A * seconds) - np.exp(-LAMBDA_B * seconds)
    )


def saturating_chain(nuclide: str = "x") -> DecayChain:
    """One nuclide, fed by fission and removed by decay and capture.

    Args:
        nuclide: Name to give it.

    Returns:
        The chain.
    """
    return DecayChain(
        [Nuclide(nuclide, decay_constant=X_DECAY, absorption_xs=X_CAPTURE,
                 fission_yield=X_YIELD)],
        [],
        fission_xs=X_FISSION,
    )


def saturating_component(nuclide: str = "x") -> ChainBatemanComponent:
    """The saturating chain, started empty.

    Args:
        nuclide: Name to give the single nuclide.

    Returns:
        The component.
    """
    return _Single(saturating_chain(nuclide), {nuclide: 0.0})


def removal_rate(flux: float) -> float:
    """``lambda + sigma phi``, the total removal rate, 1/s."""
    return X_DECAY + X_CAPTURE * flux


def saturation_equilibrium(flux: float) -> float:
    """``N_inf = gamma Sigma_f phi / (lambda + sigma phi)``."""
    return X_YIELD * X_FISSION * flux / removal_rate(flux)


def saturation(flux: float, seconds: float) -> float:
    """``N = N_inf (1 - exp(-(lambda + sigma phi) t))``.

    Nonlinear in the flux -- ``N_inf`` saturates while the source keeps
    rising -- so an ensemble driven by the mean flux gives a different
    answer from one driven member by member.

    Args:
        flux: Constant flux, 1/cm^2-s.
        seconds: Elapsed time.

    Returns:
        The inventory.
    """
    return saturation_equilibrium(flux) * float(
        1.0 - np.exp(-removal_rate(flux) * seconds)
    )


def march_chain(component, flux: float, dt: float, steps: int) -> dict:
    """March a chain component at constant flux.

    Args:
        component: The chain component.
        flux: Constant flux, 1/cm^2-s.
        dt: Step size, s.
        steps: How many steps.

    Returns:
        The context after the last step.
    """
    ctx = {"flux": float(flux), "dt": float(dt)}
    for _ in range(int(steps)):
        component.execute(ctx)
        component.finalize_step(ctx)
    return ctx
