"""One-group cross sections, whose eigenvalue and steady flux are exact.

In one group the fission operator is rank one and within-group scatter
cancels from both sides of the balance, so both the criticality eigenvalue
and the subcritical fixed-source flux have textbook closed forms.
"""

from __future__ import annotations

import numpy as np

from dt_tools import Twin
from dt_tools.components import U235_THERMAL_6GROUP
from dt_tools.components.multigroup import (
    MultigroupBalance,
    MultigroupCrossSections,
    MultigroupKinetics,
)
from dt_tools.components.parameters import Function

from tests.reference.kinetics import BETA

#: The set the multigroup chapters are written against, cm^-1 or cm.
MG_ABSORPTION = 0.08
MG_SCATTER = 0.40
MG_DIFFUSION = 1.1
MG_BUCKLING = 0.0035
MG_NU_FISSION = 0.070
#: Production for the criticality tests, which puts ``k`` just above one.
MG_CRITICAL_NU_FISSION = 0.0838
#: Fixed source density, 1/cm^3-s, and the one-group neutron speed, cm/s.
MG_SOURCE = 1.0e10
MG_VELOCITY = 2.2e5


def one_group_set(nu_fission: float = MG_NU_FISSION,
                  absorption: float = MG_ABSORPTION,
                  scatter: float = MG_SCATTER,
                  diffusion: float = MG_DIFFUSION,
                  buckling: float = MG_BUCKLING) -> MultigroupCrossSections:
    """A one-group set, so ``k`` has the textbook closed form.

    Args:
        nu_fission: Production cross section, 1/cm.
        absorption: Absorption cross section, 1/cm.
        scatter: Within-group scatter, which must not change ``k``.
        diffusion: Diffusion coefficient, cm.
        buckling: Geometric buckling, 1/cm^2.

    Returns:
        The cross-section set.
    """
    return MultigroupCrossSections(
        groups=1,
        total=[absorption + scatter],
        scatter=[[scatter]],
        nu_fission=[nu_fission],
        chi=[1.0],
        diffusion=[diffusion],
        buckling=buckling,
        velocities=[MG_VELOCITY],
    )


def one_group_k(nu_fission: float = MG_NU_FISSION,
                absorption: float = MG_ABSORPTION,
                diffusion: float = MG_DIFFUSION,
                buckling: float = MG_BUCKLING) -> float:
    """``nu_Sigma_f / (Sigma_a + D B^2)``.

    Self-scatter cancels out of the balance, leaving absorption and leakage
    as the only losses.
    """
    return nu_fission / (absorption + diffusion * buckling)


def solve_k(normalisation: float | None = None, **kwargs) -> float:
    """``k`` from the set, through the component's own route.

    Args:
        normalisation: Flux normalisation, if it is being varied.
        **kwargs: Passed to :func:`one_group_set`.

    Returns:
        ``k_eff``.
    """
    # The component's own default is a sentinel, not a number, so the
    # keyword is left off entirely rather than passed as None.
    extra = {} if normalisation is None else {"normalisation": normalisation}
    component = MultigroupBalance(one_group_set(**kwargs), **extra)
    ctx: dict = {}
    component.execute(ctx)
    return float(ctx["k_eff"])


def driven_one_group() -> MultigroupCrossSections:
    """The set, with absorption taken from ``sig_a`` in the context.

    Self-scatter, diffusion, buckling and production are fixed, so one
    component can be marched between two cross-section states.
    """
    return MultigroupCrossSections(
        groups=1,
        total=Function(
            lambda ctx: np.array([ctx["sig_a"] + MG_SCATTER]), {"sig_a"}
        ),
        scatter=[[MG_SCATTER]],
        nu_fission=[MG_NU_FISSION],
        chi=[1.0],
        diffusion=[MG_DIFFUSION],
        buckling=MG_BUCKLING,
        velocities=[MG_VELOCITY],
    )


def driven_kinetics(absorption: float) -> MultigroupKinetics:
    """The transient component, committed at the equilibrium for *absorption*."""
    return MultigroupKinetics(
        driven_one_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
        source=MG_SOURCE, power_key=None,
    ).equilibrium({"sig_a": absorption})


def fixed_source_flux(absorption: float) -> float:
    """``phi = S / (Sigma_a + D B^2 - nu_Sigma_f)``, the subcritical flux.

    The one-group fixed-source balance with self-scatter cancelled.  There
    is no eigenvalue here: below critical the source pins the amplitude, and
    the flux diverges as the denominator closes on zero.

    Args:
        absorption: Absorption cross section, 1/cm.

    Returns:
        The steady total flux, 1/cm^2-s.
    """
    return MG_SOURCE / (
        absorption + MG_DIFFUSION * MG_BUCKLING - MG_NU_FISSION
    )


def prompt_rate(absorption: float) -> float:
    """``v (Sigma_a + D B^2 - (1-beta) nu_Sigma_f)``, the prompt rate, 1/s.

    The prompt collapse after a step in absorption is the flux equation
    with the delayed source held: within-group scatter cancels, as it does
    in the steady balance, leaving removal, leakage and the prompt fission
    return.

    Args:
        absorption: Absorption cross section, 1/cm.

    Returns:
        The rate, 1/s; its reciprocal is the prompt time constant.
    """
    return MG_VELOCITY * (
        absorption + MG_DIFFUSION * MG_BUCKLING
        - (1.0 - BETA) * MG_NU_FISSION
    )


def march_flux(kinetics, schedule, dt: float) -> np.ndarray:
    """Integrate over an absorption schedule, returning the group-1 flux.

    Args:
        kinetics: The component, already committed to a state.
        schedule: Absorption cross section per step, 1/cm.
        dt: Step size, s.

    Returns:
        The flux trace, one entry per step.
    """
    twin = Twin().add(kinetics)
    schedule = np.asarray(schedule, dtype=float)
    trace = np.empty(len(schedule))
    for index, absorption in enumerate(schedule):
        twin.step({"sig_a": float(absorption), "dt": dt})
        trace[index] = kinetics.flux[0]
    return trace
