"""Multigroup closed forms: eigenvalues, steady fluxes and exact transients.

In one group the fission operator is rank one and within-group scatter
cancels from both sides of the balance, so both the criticality eigenvalue
and the subcritical fixed-source flux have textbook closed forms.  Two
groups with down-scatter and no up-scatter keep both: the eigenvalue is
still a ratio, and the fixed-source flux is a 2x2 linear solve.

The time-dependent system is linear at constant cross sections, so it has
an exact solution too -- :func:`multigroup_generator` assembles the
``(G + N)`` generator and :func:`multigroup_exact` propagates it, which
makes the whole transient a benchmark rather than only its endpoints.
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

from tests.reference.kinetics import BETA, DECAY, FRACTIONS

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


def march_spectrum(kinetics, schedule, dt: float,
                   key: str = "sig_a") -> np.ndarray:
    """Integrate over an absorption schedule, returning the whole spectrum.

    The same march as :func:`march_flux`, keeping every group rather than
    the first, which is what a pointwise comparison against an exact
    solution needs once there is more than one group.

    Args:
        kinetics: The component, already committed to a state.
        schedule: Absorption cross section per step, 1/cm.
        dt: Step size, s.
        key: Context key the driven absorption is written to.

    Returns:
        A ``(steps, G)`` array of the committed flux after every step.
    """
    twin = Twin().add(kinetics)
    schedule = np.asarray(schedule, dtype=float)
    trace = []
    for absorption in schedule:
        twin.step({key: float(absorption), "dt": dt})
        trace.append(kinetics.flux)
    return np.asarray(trace, dtype=float)


# -- The generator, for any group count -------------------------------


def multigroup_generator(constants, *, beta_eff: float = BETA,
                         fractions=FRACTIONS,
                         decay_constants=DECAY) -> np.ndarray:
    """The ``(G + N, G + N)`` generator of the driven multigroup system.

    The system is ``dx/dt = A x + s`` with ``x = (phi, C)``, from

        (1/v_g) dphi_g/dt = -(Sigma_t,g + D_g B^2) phi_g
                            + sum_g' Sigma_s,g'->g phi_g'
                            + (1-beta) chi_g sum_g' nu_Sigma_f,g' phi_g'
                            + sum_i lambda_i chi_g C_i + S_g ,
        dC_i/dt          = beta_i beta sum_g' nu_Sigma_f,g' phi_g'
                            - lambda_i C_i .

    In matrix form, with ``L = diag(Sigma_t + D B^2) - Sigma_s`` and
    ``F = chi (nu_Sigma_f)^T``,

        A = [[ v (-L + (1-beta) F),  v chi lambda^T ],
             [ beta_i beta nu_Sigma_f^T,  -diag(lambda) ]] ,
        s = (v S, 0)^T .

    Three conventions are matched to
    :meth:`dt_tools.components.multigroup.operators._Operators.generator`
    rather than assumed: the delayed spectrum defaults to the prompt one,
    ``chi``; the precursors are per unit volume in the flux's own units, so
    their row carries neither a velocity nor a volume; and the source is
    multiplied by ``v`` because the ``1/v`` sits on the time derivative.
    In one group, self-scatter cancels off the diagonal and the flux row
    collapses to ``v[-(Sigma_a + D B^2 - (1-beta) nu_Sigma_f) phi
    + sum_i lambda_i C_i + S]``.

    Args:
        constants: The group constants, keyed as
            :class:`~dt_tools.components.multigroup.MultigroupCrossSections`
            takes them: ``total``, ``scatter`` (into-from), ``nu_fission``,
            ``chi``, ``diffusion``, ``buckling`` and ``velocities``.
        beta_eff: Total delayed neutron fraction.
        fractions: Relative per-group fractions, summing to one.
        decay_constants: Per-group decay constants, 1/s.

    Returns:
        The generator, flux rows first.
    """
    total = np.asarray(constants["total"], dtype=float)
    scatter = np.asarray(constants["scatter"], dtype=float)
    nu_fission = np.asarray(constants["nu_fission"], dtype=float)
    chi = np.asarray(constants["chi"], dtype=float)
    diffusion = np.asarray(constants["diffusion"], dtype=float)
    buckling = np.asarray(constants["buckling"], dtype=float)
    speeds = np.asarray(constants["velocities"], dtype=float)
    fractions = np.asarray(fractions, dtype=float)
    decay = np.asarray(decay_constants, dtype=float)

    chi = chi / chi.sum()
    loss = np.diag(total + diffusion * buckling) - scatter
    production = np.outer(chi, nu_fission)
    groups, precursors = len(total), len(fractions)

    matrix = np.zeros((groups + precursors, groups + precursors))
    matrix[:groups, :groups] = speeds[:, None] * (
        -loss + (1.0 - beta_eff) * production
    )
    matrix[:groups, groups:] = speeds[:, None] * np.outer(chi, decay)
    matrix[groups:, :groups] = np.outer(fractions * beta_eff, nu_fission)
    matrix[groups:, groups:] = -np.diag(decay)
    return matrix


def multigroup_source(constants, source) -> np.ndarray:
    """The ``(G + N,)`` driving vector ``(v S, 0)``.

    Only the flux is driven directly, and the ``1/v`` on the time
    derivative is what puts the velocity on the source.

    Args:
        constants: As :func:`multigroup_generator`.
        source: Per-group external source, 1/cm^3-s.

    Returns:
        The driving vector.
    """
    speeds = np.asarray(constants["velocities"], dtype=float)
    vector = np.zeros(len(speeds) + len(FRACTIONS))
    vector[: len(speeds)] = speeds * np.asarray(source, dtype=float)
    return vector


def multigroup_exact(generator: np.ndarray, forcing: np.ndarray,
                     start: np.ndarray, seconds: float) -> np.ndarray:
    """The exact solution of ``dx/dt = A x + s`` at constant ``A``.

    The same closed form as :func:`tests.reference.kinetics.kinetics_exact`,
    one level down:

        x(t) = exp(A t) (x0 + A^-1 s) - A^-1 s ,

    with ``exp(A t)`` from the eigendecomposition of ``A``.  Analytic to
    machine precision, not another integrator.

    Args:
        generator: ``A``, held constant.
        forcing: ``s``.
        start: The state at ``t = 0``.
        seconds: How far to propagate.

    Returns:
        The state at *seconds*.
    """
    offset = np.linalg.solve(generator, forcing)
    values, vectors = np.linalg.eig(generator)
    weights = np.linalg.solve(vectors, np.asarray(start, dtype=float) + offset)
    return np.real(vectors @ (np.exp(values * seconds) * weights)) - offset


def fastest_time_constant(generator: np.ndarray) -> float:
    """``1 / max |Re lambda|``, the shortest time constant of a generator.

    The counterpart of
    :func:`tests.reference.marching.relaxation_time`, which gives the
    longest.  It is what a step size has to be compared against to bound a
    first-order scheme's error on the fastest mode present.

    Args:
        generator: The system matrix.

    Returns:
        The time constant, seconds.
    """
    return float(1.0 / np.abs(np.real(np.linalg.eigvals(generator))).max())


def crossing_of(generator: np.ndarray, forcing: np.ndarray,
                start: np.ndarray, index: int = 0,
                fraction: float = 1.0 - 1.0 / np.e) -> float:
    """When the exact solution first covers *fraction* of its excursion.

    Found by bisection on the closed form rather than by interpolating a
    marched trace, so that the marched crossing time has an analytic value
    to be asserted against.  The approach is monotone between two steady
    states, so bisection is safe.

    Args:
        generator: ``A``, held constant.
        forcing: ``s``.
        start: The state at ``t = 0``.
        index: Which component of the state to track.
        fraction: How much of the way, ``1 - 1/e`` by default.

    Returns:
        The time, seconds.
    """
    start = np.asarray(start, dtype=float)
    end = -np.linalg.solve(generator, forcing)
    span = end[index] - start[index]

    def covered(seconds: float) -> float:
        """How much of the excursion has been covered by *seconds*."""
        value = multigroup_exact(generator, forcing, start, seconds)[index]
        return (value - start[index]) / span

    low, high = 0.0, 1.0
    while covered(high) < fraction:
        high *= 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if covered(middle) < fraction:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def one_group_constants(absorption: float) -> dict:
    """The driven one-group set, as :func:`multigroup_generator` wants it."""
    return {
        "total": [absorption + MG_SCATTER],
        "scatter": [[MG_SCATTER]],
        "nu_fission": [MG_NU_FISSION],
        "chi": [1.0],
        "diffusion": [MG_DIFFUSION],
        "buckling": MG_BUCKLING,
        "velocities": [MG_VELOCITY],
    }


def one_group_state(absorption: float) -> np.ndarray:
    """The source-driven equilibrium state, from the closed forms.

    ``phi = S/(Sigma_a + D B^2 - nu_Sigma_f)`` and
    ``C_i = beta_i beta nu_Sigma_f phi / lambda_i``, which is the precursor
    inventory in balance with that flux.

    Args:
        absorption: Absorption cross section, 1/cm.

    Returns:
        The flux, then the six precursor concentrations.
    """
    flux = fixed_source_flux(absorption)
    return np.concatenate(
        [[flux], FRACTIONS * BETA * MG_NU_FISSION * flux / DECAY]
    )


# -- Two groups: fast and thermal, with down-scatter ------------------

#: Absorption in the fast group, 1/cm.  The thermal one is driven.
MG2_FAST_ABSORPTION = 0.01
#: Within-group scatter, fast and thermal, 1/cm.
MG2_SELF = (0.50, 1.10)
#: Fast-to-thermal down-scatter, 1/cm.  There is no up-scatter.
MG2_DOWN = 0.02
MG2_NU_FISSION = (0.005, 0.15)
MG2_DIFFUSION = (1.4, 0.4)
MG2_BUCKLING = 2.5e-3
#: Fast and thermal neutron speeds, cm/s -- two decades apart.
MG2_VELOCITY = (1.0e7, 2.2e5)
#: Fixed source, in the fast group only, 1/cm^3-s.
MG2_SOURCE = 1.0e10
#: Fast removal, ``Sigma_a1 + Sigma_1->2 + D_1 B^2``, 1/cm.  Constant.
MG2_FAST_REMOVAL = (
    MG2_FAST_ABSORPTION + MG2_DOWN + MG2_DIFFUSION[0] * MG2_BUCKLING
)


def two_group_removal(thermal_absorption: float) -> float:
    """``Sigma_a2 + D_2 B^2``, the thermal removal, 1/cm."""
    return thermal_absorption + MG2_DIFFUSION[1] * MG2_BUCKLING


def two_group_k(thermal_absorption: float) -> float:
    """The two-group eigenvalue in closed form.

    With the fission spectrum entirely in the fast group and no up-scatter,
    the thermal balance gives ``phi_2/phi_1 = Sigma_1->2 / Sigma_r2``
    outright, and substituting it into the fast balance leaves

        k = (nu_Sigma_f1 + nu_Sigma_f2 Sigma_1->2 / Sigma_r2) / Sigma_r1 ,

    with ``Sigma_r1 = Sigma_a1 + Sigma_1->2 + D_1 B^2`` and
    ``Sigma_r2 = Sigma_a2 + D_2 B^2``.  Within-group scatter cancels in
    both groups, as it does in one.

    Args:
        thermal_absorption: Thermal absorption cross section, 1/cm.

    Returns:
        ``k_eff``.
    """
    thermal = two_group_removal(thermal_absorption)
    return (
        MG2_NU_FISSION[0] + MG2_NU_FISSION[1] * MG2_DOWN / thermal
    ) / MG2_FAST_REMOVAL


def two_group_spectrum(thermal_absorption: float) -> float:
    """``phi_2/phi_1 = Sigma_1->2 / Sigma_r2``, the eigenvalue spectrum."""
    return MG2_DOWN / two_group_removal(thermal_absorption)


def two_group_flux(thermal_absorption: float) -> np.ndarray:
    """The subcritical fixed-source flux, from the 2x2 linear solve.

    The fixed-source balance is ``(L - F) phi = S``, which with the source
    in the fast group alone and no up-scatter is

        [[Sigma_r1 - nu_Sigma_f1, -nu_Sigma_f2],
         [-Sigma_1->2,             Sigma_r2   ]] phi = (S, 0)^T ,

    so with ``det = Sigma_r1 Sigma_r2 (1 - k)``,

        phi_1 = S Sigma_r2 / det = S / [Sigma_r1 (1 - k)] ,
        phi_2 = S Sigma_1->2 / det .

    No eigenvalue is involved: below critical the source pins the
    amplitude, and both components diverge as ``k -> 1``.

    Args:
        thermal_absorption: Thermal absorption cross section, 1/cm.

    Returns:
        ``(phi_1, phi_2)``, 1/cm^2-s.
    """
    thermal = two_group_removal(thermal_absorption)
    determinant = MG2_FAST_REMOVAL * thermal * (
        1.0 - two_group_k(thermal_absorption)
    )
    return MG2_SOURCE * np.array([thermal, MG2_DOWN]) / determinant


def two_group_constants(thermal_absorption: float) -> dict:
    """The two-group set, as :func:`multigroup_generator` wants it."""
    return {
        "total": [
            MG2_FAST_ABSORPTION + MG2_SELF[0] + MG2_DOWN,
            thermal_absorption + MG2_SELF[1],
        ],
        "scatter": [[MG2_SELF[0], 0.0], [MG2_DOWN, MG2_SELF[1]]],
        "nu_fission": list(MG2_NU_FISSION),
        "chi": [1.0, 0.0],
        "diffusion": list(MG2_DIFFUSION),
        "buckling": MG2_BUCKLING,
        "velocities": list(MG2_VELOCITY),
    }


def two_group_state(thermal_absorption: float) -> np.ndarray:
    """The fixed-source equilibrium state, from the closed forms.

    :func:`two_group_flux` for the flux, and the precursor inventory in
    balance with it, ``C_i = beta_i beta nu_Sigma_f^T phi / lambda_i``.

    Args:
        thermal_absorption: Thermal absorption cross section, 1/cm.

    Returns:
        The two fluxes, then the six precursor concentrations.
    """
    flux = two_group_flux(thermal_absorption)
    production = float(np.asarray(MG2_NU_FISSION, dtype=float) @ flux)
    return np.concatenate(
        [flux, FRACTIONS * BETA * production / DECAY]
    )


def two_group_set(thermal_absorption: float) -> MultigroupCrossSections:
    """The two-group set at a fixed thermal absorption."""
    constants = two_group_constants(thermal_absorption)
    return MultigroupCrossSections(groups=2, **constants)


def driven_two_group() -> MultigroupCrossSections:
    """The set, with thermal absorption taken from ``sig_a2``.

    Everything else is fixed, so one component can be marched between two
    cross-section states.
    """
    return MultigroupCrossSections(
        groups=2,
        total=Function(
            lambda ctx: np.array([
                MG2_FAST_ABSORPTION + MG2_SELF[0] + MG2_DOWN,
                ctx["sig_a2"] + MG2_SELF[1],
            ]),
            {"sig_a2"},
        ),
        scatter=[[MG2_SELF[0], 0.0], [MG2_DOWN, MG2_SELF[1]]],
        nu_fission=list(MG2_NU_FISSION),
        chi=[1.0, 0.0],
        diffusion=list(MG2_DIFFUSION),
        buckling=MG2_BUCKLING,
        velocities=list(MG2_VELOCITY),
    )


def two_group_k_from_code(thermal_absorption: float) -> tuple[float, float]:
    """``k`` and the spectrum ratio, through the component's own route.

    Args:
        thermal_absorption: Thermal absorption cross section, 1/cm.

    Returns:
        ``(k_eff, phi_2/phi_1)``.
    """
    component = MultigroupBalance(two_group_set(thermal_absorption))
    ctx: dict = {}
    component.execute(ctx)
    flux = ctx["flux"]
    return float(ctx["k_eff"]), float(flux[1] / flux[0])


def driven_two_group_kinetics(thermal_absorption: float) -> MultigroupKinetics:
    """The two-group transient component, at the equilibrium for *sig_a2*."""
    return MultigroupKinetics(
        driven_two_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
        source=[MG2_SOURCE, 0.0], power_key=None,
    ).equilibrium({"sig_a2": thermal_absorption})
