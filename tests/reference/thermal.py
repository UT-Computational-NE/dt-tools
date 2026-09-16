"""The uniformly heated solid cylinder, whose steady profile is exact."""

from __future__ import annotations

import numpy as np

from dt_tools.components.thermal import FuelPin, Gap, Layer, Material

#: Reference case: 1 cm radius, constant properties, convective surface.
PIN_RADIUS = 0.01
PIN_LENGTH = 1.0
PIN_COND = 10.0
PIN_HTC = 1000.0
PIN_COOLANT = 300.0
PIN_HEAT_RATE = 1.0e6
PIN_POWER = PIN_HEAT_RATE * np.pi * PIN_RADIUS**2 * PIN_LENGTH


def solid_pin(cells: int = 20) -> FuelPin:
    """A uniformly heated solid cylinder with constant properties."""
    return FuelPin(
        [Layer(Material("uniform", PIN_COND, 2.0e6), PIN_RADIUS, cells,
               generates_heat=True)],
        length=PIN_LENGTH, coolant_temperature=PIN_COOLANT,
        surface_htc=PIN_HTC,
    )


def exact_solid(radius):
    """``T(r) = T_c + q R / 2h + q (R^2 - r^2) / 4k``.

    Args:
        radius: Radius or radii, m.

    Returns:
        The steady temperature, K.
    """
    return (PIN_COOLANT + PIN_HEAT_RATE * PIN_RADIUS / (2.0 * PIN_HTC)
            + PIN_HEAT_RATE * (PIN_RADIUS**2 - np.asarray(radius) ** 2)
            / (4.0 * PIN_COND))


def surface_rise() -> float:
    """``q R / 2h``, the film drop at the clad surface, K."""
    return PIN_HEAT_RATE * PIN_RADIUS / (2.0 * PIN_HTC)


def cell_centres(pin: FuelPin) -> np.ndarray:
    """Radial cell centres, m, where the mesh values sit."""
    return (pin.r_in + pin.r_out) / 2.0


def march_pin(pin: FuelPin, profile, power: float, dt: float,
              steps: int) -> np.ndarray:
    """Integrate at constant power, returning every profile.

    Args:
        pin: The pin.
        profile: Starting profile, K.
        power: Total power, W.
        dt: Step size, s.
        steps: How many steps.

    Returns:
        A ``(steps, cells)`` array.
    """
    profile = np.asarray(profile, dtype=float).copy()
    trace = np.empty((steps, pin.cells))
    for index in range(steps):
        profile = pin.solve(power, profile, dt)
        trace[index] = profile
    return trace


# --- Lumped-capacitance limit --------------------------------------------
#
# A solid cylinder whose conductivity is so large that the internal Biot
# number ``h R / k`` is negligible has (to that order) no internal gradient
# at all: its volume-average temperature obeys the single ODE of a lumped
# capacitance,
#
#     rho c_p V dT/dt = -h A (T - T_inf) + Q(t)
#
# whose solutions are the two closed forms below.  ``FuelPin`` is not
# lumped -- it always solves the full radial problem -- so matching these
# is itself a check that the mesh, run at a tiny Biot number, reproduces the
# limit it is supposed to.

#: Chosen so h R / k = LUMPED_BIOT ~ 1e-4: internal gradients are five
#: orders of magnitude smaller than the surface-to-coolant drop.
LUMPED_RADIUS = 0.01
LUMPED_LENGTH = 1.0
LUMPED_HTC = 500.0
LUMPED_RHO_CP = 2.0e6
LUMPED_BIOT = 1.0e-4
LUMPED_COND = LUMPED_HTC * LUMPED_RADIUS / LUMPED_BIOT
LUMPED_COOLANT = 300.0


def lumped_pin(cells: int = 20) -> FuelPin:
    """A solid cylinder conductive enough to be a lumped capacitance."""
    return FuelPin(
        [Layer(Material("lumped", LUMPED_COND, LUMPED_RHO_CP), LUMPED_RADIUS,
               cells, generates_heat=True)],
        length=LUMPED_LENGTH, coolant_temperature=LUMPED_COOLANT,
        surface_htc=LUMPED_HTC,
    )


def lumped_tau() -> float:
    """``tau = rho c_p V / (h A) = rho c_p R / (2h)`` for a solid cylinder.

    ``V/A = R/2`` for a cylinder of any length, since both scale with the
    length and it cancels.
    """
    return LUMPED_RHO_CP * LUMPED_RADIUS / (2.0 * LUMPED_HTC)


def lumped_steady(power: float) -> float:
    """The steady average temperature under *power*, ``T_inf + q''' R / 2h``."""
    volumetric = power / (np.pi * LUMPED_RADIUS**2 * LUMPED_LENGTH)
    return LUMPED_COOLANT + volumetric * LUMPED_RADIUS / (2.0 * LUMPED_HTC)


def lumped_cooling(t, t0: float):
    """``T(t) = T_inf + (T0 - T_inf) exp(-t/tau)``: a step to no heat.

    Args:
        t: Time or times, s, since the coolant temperature was imposed.
        t0: Initial (uniform) temperature, K.

    Returns:
        The lumped temperature at *t*.
    """
    return LUMPED_COOLANT + (t0 - LUMPED_COOLANT) * np.exp(
        -np.asarray(t, dtype=float) / lumped_tau()
    )


def lumped_heating(t, t0: float, t_ss: float):
    """``T(t) = T_ss - (T_ss - T0) exp(-t/tau)``: a step from *t0* to *t_ss*.

    Args:
        t: Time or times, s, since the heat was applied.
        t0: Initial (uniform) temperature, K.
        t_ss: The new steady average, from :func:`lumped_steady`.

    Returns:
        The lumped temperature at *t*.
    """
    return t_ss - (t_ss - t0) * np.exp(-np.asarray(t, dtype=float) / lumped_tau())


# --- Composite two-region steady state, with a gap -----------------------
#
# A heated fuel cylinder, a gap conductance, and an unheated clad annulus
# behind a convective surface -- the same series resistances FuelPin
# assembles, written out as one closed form.  Fuel and clad each have
# constant properties, and the gap is left thin enough (a part in 10^5 of
# the fuel radius) that where its conductance is applied -- the mean of its
# two radii, so the heat leaving the fuel equals the heat entering the clad
# -- is indistinguishable from the fuel surface at the precision used here.

COMPOSITE_FUEL_RADIUS = 0.009
COMPOSITE_GAP_THICKNESS = 1.0e-7
COMPOSITE_CLAD_THICKNESS = 0.0006
COMPOSITE_FUEL_COND = 15.0
COMPOSITE_CLAD_COND = 20.0
COMPOSITE_GAP_CONDUCTANCE = 3000.0
COMPOSITE_HTC = 1000.0
COMPOSITE_COOLANT = 300.0
COMPOSITE_HEAT_RATE = 1.0e6
COMPOSITE_LENGTH = 1.0
COMPOSITE_RHO_CP = 2.0e6

COMPOSITE_GAP_RADIUS = COMPOSITE_FUEL_RADIUS + COMPOSITE_GAP_THICKNESS
COMPOSITE_OUTER_RADIUS = COMPOSITE_GAP_RADIUS + COMPOSITE_CLAD_THICKNESS
#: Where the gap conductance acts -- see :class:`~dt_tools.components.
#: thermal.materials.Gap`.
COMPOSITE_GAP_FACE_RADIUS = (COMPOSITE_FUEL_RADIUS + COMPOSITE_GAP_RADIUS) / 2.0


def composite_pin(fuel_cells: int = 30, clad_cells: int = 30) -> FuelPin:
    """A heated fuel region, a gap, and an unheated clad annulus."""
    return FuelPin(
        [
            Layer(Material("fuel", COMPOSITE_FUEL_COND, COMPOSITE_RHO_CP),
                  COMPOSITE_FUEL_RADIUS, fuel_cells, generates_heat=True),
            Gap(COMPOSITE_GAP_THICKNESS, COMPOSITE_GAP_CONDUCTANCE),
            Layer(Material("clad", COMPOSITE_CLAD_COND, COMPOSITE_RHO_CP),
                  COMPOSITE_CLAD_THICKNESS, clad_cells),
        ],
        length=COMPOSITE_LENGTH, coolant_temperature=COMPOSITE_COOLANT,
        surface_htc=COMPOSITE_HTC,
    )


def composite_power() -> float:
    """Total power depositing ``COMPOSITE_HEAT_RATE`` uniformly in the fuel."""
    return (COMPOSITE_HEAT_RATE * np.pi * COMPOSITE_FUEL_RADIUS**2
            * COMPOSITE_LENGTH)


def composite_profile(radius):
    r"""The composite closed form: fuel, gap, clad and film in series.

    .. math::

        T_o &= T_\infty + \frac{q R_f^2}{2 h R_o} \\
        T(r) &= T_o + \frac{q R_f^2}{2 k_c}\ln\!\frac{R_o}{r},
            & R_g \le r \le R_o \\
        T_i &= T(R_g) + \frac{q''}{h_{\mathrm{gap}}},
            \quad q'' = \frac{q R_f^2}{2 R_{\mathrm{gap}}} \\
        T(r) &= T_i + \frac{q\,(R_f^2 - r^2)}{4 k_f}, & 0 \le r \le R_f

    with ``q`` the uniform volumetric fuel source and ``R_gap`` the mean of
    the gap's two radii.

    Args:
        radius: Radius or radii, m.  Must lie in the fuel or in the clad,
            never inside the unmeshed gap itself.

    Returns:
        The steady temperature, K.
    """
    radius = np.asarray(radius, dtype=float)
    heat_rate = COMPOSITE_HEAT_RATE
    wall = (COMPOSITE_COOLANT + heat_rate * COMPOSITE_FUEL_RADIUS**2
            / (2.0 * COMPOSITE_HTC * COMPOSITE_OUTER_RADIUS))
    clad_scale = heat_rate * COMPOSITE_FUEL_RADIUS**2 / (2.0 * COMPOSITE_CLAD_COND)
    clad_inner = wall + clad_scale * np.log(
        COMPOSITE_OUTER_RADIUS / COMPOSITE_GAP_RADIUS
    )
    gap_flux = (heat_rate * COMPOSITE_FUEL_RADIUS**2
                / (2.0 * COMPOSITE_GAP_FACE_RADIUS))
    fuel_surface = clad_inner + gap_flux / COMPOSITE_GAP_CONDUCTANCE
    fuel = (fuel_surface + heat_rate
            * (COMPOSITE_FUEL_RADIUS**2 - radius**2) / (4.0 * COMPOSITE_FUEL_COND))
    clad = wall + clad_scale * np.log(
        COMPOSITE_OUTER_RADIUS / np.clip(radius, COMPOSITE_GAP_RADIUS, None)
    )
    return np.where(radius <= COMPOSITE_FUEL_RADIUS, fuel, clad)
