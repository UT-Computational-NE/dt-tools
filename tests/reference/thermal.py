"""The uniformly heated solid cylinder, whose steady profile is exact."""

from __future__ import annotations

import numpy as np

from dt_tools.components.thermal import FuelPin, Layer, Material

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
