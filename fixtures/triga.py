"""A UT TRIGA fuel element, for this repository's tests and examples.

Correlations and dimensions matching ``rom_refactor/dt_rom.py``.
Temperatures in kelvin, lengths in metres.

**This is data, not library code.**  It described one facility's hardware
while it shipped as ``dt_tools.components.thermal.triga``, which is the
wrong place for it: a framework that solves clad fuel pins should not
carry a particular reactor's material fits and radii.  Its home is the
facility package that owns that reactor -- see
``netl_triga_dt.facility.element`` -- and this copy exists only because a
solver test needs real materials to solve against, and the golden values
throughout ``tests/test_thermal.py`` are tuned to these.

Nothing here is privileged: pass different materials to
:class:`~dt_tools.components.thermal.pin.FuelPin`, or override any of them
through :func:`triga_pin`.
"""

from __future__ import annotations

from typing import Any

from dt_tools.components.thermal.materials import Gap, Layer, Material
from dt_tools.components.thermal.pin import FuelPin
from dt_tools.components.thermal.properties import Function

__all__ = [
    "triga_clad",
    "triga_fuel",
    "triga_pin",
    "triga_surface_htc",
    "triga_zirconium",
]


def triga_zirconium() -> Material:
    """Zirconium centre rod."""
    return Material(
        name="zirconium",
        conductivity=[7.51, 0.0209, -1.45e-5, 7.67e-9],
        heat_capacity=[6600 * 252.54, 6600 * 0.11474],
    )


def uzrh_heat_capacity(t: Any) -> Any:
    """UZrH volumetric heat capacity, J/m^3/K.

    Named rather than a lambda so a checkpoint can store it.
    """
    return 5982.0 * (330.407 + 0.348 * t + 8.65e-6 * t**2 - 1.194e7 / t**2)


def triga_fuel() -> Material:
    """Uranium-zirconium-hydride fuel.

    The heat capacity carries a ``1/T**2`` term, so it cannot be a
    polynomial.
    """
    return Material(
        name="uzrh_fuel",
        conductivity=[-9.86, 0.148, -2.95e-4, 2.62e-7, -8.61e-11],
        heat_capacity=Function(uzrh_heat_capacity),
    )


def triga_clad() -> Material:
    """Stainless steel clad."""
    return Material(
        name="ss_clad",
        conductivity=[10.75, 0.013],
        heat_capacity=4.0344e6,
    )


def triga_surface_htc(power: float) -> float:
    """Clad-surface heat transfer coefficient, W/m^2/K.

    An empirical fit against *total core* power, so it rises with power as
    natural circulation strengthens.  About 800 W/m^2/K at 100 kW.

    Args:
        power: Total core power, W.

    Returns:
        The coefficient, W/m^2/K.
    """
    power_kw = power / 1000.0
    return 5.469e-4 * power_kw**2 + 0.2493 * power_kw + 770.0


def triga_pin(cells: int = 10, **kwargs: Any) -> "FuelPin":
    """A UT TRIGA fuel element, meshed and ready to solve.

    Args:
        cells: Cells per solid layer.
        **kwargs: Passed to :class:`FuelPin`, so any of the geometry,
            correlations or solver settings can be overridden.

    Returns:
        The configured pin.
    """
    settings: dict[str, Any] = {
        "length": 0.381,
        "coolant_temperature": 293.15,
        "surface_htc": triga_surface_htc,
        "pin_count": 114,
    }
    settings.update(kwargs)
    return FuelPin(
        [
            Layer(triga_zirconium(), thickness=0.003175, cells=cells),
            Layer(
                triga_fuel(),
                thickness=0.018161 - 0.003175,
                cells=cells,
                generates_heat=True,
            ),
            Gap(thickness=0.0182245 - 0.018161, conductance=2840.0),
            Layer(triga_clad(), thickness=0.0187325 - 0.0182245, cells=cells),
        ],
        **settings,
    )
