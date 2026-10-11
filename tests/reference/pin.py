"""A generic four-layer fuel pin for the thermal benchmarks.

Round numbers, not any facility's: the benchmarks compare the pin against
its own steady solves and against itself at other step sizes, so they need
the features a real pin has, not its values.  Those features are a centre
rod, a heated fuel layer, a gap and a clad; conductivities and heat
capacities that vary with temperature, one of them not a polynomial; and a
film coefficient that rises with power.  SI units, temperatures in kelvin.
"""

from __future__ import annotations

from typing import Any

from dt_tools.components.thermal.materials import Gap, Layer, Material
from dt_tools.components.thermal.pin import FuelPin
from dt_tools.components.thermal.properties import Function

__all__ = ["reference_pin", "surface_htc"]


def fuel_heat_capacity(t: Any) -> Any:
    """Fuel volumetric heat capacity, J/m^3/K, with a ``1/T**2`` term."""
    return 2.0e6 + 1.5e3 * t - 5.0e10 / t**2


def surface_htc(power: float) -> float:
    """Clad-surface heat transfer coefficient, W/m^2/K.

    Rises with total power, 800 at 100 kW and 1025 at 400 kW, so a power
    step improves the film the instant it is applied.

    Args:
        power: Total power, W.

    Returns:
        The coefficient, W/m^2/K.
    """
    return 725.0 + 7.5e-4 * power


def reference_pin(cells: int = 10, **kwargs: Any) -> FuelPin:
    """The benchmark pin, meshed and ready to solve.

    Args:
        cells: Cells per solid layer.
        **kwargs: Passed to :class:`FuelPin`, overriding the defaults.

    Returns:
        The configured pin.
    """
    settings: dict[str, Any] = {
        "length": 0.4,
        "coolant_temperature": 300.0,
        "surface_htc": surface_htc,
        "pin_count": 100,
    }
    settings.update(kwargs)
    rod = Material(name="rod", conductivity=[10.0, 0.02],
                   heat_capacity=[1.6e6, 700.0])
    fuel = Material(name="fuel", conductivity=[20.0, -0.01, 5.0e-6],
                    heat_capacity=Function(fuel_heat_capacity))
    clad = Material(name="clad", conductivity=[12.0, 0.015],
                    heat_capacity=4.0e6)
    return FuelPin(
        [
            Layer(rod, thickness=3.0e-3, cells=cells),
            Layer(fuel, thickness=15.0e-3, cells=cells, generates_heat=True),
            Gap(thickness=6.0e-5, conductance=3000.0),
            Layer(clad, thickness=5.0e-4, cells=cells),
        ],
        **settings,
    )
