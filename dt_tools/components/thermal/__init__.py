"""Radial heat conduction in a clad fuel pin, steady state and transient.

A fuel pin is a stack of concentric layers -- in a TRIGA element, a zirconium
rod, a uranium-zirconium-hydride fuel annulus, a helium gap and stainless
clad.  Heat is generated in the fuel, conducted outward through materials
whose conductivity depends on temperature, jumps the gap across a contact
conductance, and leaves the clad surface by convection.

Three things make this worth solving rather than lumping:

* The fuel-to-coolant temperature difference is most of the reactivity
  feedback, and it is not proportional to power -- the conductivity of the
  fuel rises with temperature while the surface heat transfer coefficient
  rises with power.
* The clad is thin and has a much larger volumetric heat capacity than the
  fuel, so the two respond on different timescales.
* The gap dominates the total resistance, so lumping fuel and clad together
  loses the largest single term.

Layout
------

===========================  ==================================================
:class:`Material`            Thermal properties of one region.
:class:`Layer`, :class:`Gap` The radial stack: meshed solid, or a contact
                             resistance.
:class:`FuelPin`             Meshes that stack and solves it.
:class:`FuelTemperature`     The ``dt_tools`` component wrapping a pin.
===========================  ==================================================

Everything has a TRIGA default, so a working pin is::

    from dt_tools.components import FuelTemperature, triga_pin

    component = FuelTemperature(triga_pin()).initialise(power=1.0e5)

and every property, radius, mesh density and correlation is replaceable.

Temperatures are in **kelvin** throughout, and lengths in metres.

Where the drop sits
-------------------

For a TRIGA element, solved at a few powers (all in Celsius for legibility):

======  ==========  ========  =========  =========  ========  =========
power   centreline  fuel avg  fuel surf  clad wall  gap drop  film drop
(kW)
======  ==========  ========  =========  =========  ========  =========
10      24.5        23.9      23.4       22.5       0.8       2.5
100     62.9        57.9      53.2       44.4       8.1       24.4
500     200.4       178.7     157.9      114.8      40.0      94.8
======  ==========  ========  =========  =========  ========  =========

Two things to read off it.  The rise is not proportional to power, because
the fuel conductivity climbs with temperature while the surface coefficient
climbs with power -- so a constant K/kW is wrong in both directions at once.
And the gap carries the largest single drop, which is exactly what a lumped
fuel-plus-clad capacity discards.

Note the shipped surface correlation is single phase, and the clad wall
passes 100 C at about 388 kW.  Nothing here knows that; substitute a
correlation covering boiling before trusting temperatures above it.

Properties
----------

A material property may be a number, a sequence of polynomial coefficients in
ascending powers of temperature, or any callable of temperature::

    Material("clad", conductivity=[10.75, 0.013], heat_capacity=4.0344e6)
    Material.from_density("clad", [10.75, 0.013], density=7900, specific_heat=510)

The explicit forms -- :class:`~dt_tools.components.thermal.properties.Polynomial`,
:class:`~dt_tools.components.thermal.properties.Tabulated` and
:class:`~dt_tools.components.thermal.properties.Function` -- are reachable as
``thermal.Polynomial`` but are deliberately *not* re-exported from
``dt_tools.components``, because their names would collide with the
cross-section classes in :mod:`dt_tools.components.xs`.

Requires numpy::

    pip install dt_tools[physics]
"""

from dt_tools.components.thermal.component import FuelTemperature
from dt_tools.components.thermal.materials import Gap, Layer, Material
from dt_tools.components.thermal.pin import (
    CONVERGENCE_FAILED_MESSAGE,
    FuelPin,
    ThermalConvergenceError,
)
from dt_tools.components.thermal.properties import (
    Function,
    Polynomial,
    Property,
    PropertyLike,
    Tabulated,
    as_property,
)
from dt_tools.components.thermal.triga import (
    triga_clad,
    triga_fuel,
    triga_pin,
    triga_surface_htc,
    triga_zirconium,
)

__all__ = [
    "CONVERGENCE_FAILED_MESSAGE",
    "Function",
    "FuelPin",
    "FuelTemperature",
    "Gap",
    "Layer",
    "Material",
    "Polynomial",
    "Property",
    "PropertyLike",
    "Tabulated",
    "ThermalConvergenceError",
    "as_property",
    "triga_clad",
    "triga_fuel",
    "triga_pin",
    "triga_surface_htc",
    "triga_zirconium",
]
