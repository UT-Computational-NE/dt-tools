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
* The fuel's own gradient is large -- in the worked element below, at 1 MW
  the centreline runs 82 K above the fuel surface -- and the two numbers a
  model needs sit at opposite ends
  of it: the safety limit is on the centreline, the reactivity feedback on
  the volume average.  A single lumped temperature is neither.

Layout
------

============================  ================================================
:class:`Material`             Thermal properties of one region.
:class:`Layer`, :class:`Gap`  The radial stack: meshed solid, or a contact
                              resistance.
:class:`FuelPin`              Meshes that stack and solves it.
:class:`FuelTemperature`      The ``dt_tools`` component wrapping a pin.
:class:`SurfaceHTC`           The heat transfer coefficient, as a context key.
============================  ================================================

Nothing here carries a reactor.  A pin is built from its own materials and
radii::

    from dt_tools.components import FuelTemperature, FuelPin, Layer, Material

    fuel = Material("fuel", conductivity=[18.0], heat_capacity=2.4e6)
    clad = Material("clad", conductivity=[10.75, 0.013], heat_capacity=4.03e6)
    pin = FuelPin([Layer(fuel, thickness=0.018, cells=10, generates_heat=True),
                   Layer(clad, thickness=0.0005, cells=10)],
                  length=0.381, coolant_temperature=293.15, surface_htc=800.0)

    component = FuelTemperature(pin).initialise(power=1.0e5)

Every property, radius, mesh density and correlation is a constructor
argument, because which values are right is a property of the reactor and
not of this module.  A worked set for one -- the UT TRIGA element these
tests are written against -- is in this repository's ``fixtures``
package, which is not shipped.

Temperatures are in **kelvin** throughout, and lengths in metres.

Where the drop sits
-------------------

The fuel-to-coolant difference splits across four resistances in series.
Worked for the UT TRIGA element in ``fixtures``, as an illustration of the
ordering rather than as a property of this module:

======  =========  =====  =========  ======  ==========
power   fuel cond  gap    clad cond  film    centreline
(kW)    (K)        (K)    (K)        (K)     (C)
======  =========  =====  =========  ======  ==========
10      1.0        0.8    0.1        2.5     24.5
100     9.7        8.1    0.6        24.4    62.9
500     42.6       40.0   3.0        94.8    200.4
1000    82.2       79.7   5.9        124.9   312.7
======  =========  =====  =========  ======  ==========

Two things to read off it.

The rise is not proportional to power, because the fuel conductivity climbs
with temperature while the surface coefficient climbs with power -- so a
constant K/kW is wrong in both directions at once.

And the surface film is the largest resistance at every power, followed by
the fuel's own conduction, then the gap, then the clad.  That ordering is
worth stating because the LWR intuition is the opposite: there the gap does
dominate, but that is a wide gap around a low-conductivity oxide pellet at
high linear power.  A TRIGA element is a hydride conducting several times
better, behind a 63 um gap at 2840 W/m^2/K, at a far lower power density.
Which resistance dominates is a property of the design, not of fuel pins.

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

    pip install "reactor-dt-tools[physics]"
"""

from dt_tools.components.thermal.component import FuelTemperature, SurfaceHTC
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
__all__ = [
    "CONVERGENCE_FAILED_MESSAGE",
    "Function",
    "FuelPin",
    "FuelTemperature",
    "SurfaceHTC",
    "Gap",
    "Layer",
    "Material",
    "Polynomial",
    "Property",
    "PropertyLike",
    "Tabulated",
    "ThermalConvergenceError",
    "as_property",
]
