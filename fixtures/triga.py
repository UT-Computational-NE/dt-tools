"""A UT TRIGA fuel element, for this repository's tests and examples.

Correlations and dimensions from UT's model of its NETL TRIGA Mark II.
Temperatures in kelvin, lengths in metres.

Where the numbers come from:

- *Published.*  The Zircaloy conductivity is MATPRO's.  The gap
  conductance is the standard TRIGA value.  The zirconium rod, the clad
  and the active length are a standard General Atomics stainless-clad
  element's, the elements UT's reactor runs, as UT reports them to the
  NRC.  The UZrH specific heat reproduces a mix of published uranium and
  zirconium-hydride fits.  Each function's docstring gives its source.
- *UT NETL TRIGA only.*  The surface heat transfer fit and the
  114-element count describe UT's reactor.  They are not general TRIGA
  values.
- *Unsourced.*  The zirconium heat capacity, the UZrH conductivity, both
  densities, both stainless steel properties, and the fuel radius with
  the gap it leaves come from UT's facility model (not public).  No
  published source for them has been identified.

**This is data, not library code.**  It described one facility's hardware
while it shipped as ``dt_tools.components.thermal.triga``, which is the
wrong place for it: a framework that solves clad fuel pins should not
carry a particular reactor's material fits and radii.  Its home is UT's
facility model, and this copy exists only because a solver test needs
real materials to solve against, and the golden values throughout
``tests/test_thermal.py`` are tuned to these.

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
    """Zirconium centre rod.

    The conductivity is MATPRO's Zircaloy-2/-4 correlation (NUREG/CR-6150,
    Rev. 2, Vol. 4, Eq. 4-22), applied here to the zirconium rod.  The heat
    capacity, a density of 6600 kg/m^3 times a linear specific heat, comes
    from UT's facility model (not public) and has no identified published
    source.
    """
    return Material(
        name="zirconium",
        conductivity=[7.51, 0.0209, -1.45e-5, 7.67e-9],
        heat_capacity=[6600 * 252.54, 6600 * 0.11474],
    )


def uzrh_heat_capacity(t: Any) -> Any:
    """UZrH volumetric heat capacity, J/m^3/K.

    A density of 5982 kg/m^3 times a specific heat that reproduces a mix
    by mass of 8.5 wt% uranium and 91.5 wt% ZrH1.6:

    - Uranium: IAEA, *Thermophysical Properties of Materials for Nuclear
      Engineering: A Tutorial and Collection of Data* (2008), Eq. 2.3.
    - ZrH1.6: the zirconium-hydride fit of Yamanaka et al., J. Nucl.
      Mater. 294 (2001) 94, as quoted secondhand.  The paper itself has
      not been checked.

    The mix matches three coefficients to the digits printed here, and the
    constant to 0.02%.  The density comes from UT's facility model (not
    public) and has no identified published source.

    Named rather than a lambda so a checkpoint can store it.
    """
    return 5982.0 * (330.407 + 0.348 * t + 8.65e-6 * t**2 - 1.194e7 / t**2)


def triga_fuel() -> Material:
    """Uranium-zirconium-hydride fuel.

    The heat capacity carries a ``1/T**2`` term, so it cannot be a
    polynomial; :func:`uzrh_heat_capacity` gives its source.

    The conductivity quartic comes from UT's facility model (not public)
    and has no identified published source.  It rises from about 14 W/m/K
    at 300 K to 18 W/m/K at 600 K, then slowly to 19 W/m/K at 1000 K.
    M. T. Simnad, Nucl. Eng. Des. 64 (1981) 403, gives UZrH1.6 as about
    18 W/m/K and insensitive to temperature.
    """
    return Material(
        name="uzrh_fuel",
        conductivity=[-9.86, 0.148, -2.95e-4, 2.62e-7, -8.61e-11],
        heat_capacity=Function(uzrh_heat_capacity),
    )


def triga_clad() -> Material:
    """Stainless steel clad.

    Both the conductivity and the heat capacity come from UT's facility
    model (not public) and have no identified published source.
    """
    return Material(
        name="ss_clad",
        conductivity=[10.75, 0.013],
        heat_capacity=4.0344e6,
    )


def triga_surface_htc(power: float) -> float:
    """Clad-surface heat transfer coefficient, W/m^2/K.

    An empirical fit for the UT NETL TRIGA against *total core* power, so
    it rises with power as natural circulation strengthens.  About
    800 W/m^2/K at 100 kW.  It describes that reactor only; it is not a
    general TRIGA correlation.

    Args:
        power: Total core power, W.

    Returns:
        The coefficient, W/m^2/K.
    """
    power_kw = power / 1000.0
    return 5.469e-4 * power_kw**2 + 0.2493 * power_kw + 770.0


def triga_pin(cells: int = 10, **kwargs: Any) -> "FuelPin":
    """A UT TRIGA fuel element, meshed and ready to solve.

    The UT NETL TRIGA runs standard General Atomics stainless-clad
    elements.  UT's *Neutronics Report and Thermal Hydraulic Analysis of
    the University of Texas (UT) TRIGA Reactor* (NRC ADAMS ML23040A303,
    February 2023) gives them in Table 1: a 0.25 in zirconium rod, a 15 in
    fuel length, and a 0.020 in clad of 1.475 in outside diameter.  This
    pin matches all of those, so its clad runs from 1.435 to 1.475 in.  The
    114-element count is UT's core, from the same report.

    The fuel radius does not match Table 1.  Table 1 gives a 1.435 in fuel
    meat, filling the clad.  This pin puts the fuel surface at 1.43 in
    instead, the diameter of the element's graphite slugs in the same
    table, which leaves a 0.0025 in gap inside the clad.  That split comes
    from UT's facility model (not public).

    The 2840 W/m^2/K gap conductance (500 Btu/h/ft^2/F) is the value
    representative of standard TRIGA fuel, from the Kansas State
    University TRIGA Mark II safety analysis report (NRC ADAMS
    ML052590053, 2005), Appendix A.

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
