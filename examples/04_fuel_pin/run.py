#!/usr/bin/env python3
"""Fuel and clad temperatures in a TRIGA pin, steady state and transient.

Three things this shows:

*Steady state.* Sweep the power and watch where the temperature drop
actually sits. It is not proportional to power -- the fuel conductivity
rises with temperature and the surface coefficient rises with power, so the
pin gets relatively more efficient at removing heat as it heats up.

*Transient.* Step the power and watch the pin lag. The fuel and clad have
different time constants, which is the reason to resolve them rather than
lump them into one capacity.

*User-defined materials.* Swap in a different clad and the whole solve
follows. Nothing about the solver knows what a TRIGA is.

Run with: python run.py
"""

import numpy as np

from dt_tools import Twin
from dt_tools.components import (FuelPin, FuelTemperature, Gap, Layer,
                                 Material, triga_fuel, triga_pin,
                                 triga_zirconium)

KELVIN = 273.15


def steady_sweep():
    """Where the temperature drop sits, as a function of power."""
    pin = triga_pin()
    print("Steady state\n" + "-" * 72)
    print(f"{'power':>8} {'centreline':>11} {'fuel avg':>9} {'fuel surf':>10} "
          f"{'clad wall':>10} {'gap drop':>9} {'film drop':>10}")
    print(f"{'(kW)':>8} {'(C)':>11} {'(C)':>9} {'(C)':>10} "
          f"{'(C)':>10} {'(C)':>9} {'(C)':>10}")

    for power_kw in (10, 50, 100, 200, 500, 1000):
        power = power_kw * 1e3
        profile = pin.solve(power)
        wall = pin.wall_temperature(profile, power)

        fuel_cells = np.flatnonzero(pin.heated)
        fuel_surface = profile[fuel_cells[-1]]
        clad_inner = profile[fuel_cells[-1] + 1]

        print(f"{power_kw:>8} {profile[0] - KELVIN:>11.1f} "
              f"{pin.average(profile, heated_only=True) - KELVIN:>9.1f} "
              f"{fuel_surface - KELVIN:>10.1f} {wall - KELVIN:>10.1f} "
              f"{fuel_surface - clad_inner:>9.1f} "
              f"{wall - pin.coolant_temperature:>10.1f}")

    print("\n  The gap carries the largest single drop, which is why lumping\n"
          "  fuel and clad into one capacity loses the dominant term.\n"
          "\n  Note the last two rows: the clad wall passes 100 C at about\n"
          "  388 kW, so a single-phase surface correlation is outside its\n"
          "  range there. Nothing in the solver knows that -- it is the\n"
          "  correlation's limit, not the numerics'. Substitute one that\n"
          "  covers boiling before trusting those temperatures.")


def transient_step():
    """The pin lagging a power step, and the two time constants in it."""
    pin = triga_pin()
    fuel = FuelTemperature(pin).initialise(power=1.0e5)
    twin = Twin().add(fuel)

    settled = pin.average(pin.solve(4.0e5), heated_only=True)
    print("\n\nTransient: 100 kW -> 400 kW step\n" + "-" * 72)
    print(f"{'t (s)':>7} {'fuel avg (C)':>13} {'clad avg (C)':>13} "
          f"{'% of the way':>13}")

    start = None
    for step in range(1, 1201):
        ctx = twin.step({"power": 4.0e5, "dt": 0.05})
        if start is None:
            start = ctx["fuel_temp"]
        if step in (1, 20, 100, 300, 600, 1200):
            fraction = (ctx["fuel_temp"] - start) / (settled - start) * 100
            print(f"{step * 0.05:>7.2f} {ctx['fuel_temp'] - KELVIN:>13.2f} "
                  f"{ctx['clad_temp'] - KELVIN:>13.2f} {fraction:>12.1f}%")

    print(f"\n  Steady state at 400 kW is {settled - KELVIN:.2f} C.")
    print("  The fuel lags because it has to store energy before it can pass\n"
          "  it on; a steady-state solve would have jumped there instantly.")


def custom_materials():
    """The same solver with a different pin."""
    zircaloy = Material.from_density(
        "zircaloy",
        conductivity=[12.767, -5.4348e-4, 8.9818e-6],   # W/m/K
        density=6560.0,                                  # kg/m3
        specific_heat=[255.66, 0.1024],                  # J/kg/K
    )
    pin = FuelPin(
        [
            Layer(triga_zirconium(), thickness=0.003175, cells=10),
            Layer(triga_fuel(), thickness=0.014986, cells=10,
                  generates_heat=True),
            Gap(thickness=6.35e-5, conductance=5000.0),
            Layer(zircaloy, thickness=5.08e-4, cells=10),
        ],
        length=0.381,
        coolant_temperature=20 + KELVIN,
        surface_htc=lambda power: 900.0,      # a flat coefficient, for contrast
        pin_count=114,
    )

    print("\n\nA different clad and gap\n" + "-" * 72)
    reference = triga_pin()
    for label, candidate in (("stainless, correlated h", reference),
                             ("zircaloy, h = 900", pin)):
        profile = candidate.solve(1.0e5)
        print(f"  {label:<26} fuel avg "
              f"{candidate.average(profile, heated_only=True) - KELVIN:6.2f} C"
              f"   wall {candidate.wall_temperature(profile, 1.0e5) - KELVIN:6.2f} C")

    print("\n  Properties, radii, mesh density, gap conductance and the\n"
          "  surface correlation are all arguments. The defaults are a\n"
          "  starting point, not a fixture.")


def energy_check():
    """The cheapest check that a mesh is assembled correctly."""
    print("\n\nEnergy balance\n" + "-" * 72)
    print(f"{'cells':>6} {'fuel avg (C)':>13} {'surface flow (W)':>17} "
          f"{'pin share (W)':>14} {'error (W)':>11}")
    for cells in (2, 5, 10, 40, 160):
        pin = triga_pin(cells=cells)
        profile = pin.solve(1.0e5)
        flow = pin.surface_heat_flow(profile, 1.0e5)
        share = 1.0e5 / pin.pin_count
        print(f"{cells:>6} "
              f"{pin.average(profile, heated_only=True) - KELVIN:>13.4f} "
              f"{flow:>17.6f} {share:>14.6f} {flow - share:>11.2e}")

    print("\n  Steady state removes exactly what it generates, at every mesh\n"
          "  density -- and the temperature is converged by about ten cells,\n"
          "  because each face carries both half-cell resistances.")


if __name__ == "__main__":
    steady_sweep()
    transient_step()
    custom_materials()
    energy_check()
