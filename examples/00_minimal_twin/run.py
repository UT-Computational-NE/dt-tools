#!/usr/bin/env python3
"""Minimal example demonstrating the dt_tools plug-and-play component system.

This example shows how to:
1. Define custom components with requires/provides contracts
2. Assemble components into a Twin
3. Run the simulation and access results

Run with: python run.py
"""

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.twin import Twin


# --- Define Components ---


class TemperatureReader(Component):
    """Reads raw temperature and converts to Kelvin."""

    @property
    def name(self) -> str:
        return "temperature_reader"

    @property
    def requires(self) -> set[str]:
        return {"raw_temp_celsius"}

    @property
    def provides(self) -> set[str]:
        return {"temperature_kelvin"}

    def execute(self, ctx: Context) -> None:
        celsius = ctx["raw_temp_celsius"]
        ctx["temperature_kelvin"] = celsius + 273.15
        print(f"  [TemperatureReader] {celsius}°C -> {ctx['temperature_kelvin']}K")


class PressureReader(Component):
    """Reads raw pressure and converts to Pascals."""

    @property
    def name(self) -> str:
        return "pressure_reader"

    @property
    def requires(self) -> set[str]:
        return {"raw_pressure_bar"}

    @property
    def provides(self) -> set[str]:
        return {"pressure_pascal"}

    def execute(self, ctx: Context) -> None:
        bar = ctx["raw_pressure_bar"]
        ctx["pressure_pascal"] = bar * 100000
        print(f"  [PressureReader] {bar} bar -> {ctx['pressure_pascal']} Pa")


class IdealGasCalculator(Component):
    """Calculates gas density using ideal gas law: ρ = PM/(RT)."""

    # Molar mass of air (kg/mol)
    MOLAR_MASS_AIR = 0.02897

    # Universal gas constant (J/(mol·K))
    GAS_CONSTANT = 8.314

    @property
    def name(self) -> str:
        return "gas_calculator"

    @property
    def requires(self) -> set[str]:
        return {"temperature_kelvin", "pressure_pascal"}

    @property
    def provides(self) -> set[str]:
        return {"density"}

    def execute(self, ctx: Context) -> None:
        T = ctx["temperature_kelvin"]
        P = ctx["pressure_pascal"]
        # Ideal gas law: ρ = PM/(RT)
        density = (P * self.MOLAR_MASS_AIR) / (self.GAS_CONSTANT * T)
        ctx["density"] = density
        print(f"  [GasCalculator] Density = {density:.4f} kg/m³")


class ResultFormatter(Component):
    """Formats results into a summary report."""

    @property
    def name(self) -> str:
        return "formatter"

    @property
    def requires(self) -> set[str]:
        return {"temperature_kelvin", "pressure_pascal", "density"}

    @property
    def provides(self) -> set[str]:
        return {"report"}

    def execute(self, ctx: Context) -> None:
        report = (
            f"\n{'='*40}\n"
            f"  Gas Properties Report\n"
            f"{'='*40}\n"
            f"  Temperature: {ctx['temperature_kelvin']:.2f} K\n"
            f"  Pressure:    {ctx['pressure_pascal']:.0f} Pa\n"
            f"  Density:     {ctx['density']:.4f} kg/m³\n"
            f"{'='*40}"
        )
        ctx["report"] = report


def main() -> None:
    """Run the minimal twin example."""
    print("=" * 50)
    print("  dt_tools Minimal Example: Ideal Gas Calculator")
    print("=" * 50)

    # Create the twin and add components (in any order!)
    twin = Twin()
    twin.add(ResultFormatter())
    twin.add(IdealGasCalculator())
    twin.add(TemperatureReader())
    twin.add(PressureReader())

    # Validate the component graph before running
    print("\n[1] Validating component graph...")
    execution_order = twin.validate(
        {"raw_temp_celsius": 0, "raw_pressure_bar": 0}
    )
    print(f"    Execution order: {[c.name for c in execution_order]}")

    # Run the simulation with input data
    print("\n[2] Running simulation...")
    ctx = twin.run({
        "raw_temp_celsius": 25.0,  # Room temperature
        "raw_pressure_bar": 1.013,  # Atmospheric pressure
    })

    # Access results
    print("\n[3] Results:")
    print(ctx["report"])

    # Demonstrate running again with different inputs
    print("\n[4] Running with different conditions (high altitude)...")
    ctx2 = twin.run({
        "raw_temp_celsius": -20.0,  # Cold
        "raw_pressure_bar": 0.5,    # Low pressure
    })
    print(ctx2["report"])


if __name__ == "__main__":
    main()
