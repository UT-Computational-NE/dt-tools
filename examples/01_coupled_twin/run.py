#!/usr/bin/env python3
"""Example demonstrating coupled (cyclic) component iteration.

Two components form a feedback loop:
  - ThermalComponent computes temperature from heat flux and a
    temperature-dependent thermal resistance.
  - ResistanceComponent computes the thermal resistance from temperature.

They are mutually dependent (T depends on R, R depends on T) and must be
iterated to a self-consistent solution.  The Twin driver detects the
cycle automatically and iterates until the feedback keys converge.

Run with: python run.py
"""

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.twin import Twin


# --- Coupled Components ---


class ThermalComponent(Component):
    """Computes temperature from heat flux and thermal resistance.

    T = T_ambient + Q * R
    """

    @property
    def name(self) -> str:
        return "thermal"

    @property
    def requires(self) -> set[str]:
        return {"heat_flux", "thermal_resistance", "ambient_temp"}

    @property
    def provides(self) -> set[str]:
        return {"temperature"}

    def execute(self, ctx: Context) -> None:
        q = ctx["heat_flux"]
        r = ctx["thermal_resistance"]
        t_amb = ctx["ambient_temp"]
        ctx["temperature"] = t_amb + q * r


class ResistanceComponent(Component):
    """Computes temperature-dependent thermal resistance.

    R = R0 * (1 + alpha * (T - T_ref))
    """

    @property
    def name(self) -> str:
        return "resistance"

    @property
    def requires(self) -> set[str]:
        return {"temperature", "r0", "alpha", "t_ref"}

    @property
    def provides(self) -> set[str]:
        return {"thermal_resistance"}

    def execute(self, ctx: Context) -> None:
        t = ctx["temperature"]
        r0 = ctx["r0"]
        alpha = ctx["alpha"]
        t_ref = ctx["t_ref"]
        ctx["thermal_resistance"] = r0 * (1.0 + alpha * (t - t_ref))


class ResultFormatter(Component):
    """Formats converged results."""

    @property
    def name(self) -> str:
        return "formatter"

    @property
    def requires(self) -> set[str]:
        return {"temperature", "thermal_resistance"}

    @property
    def provides(self) -> set[str]:
        return {"report"}

    def execute(self, ctx: Context) -> None:
        ctx["report"] = (
            f"Converged: T = {ctx['temperature']:.4f} K, "
            f"R = {ctx['thermal_resistance']:.6f} K/W"
        )


# --- Main ---

def main() -> None:
    twin = Twin(max_iterations=200, tolerance=1e-10)

    twin.add_all([
        ThermalComponent(),
        ResistanceComponent(),
        ResultFormatter(),
    ])

    # Physical parameters
    twin.set_initial_data({
        "heat_flux": 100.0,       # W
        "ambient_temp": 300.0,    # K
        "r0": 0.05,              # K/W at reference temperature
        "alpha": 0.001,          # 1/K  temperature coefficient
        "t_ref": 300.0,          # K  reference temperature
        # Initial guesses for the feedback keys
        "temperature": 300.0,
        "thermal_resistance": 0.05,
    })

    print("Running coupled thermal simulation...\n")
    ctx = twin.run()

    print(f"  Temperature:        {ctx['temperature']:.4f} K")
    print(f"  Thermal resistance: {ctx['thermal_resistance']:.6f} K/W")
    print(f"\n  {ctx['report']}")

    # Verify against analytical solution:
    #   T = T_amb + Q * R0 * (1 + alpha*(T - T_ref))
    #   T - T_amb = Q * R0 + Q * R0 * alpha * (T - T_ref)
    #   Let dT = T - T_amb = T - T_ref (since T_amb == T_ref here)
    #   dT = Q*R0 + Q*R0*alpha*dT
    #   dT * (1 - Q*R0*alpha) = Q*R0
    #   dT = Q*R0 / (1 - Q*R0*alpha)
    q, r0, alpha = 100.0, 0.05, 0.001
    dt_analytic = q * r0 / (1.0 - q * r0 * alpha)
    t_analytic = 300.0 + dt_analytic
    print(f"\n  Analytical T = {t_analytic:.4f} K")
    print(f"  Error = {abs(ctx['temperature'] - t_analytic):.2e}")


if __name__ == "__main__":
    main()
