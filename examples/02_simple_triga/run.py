#!/usr/bin/env python3
"""A simplified UT TRIGA digital twin: kinetics, fuel temperature, poisons.

Four components, showing the two structures the framework exists to handle.

*A coupled group.*  Reactivity depends on fuel temperature, fuel temperature
depends on power, and power depends on reactivity.  That is a genuine cycle,
and it must be solved simultaneously within the step.  The resolver finds it
and the twin iterates it to convergence -- nobody writes the loop.

*A lagged chain.*  Xenon and samarium are driven by the flux, and the flux
depends on the poison worth, so naively they close a second cycle.  But the
poisons evolve on a timescale of hours while the step is a fraction of a
second, so they do not need to be inside the iteration.  Declaring the flux
in ``finalizes_from`` rather than ``requires`` says exactly that: read it
once the step has converged.  No edge is created, so the cycle dissolves and
the chain resolves as a plain step.

XenonSamarium is a :class:`ChainBatemanComponent` -- it declares its nuclides
and lets the framework integrate them.  See ``dt_tools/components/bateman.py``.

Run with: python run.py
"""

import numpy as np

from dt_tools import Component, Twin
from dt_tools.components import ChainBatemanComponent, DecayChain, Nuclide, Transition
from dt_tools.core.resolve import CoupledGroup

# Six-group delayed neutron data for U-235 thermal fission, and TRIGA
# parameters.  Values match rom_refactor/dt_config.py.
BETA_FRAC = np.array([0.038, 0.213, 0.188, 0.407, 0.128, 0.026])
LAMBDA = np.array([1.27e-2, 3.18e-2, 1.16e-1, 3.11e-1, 1.40e0, 3.87e0])
BETA_EFF = 0.0070      # total delayed neutron fraction, dk/k
GEN_TIME = 4.0e-5      # prompt neutron generation time, s

ALPHA_T = -1.05e-4     # fuel temperature coefficient, dk/k per degC
T_COOLANT = 30.0       # pool temperature, degC
HEAT_CAP = 1.5e4       # lumped core heat capacity, J/degC
THERM_RES = 3.0e-4     # core-to-pool thermal resistance, degC/W

P0 = 1.0e5             # initial power, W
FLUX_PER_WATT = 1.0e7  # core-average flux per watt, n/cm^2/s/W
SIGMA_F = 0.13         # macroscopic fission cross section, 1/cm
SIGMA_A_CORE = 0.25    # macroscopic absorption cross section, 1/cm

DT = 0.5               # one time grid for every component, s


class ReactivityBalance(Component):
    """Sum the reactivity contributions into the total the kinetics sees."""

    name = "reactivity_balance"
    requires = {"rho_ext", "rho_temp", "rho_xenon"}
    provides = {"rho_total"}

    def execute(self, ctx):
        ctx["rho_total"] = ctx["rho_ext"] + ctx["rho_temp"] + ctx["rho_xenon"]


class PointKinetics(Component):
    """Six-group point kinetics, implicit Euler.

    The solve runs in ``execute`` because power must respond to reactivity
    *within* the step -- that is what makes the group a genuine cycle.  It
    reads the committed precursor state and does not touch it, so repeating
    a sweep with the same reactivity gives the same answer.  ``finalize_step``
    repeats the solve once at the converged reactivity and commits it.
    """

    name = "point_kinetics"
    requires = {"rho_total"}
    provides = {"power", "flux"}
    finalizes_from = {"rho_total", "dt"}

    def __init__(self, power0=P0):
        # Steady state: C_i = beta_i * n / (lambda_i * Lambda)
        precursors = BETA_FRAC * BETA_EFF * power0 / (LAMBDA * GEN_TIME)
        self._y = np.concatenate([[power0], precursors])

    def _advance(self, rho, dt):
        """One implicit-Euler step of the 7-state kinetics system."""
        M = np.zeros((7, 7))
        M[0, 0] = (rho - BETA_EFF) / GEN_TIME
        M[0, 1:] = LAMBDA
        M[1:, 0] = BETA_FRAC * BETA_EFF / GEN_TIME
        M[1:, 1:] = -np.diag(LAMBDA)
        return np.linalg.solve(np.eye(7) - dt * M, self._y)

    def execute(self, ctx):
        power = self._advance(ctx["rho_total"], ctx.get("dt", DT))[0]
        ctx["power"] = power
        ctx["flux"] = power * FLUX_PER_WATT

    def finalize_step(self, ctx):
        self._y = self._advance(ctx["rho_total"], ctx["dt"])


class FuelTemperature(Component):
    """Lumped fuel temperature with its own thermal inertia.

    Same two-phase split: ``execute`` solves for the end-of-step temperature
    from the *committed* previous temperature, so it is repeatable;
    ``finalize_step`` commits the converged result.
    """

    name = "fuel_temperature"
    requires = {"power"}
    provides = {"fuel_temp", "rho_temp"}
    finalizes_from = {"fuel_temp"}

    def __init__(self, t0=T_COOLANT):
        self._T = t0

    def execute(self, ctx):
        dt = ctx.get("dt", DT)
        tau = THERM_RES * HEAT_CAP
        temp = (self._T + dt * (ctx["power"] / HEAT_CAP + T_COOLANT / tau)) / (
            1.0 + dt / tau
        )
        ctx["fuel_temp"] = temp
        ctx["rho_temp"] = ALPHA_T * (temp - T_COOLANT)

    def finalize_step(self, ctx):
        self._T = ctx["fuel_temp"]


class XenonSamarium(ChainBatemanComponent):
    """I-135 -> Xe-135 and Pm-149 -> Sm-149, and their reactivity worth.

    The whole integrator is inherited.  This class contributes the chain
    data and the one derived quantity the rest of the model needs.
    """

    name = "xenon_samarium"
    derived_provides = {"rho_xenon"}

    CHAIN = DecayChain(
        [
            Nuclide("i135", decay_constant=2.925e-5, fission_yield=0.0639),
            Nuclide("xe135", decay_constant=2.107e-5, absorption_xs=2.65e-18,
                    fission_yield=0.0025),
            Nuclide("pm149", decay_constant=3.63e-6, fission_yield=0.0113),
            Nuclide("sm149", absorption_xs=4.02e-20),
        ],
        [Transition("i135", "xe135"), Transition("pm149", "sm149")],
        fission_xs=SIGMA_F,
    )

    def __init__(self, initial=None):
        super().__init__(self.CHAIN, initial)

    @classmethod
    def worth(cls, inventory):
        """Poison worth, dk/k: absorption in the poisons against the core.

        A classmethod so the startup bias can be computed from an
        equilibrium inventory before any component exists.
        """
        by_name = dict(zip(cls.CHAIN.names, inventory))
        absorption = sum(
            n.absorption_xs * by_name[n.name] for n in cls.CHAIN.nuclides
        )
        return -absorption / SIGMA_A_CORE

    def write_derived(self, ctx):
        """Publish the poison worth alongside the concentrations."""
        ctx["rho_xenon"] = self.worth(self.inventory)


# --- Consistent initial condition -----------------------------------
#
# A twin started away from steady state spends the first minutes relaxing
# towards it, and that relaxation swamps whatever transient is under study.
# So the model starts at equilibrium in every variable, with rho_ext biased
# to exactly cancel the temperature defect and the poison worth -- which is
# what rod withdrawal does in the real reactor.

T_EQ = T_COOLANT + P0 * THERM_RES
FLUX_EQ = P0 * FLUX_PER_WATT
N_EQ = XenonSamarium.CHAIN.equilibrium(FLUX_EQ)
RHO_BIAS = -(ALPHA_T * (T_EQ - T_COOLANT) + XenonSamarium.worth(N_EQ))


def build_twin():
    return Twin().add_all([
        ReactivityBalance(),
        PointKinetics(P0),
        FuelTemperature(T_EQ),
        XenonSamarium(N_EQ),
    ])


def main():
    twin = build_twin()
    static = {"dt": DT, "rho_ext": 0.0, "rho_temp": 0.0}

    print("Resolved plan\n" + "-" * 60)
    for i, s in enumerate(twin.validate(static), 1):
        if isinstance(s, CoupledGroup):
            print(f"  [{i}] CoupledGroup {list(s.names)}")
            print(f"        feedback keys: {sorted(s.feedback_keys)}")
        else:
            print(f"  [{i}] {s.name}")

    print(f"""
  Started at equilibrium: {P0/1e3:.0f} kW, {T_EQ:.0f} C, poisons saturated.
  rho_ext is biased {RHO_BIAS/BETA_EFF:+.3f}$ to hold it critical there --
  the temperature defect plus the poison worth.

  At t=0 a further +0.15$ is inserted. Power rises until the negative
  temperature coefficient cancels the step, then the poisons readjust to
  the new flux over the following hours.
""")
    print(f"{'t (h)':>7} {'power (kW)':>11} {'T_fuel (C)':>11} "
          f"{'rho_temp ($)':>13} {'rho_xe ($)':>11} {'Xe-135':>11}")

    steps = int(6 * 3600 / DT)
    for n in range(1, steps + 1):
        ctx = twin.step({**static, "rho_ext": RHO_BIAS + 0.15 * BETA_EFF})
        if n % (3600 // int(DT * 2)) == 0 or n == 1:
            print(f"{n * DT / 3600:>7.2f} {ctx['power'] / 1e3:>11.3f} "
                  f"{ctx['fuel_temp']:>11.2f} {ctx['rho_temp'] / BETA_EFF:>13.4f} "
                  f"{ctx['rho_xenon'] / BETA_EFF:>11.4f} {ctx['n_xe135']:>11.3e}")


if __name__ == "__main__":
    main()
