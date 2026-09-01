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
from dt_tools.components import (ChainBatemanComponent, Function,
                                 xenon_samarium_chain)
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


XE135_XS_REF = 2.65e-18   # Xe-135 absorption at 293 K, cm^2
T_REF_K = 293.0


def poison_chain(doppler=False):
    """The standard Xe/Sm chain, optionally Doppler-broadened.

    With ``doppler=True`` the Xe-135 absorption cross section becomes a
    function of the fuel temperature the twin is already computing.  Nothing
    else in the model changes: the cross section declares that it reads
    ``fuel_temp``, the chain unions that into ``depends_on``, and the
    component folds it into ``finalizes_from``, where the resolver checks
    it.  Forget to provide the key and it fails at resolve time.
    """
    xe135_xs = None
    if doppler:
        xe135_xs = Function(
            lambda ctx: XE135_XS_REF * (T_REF_K / (ctx["fuel_temp"] + 273.15)) ** 0.5,
            depends_on={"fuel_temp"},
        )
    return xenon_samarium_chain(SIGMA_F, xe135_xs=xe135_xs)


def poison_worth(chain, inventory, state=None):
    """Poison absorption against core absorption, in dk/k.

    Reads the cross sections back off the chain rather than restating them,
    so the worth cannot drift from the chain actually being integrated.
    """
    return -chain.macroscopic_absorption(inventory, state or {}) / SIGMA_A_CORE


class XenonSamarium(ChainBatemanComponent):
    """I-135 -> Xe-135 and Pm-149 -> Sm-149, and their reactivity worth.

    The chain data comes from the library and the integrator is inherited.
    This class contributes one thing: the poison worth.

    That worth is computed in ``finalize_step``, not in ``execute``, for a
    reason worth understanding.  This component runs *first* in the plan --
    it has no requires, precisely so it stays out of the cycle -- so at
    execute time ``fuel_temp`` has not been computed yet this step.  A
    temperature-dependent cross section cannot be evaluated there.  At
    finalize time the whole step has converged and every key is available,
    so the worth is evaluated once and simply reported on the next sweep.

    That is the same lag the inventory itself carries, and for the same
    reason.
    """

    name = "xenon_samarium"
    derived_provides = {"rho_xenon"}

    def __init__(self, chain, initial=None, state=None):
        super().__init__(chain, initial)
        self._worth = poison_worth(chain, self.inventory, state)

    def write_derived(self, ctx):
        ctx["rho_xenon"] = self._worth

    def finalize_step(self, ctx):
        super().finalize_step(ctx)
        self._worth = poison_worth(self.chain, self.inventory, ctx)


# --- Consistent initial condition -----------------------------------
#
# A twin started away from steady state spends the first minutes relaxing
# towards it, and that relaxation swamps whatever transient is under study.
# So the model starts at equilibrium in every variable, with rho_ext biased
# to exactly cancel the temperature defect and the poison worth -- which is
# what rod withdrawal does in the real reactor.

T_EQ = T_COOLANT + P0 * THERM_RES
FLUX_EQ = P0 * FLUX_PER_WATT


EQ_STATE = {"fuel_temp": T_EQ}
_CHAIN_EQ = poison_chain()
_N_EQ = _CHAIN_EQ.equilibrium(FLUX_EQ, EQ_STATE)
RHO_BIAS = -(
    ALPHA_T * (T_EQ - T_COOLANT) + poison_worth(_CHAIN_EQ, _N_EQ, EQ_STATE)
)


def build_twin(doppler=False):
    chain = poison_chain(doppler)
    return Twin().add_all([
        ReactivityBalance(),
        PointKinetics(P0),
        FuelTemperature(T_EQ),
        XenonSamarium(chain, chain.equilibrium(FLUX_EQ, EQ_STATE), EQ_STATE),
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


def doppler_demo():
    """Show what a state-dependent cross section changes -- and what it does not."""
    print("\n\nState-dependent cross sections\n" + "=" * 60)
    for label, doppler in (("constant", False), ("Doppler-broadened", True)):
        chain = poison_chain(doppler)
        poisons = XenonSamarium(chain, chain.equilibrium(FLUX_EQ, EQ_STATE), EQ_STATE)
        print(f"\n  Xe-135 absorption {label}:")
        print(f"    chain.depends_on      = {set(chain.depends_on) or '{}'}")
        print(f"    component.requires    = {poisons.requires or '{}'}")
        print(f"    component.finalizes_from = {sorted(poisons.finalizes_from)}")

    print("""
  Declaring the cross section is the whole change. The key it reads
  propagates on its own -- cross section to chain to component to resolver
  -- so a model that forgets to provide fuel_temp fails at resolve time
  rather than integrating the wrong chain.

  Note what did *not* change: requires is still empty. The temperature is
  read at finalize time, so it creates no dependency edge and no new cycle.
  The execution plan is identical either way.""")


if __name__ == "__main__":
    main()
    doppler_demo()
