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
                                 FuelTemperature, triga_pin,
                                 xenon_samarium_chain)
from dt_tools.components.ml import PredictionComponent
from dt_tools.core.resolve import CoupledGroup
from ml_tools.model.feature_processor import NoProcessing
from ml_tools.model.prediction_strategy import PredictionStrategy

# Six-group delayed neutron data for U-235 thermal fission, and TRIGA
# parameters.  Values match rom_refactor/dt_config.py.
BETA_FRAC = np.array([0.038, 0.213, 0.188, 0.407, 0.128, 0.026])
LAMBDA = np.array([1.27e-2, 3.18e-2, 1.16e-1, 3.11e-1, 1.40e0, 3.87e0])
BETA_EFF = 0.0070      # total delayed neutron fraction, dk/k
GEN_TIME = 4.0e-5      # prompt neutron generation time, s

ALPHA_T = -1.05e-4     # fuel temperature coefficient, dk/k per K
T_COOLANT = 293.15     # pool temperature, K

P0 = 1.0e5             # initial power, W
FLUX_PER_WATT = 1.0e7  # core-average flux per watt, n/cm^2/s/W
SIGMA_F = 0.13         # macroscopic fission cross section, 1/cm
SIGMA_A_CORE = 0.25    # macroscopic absorption cross section, 1/cm

DT = 0.5               # one time grid for every component, s
NUM_PINS = 114         # fuel elements in the core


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


class TemperatureFeedback(Component):
    """Reactivity from the fuel temperature.

    Split out from the conduction solve rather than bundled into it. The
    pin knows how hot it is; only the core physics knows what that is worth
    in reactivity, and the two are replaceable independently.
    """

    name = "temperature_feedback"
    requires = {"fuel_temp"}
    provides = {"rho_temp"}

    def execute(self, ctx):
        ctx["rho_temp"] = ALPHA_T * (ctx["fuel_temp"] - T_COOLANT)


XE135_XS_REF = 2.65e-18   # Xe-135 absorption at 293 K, cm^2
T_REF_K = 293.15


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
            lambda ctx: XE135_XS_REF * (T_REF_K / ctx["fuel_temp"]) ** 0.5,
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


class PinPowerSurrogate(PredictionStrategy):
    """Reconstructs the radial pin power distribution.

    A real ``ml_tools`` strategy, not a look-alike: it subclasses
    ``PredictionStrategy``, so
    :class:`~dt_tools.components.ml.PredictionComponent` reads its wiring off
    it and predicts through ml_tools' own machinery. ``train`` is a no-op
    because this one is closed form -- swapping in a fitted GBM or neural net
    changes nothing on the dt_tools side.

    The quantity is what a detector cannot see and a full-core solve is too
    slow to give every step. It is reconstructed from two numbers the twin
    already has: the core power sets the level, and the fuel temperature sets
    the shape, because Doppler broadening flattens the distribution as the
    fuel heats.
    """

    def __init__(self):
        super().__init__()
        self.input_features = {"power": NoProcessing(),
                               "fuel_temp": NoProcessing()}
        self.predicted_features = {"pin_power": NoProcessing()}

        # Normally set while training, from the shape of the target data.
        # A closed-form strategy never trains, so it has to say how wide its
        # output is or postprocessing has nothing to slice with.
        self._predicted_feature_sizes = {"pin_power": NUM_PINS}

    @property
    def isTrained(self) -> bool:
        """Always: there is nothing to fit."""
        return True

    def train(self, train_data, test_data=None, num_procs=1) -> None:
        """No-op. A closed form has nothing to learn."""

    @classmethod
    def read_from_file(cls, file_name):
        """Rebuild from nothing; the closed form carries no parameters."""
        return cls()

    def _params_to_dict(self):
        """No hyperparameters to record."""
        return {}

    def _predict_one(self, state_series):
        """Predict one series of states.

        Receives the preprocessed inputs as ``(timesteps, features)`` in
        ``input_features`` order, and returns ``(timesteps, NUM_PINS)``.
        """
        predicted = []
        for power, fuel_temp in np.atleast_2d(state_series):
            average = power / NUM_PINS
            peaking = 1.35 - 1.5e-3 * (fuel_temp - T_COOLANT)

            # A cosine across the core, rescaled to mean exactly 1 and peak
            # exactly `peaking`. Dividing a raw cosine by its mean would not
            # do that -- it would leave the peak-to-average somewhere else,
            # and the parameter would no longer mean what it is named.
            radius = np.linspace(-1.0, 1.0, NUM_PINS)
            cosine = np.cos(0.5 * np.pi * radius)
            shape = 1.0 + (peaking - 1.0) * (cosine - cosine.mean()) / (
                cosine.max() - cosine.mean()
            )
            predicted.append(average * shape)
        return np.asarray(predicted)


# --- Consistent initial condition -----------------------------------
#
# A twin started away from steady state spends the first minutes relaxing
# towards it, and that relaxation swamps whatever transient is under study.
# So the model starts at equilibrium in every variable, with rho_ext biased
# to exactly cancel the temperature defect and the poison worth -- which is
# what rod withdrawal does in the real reactor.

# The pin, and the fuel temperature it settles at on the initial power.
PIN = triga_pin()
T_EQ = PIN.average(PIN.solve(P0), heated_only=True)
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
        FuelTemperature(triga_pin()).initialise(P0),
        TemperatureFeedback(),
        XenonSamarium(chain, chain.equilibrium(FLUX_EQ, EQ_STATE), EQ_STATE),
        PredictionComponent(PinPowerSurrogate(), name="pin_power"),
    ])


def main():
    twin = build_twin()
    # Seeding fuel_temp, not rho_temp: adding the conduction solve changed
    # which edge the resolver cuts, and it says so by name when it is wrong.
    static = {"dt": DT, "rho_ext": 0.0, "fuel_temp": T_EQ}

    print("Resolved plan\n" + "-" * 60)
    for i, s in enumerate(twin.validate(static), 1):
        if isinstance(s, CoupledGroup):
            print(f"  [{i}] CoupledGroup {list(s.names)}")
            print(f"        feedback keys: {sorted(s.feedback_keys)}")
        else:
            print(f"  [{i}] {s.name}")

    print(f"""
  Started at equilibrium: {P0/1e3:.0f} kW, {T_EQ-273.15:.0f} C fuel, poisons saturated.
  rho_ext is biased {RHO_BIAS/BETA_EFF:+.3f}$ to hold it critical there --
  the temperature defect plus the poison worth.

  At t=0 a further +0.15$ is inserted. Power jumps, then falls back as the
  fuel heats and its negative coefficient cancels the step. The poisons
  follow the new flux over the hour after that.
""")
    print(f"{'t':>8} {'power (kW)':>11} {'T_fuel (C)':>11} {'T_clad (C)':>11} "
          f"{'rho_temp ($)':>13} {'rho_xe ($)':>11} {'peak pin (W)':>13} "
          f"{'peaking':>8}")

    marks = {1: "0.5 s", 20: "10 s", 60: "30 s", 120: "1 min", 240: "2 min",
             600: "5 min", 1200: "10 min", 2400: "20 min", 3600: "30 min",
             7200: "60 min"}
    for step in range(1, 7201):
        ctx = twin.step({**static, "rho_ext": RHO_BIAS + 0.15 * BETA_EFF})
        if step in marks:
            pins = ctx["pin_power"]
            print(f"{marks[step]:>8} {ctx['power']/1e3:>11.3f} "
                  f"{ctx['fuel_temp']-273.15:>11.2f} "
                  f"{ctx['clad_temp']-273.15:>11.2f} "
                  f"{ctx['rho_temp']/BETA_EFF:>13.4f} "
                  f"{ctx['rho_xenon']/BETA_EFF:>11.4f} "
                  f"{pins.max():>13.2f} {pins.max()/pins.mean():>8.4f}")

    pins = ctx["pin_power"]
    settled = PIN.average(PIN.solve(ctx["power"]), heated_only=True)
    print(f"""
  The surrogate reconstructs all {NUM_PINS} pin powers from two numbers the
  twin already has. They sum to {pins.sum()/1e3:.3f} kW against the
  {ctx['power']/1e3:.3f} kW the kinetics produced -- a surrogate that loses
  energy is worse than no surrogate -- and the peaking factor fell from
  {1.35 - 1.5e-3*(T_EQ-T_COOLANT):.4f} at the starting temperature to
  {pins.max()/pins.mean():.4f} as the fuel heated.

  It requires only power and fuel_temp and provides pin_power, so the resolver
  placed it after the coupled group on its own -- it consumes the group's
  answer without feeding anything back in.""")
    print(f"""
  The fuel lags: at 10 s it is still climbing, and settles over a few
  minutes. Fuel and clad move on visibly different timescales, which is what
  resolving them separately buys -- a lumped capacity has only one.

  The steady pin temperature at the final {ctx['power']/1e3:.1f} kW is
  {settled-273.15:.2f} C, against {ctx['fuel_temp']-273.15:.2f} C reached here.
""")


def doppler_demo():
    """Show what a state-dependent cross section changes -- and what it does not."""
    print("\n\nState-dependent cross sections\n" + "=" * 60)
    for label, doppler in (("constant", False), ("Doppler-broadened", True)):
        chain = poison_chain(doppler)
        poisons = XenonSamarium(
            chain, chain.equilibrium(FLUX_EQ, EQ_STATE), EQ_STATE
        )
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
