# 02 — A simplified UT TRIGA twin

Seven components: reactivity balance, point kinetics, flux normalisation,
radial fuel conduction, temperature feedback, xenon/samarium, and a pin-power
surrogate. It is the smallest model that shows both structures the framework
exists to handle.

```
[1] xenon_samarium
[2] CoupledGroup ['temperature_feedback', 'reactivity_balance',
                  'point_kinetics', 'fuel_temperature']
      feedback keys: ['fuel_temp']
[3] flux_normalisation
[4] pin_power
```

## The coupled group

Reactivity depends on fuel temperature, fuel temperature depends on power,
and power depends on reactivity. That is a real cycle and has to be solved
simultaneously *within* the step. The resolver finds it and the twin iterates
it to convergence — no one writes the loop, and no one picks the order.

## The lagged chain

Xenon and samarium are driven by the flux, and the flux depends on their
poison worth, so naively they close a second cycle. But they evolve over
hours while the step is half a second, so they do not belong inside the
iteration.

Declaring the flux in `finalizes_from` instead of `requires` says exactly
that: *read it once the step has converged.* No dependency edge is created,
so the cycle dissolves and the chain resolves as a plain step. This is the
one modelling decision in the example that is worth understanding — it is
how a component consumes a quantity it also helps produce.

## The two-phase split

`execute` may be called many times per step while the group iterates, so it
has to be repeatable. Every component here keeps its state private and
advances it exactly once, in `finalize_step`:

| component | `execute` | `finalize_step` |
|---|---|---|
| `point_kinetics` | solve for power from the *committed* precursors | commit precursors at the converged reactivity |
| `fuel_temperature` | solve the pin from the *committed* profile | commit the profile |
| `xenon_samarium` | report the current inventory | advance the inventory one Bateman step |

Point kinetics and the pin solve inside `execute` because power and
temperature must respond to reactivity within the step — that is what makes
the cycle real. Both read committed state without touching it, so a repeated
sweep gives a repeated answer.

`temperature_feedback` holds no state at all; it is a pure function of the
fuel temperature.

## Point kinetics comes from the library

`point_kinetics` is `PointKinetics` from `dt_tools.components`, and the
six-group U-235 data comes with it rather than being restated here:

```python
PointKinetics(
    KineticsParameters(
        U235_THERMAL_6GROUP,
        beta_eff=BETA_EFF,
        generation_time=GEN_TIME,
    )
).initialise(power=P0)
```

The group count is read from the data, so one, six or eight groups all work
without touching the solver. Any of `beta_eff`, the generation time, the
source, or even the per-group arrays may be a constant, a table, or a
function of the context — `beta_eff` and `Λ` do genuinely move with core
state, and the relative delayed fractions shift as plutonium builds in.
Whatever a parameter declares that it reads lands in the component's
`requires`, where the resolver checks it.

**Reactivity is absolute Δk/k here, never dollars.** The two differ by
1/β ≈ 140 and nothing in the equations can tell them apart, so the component
says so in its docstring and its errors. Dollars appear in this example only
for display, by dividing at print time.

`initialise(power)` puts the precursors at the inventory that holds that
power at zero reactivity, so the run does not open with a spurious transient
while they fill up.

`flux_normalisation` is a separate four-line component, because flux per watt
is a calibration of *this* core rather than part of the kinetics — the
library component provides power and knows nothing about how many neutrons
that implies.

## Fuel temperature is a real conduction solve

`fuel_temperature` is `FuelTemperature(triga_pin())` — a radial
finite-volume solve through the zirconium rod, the fuel annulus, the helium
gap and the clad, with temperature-dependent properties. The solver is
`dt_tools`'; the element is this repository's `fixtures/triga.py`, because
the library carries no facility's hardware. The example contributes the
geometry choice and nothing else:

```python
FuelTemperature(triga_pin()).initialise(P0)
```

It replaced a lumped capacity with a fixed resistance to the coolant, and the
difference is not cosmetic. After the same +0.15\$ insertion the lumped model
settled at **133.3 kW** and the pin settles at **127.8 kW**, because the pin
sheds heat *better* as it heats up: the fuel conductivity rises with
temperature and the surface coefficient rises with power. A constant K/kW
cannot represent that.

Splitting `temperature_feedback` out of the conduction solve is deliberate.
The pin knows how hot it is; only the core physics knows what that is worth in
reactivity. The two are then replaceable independently.

**One thing to notice:** adding the conduction solve changed which edge the
resolver cuts — the feedback key moved from `rho_temp` to `fuel_temp`, so
`fuel_temp` is what now needs seeding. Which key that is remains an internal
detail of the resolver, and it names the one you are missing when you get it
wrong.

## Xenon/samarium comes from the framework

`XenonSamarium` inherits `ChainBatemanComponent`, and the chain itself comes
from the library, so the nuclear data is stated once for every model that
wants it:

```python
def poison_chain(doppler=False):
    return xenon_samarium_chain(SIGMA_F, xe135_xs=...)


class XenonSamarium(ChainBatemanComponent):
    name = "xenon_samarium"
    derived_provides = {"rho_xenon"}

    def write_derived(self, ctx):
        ctx["rho_xenon"] = self._worth
```

The worth reads its cross sections back off the chain, via
`chain.macroscopic_absorption(inventory)`, rather than restating them. Two
copies of a number are two things to keep in step, and it is always the copy
that goes stale.

## State-dependent cross sections

A constant cross section is the exception. Absorption in a resonance
absorber broadens with fuel temperature; a macroscopic cross section tracks
burnup and coolant density. Passing one is the whole change:

```python
xe135_xs = Function(
    lambda ctx: XE135_XS_REF * (T_REF_K / (ctx["fuel_temp"] + 273.15)) ** 0.5,
    depends_on={"fuel_temp"},
)
chain = xenon_samarium_chain(SIGMA_F, xe135_xs=xe135_xs)
```

The hard part is not evaluating such a cross section — any callable does
that — but *knowing what it reads*, three levels below the component that
has to declare it. So a `CrossSection` declares its dependencies, and they
propagate on their own:

```
Xe-135 absorption constant:
  chain.depends_on         = {}
  component.requires       = {}
  component.finalizes_from = ['dt', 'flux']

Xe-135 absorption Doppler-broadened:
  chain.depends_on         = {'fuel_temp'}
  component.requires       = {}
  component.finalizes_from = ['dt', 'flux', 'fuel_temp']
```

A model that forgets to provide `fuel_temp` now fails at resolve time
instead of integrating the wrong chain.

Note what did **not** change: `requires` is still empty. The temperature is
read at finalize time, so it creates no dependency edge, no new cycle, and
the execution plan is identical either way.

### One consequence worth understanding

The poison worth is computed in `finalize_step`, not in `execute`. This
component runs *first* in the plan — it has no `requires`, precisely so it
stays out of the cycle — so at execute time `fuel_temp` has not been
computed yet this step, and a temperature-dependent cross section cannot be
evaluated there.

At finalize time the step has converged and every key is available. So the
worth is evaluated once, then simply reported on the following sweeps —
exactly the same lag the inventory itself carries, for exactly the same
reason.

## A surrogate for what the twin cannot compute

The fifth component reconstructs the **radial pin power distribution** — all
114 pin powers — from two numbers the twin already has. It is the shape of
thing a surrogate is for: a detector cannot see it, and a full-core solve is
far too slow to run every step.

```python
PredictionComponent(PinPowerSurrogate(), name="pin_power",
                    predict=predict_pin_power)
```

`PredictionComponent` takes `requires` and `provides` **straight off the
strategy** — the strategy already declares its input and predicted features,
so there is nothing to restate and nothing to keep in step:

```python
component.requires == set(strategy.input_features)          # True
component.provides == set(strategy.predicted_feature_names) # True
```

`PinPowerSurrogate` **is a real `PredictionStrategy`** — it subclasses
[`ml_tools`](https://github.com/veracity-nuclear/ml_tools)' own base class, so
this runs through ml_tools' prediction machinery rather than a look-alike.
Its `train` is a no-op because the model is closed form; swapping in a fitted
GBM or neural net changes nothing on the dt_tools side.

Two things a closed-form strategy has to know:

- `_predicted_feature_sizes` is normally set while training, from the shape of
  the target data. A strategy that never trains has to state how wide its
  output is, or postprocessing has nothing to slice with.
- `_predict_one` receives the preprocessed inputs as `(timesteps, features)`
  in `input_features` order and returns `(timesteps, width)`.

This example is therefore the one place `dt_tools` needs `ml_tools` installed,
and the CI examples job installs it. Everything else — the library, the tests,
the other examples — runs without it, which the `core installs without extras`
job checks on every push. `PredictionComponent` itself never imports
`ml_tools` at module load; only the prediction call does, on first use.

### Where the resolver puts it

```
[3] pin_power
```

On its own, after the coupled group. It consumes the group's converged power
and fuel temperature and feeds nothing back, so it forms no cycle — the
resolver works that out from the declarations without being told.

### What it produces

```
       t  power (kW)  T_fuel (C)  peak pin (W)  peaking
   0.5 s     120.778       58.04       1369.82   1.2929
    10 s     142.445       60.97       1610.06   1.2885
  60 min     127.803       67.95       1432.82   1.2781
```

The peaking factor falls as the fuel heats, because Doppler broadening
flattens the distribution. The pin powers sum back to the core power exactly
— a surrogate that loses energy is worse than no surrogate.

## Starting at equilibrium

A twin started away from steady state spends its first minutes relaxing
towards it, and that relaxation swamps whatever transient is under study. So
the model starts at equilibrium in every variable — including the poisons,
via `DecayChain.equilibrium(flux)` — with `rho_ext` biased to cancel the
temperature defect and the poison worth. That bias is what rod withdrawal
does in the real reactor.

## What it shows

A +0.15\$ insertion on top of that equilibrium:

```
       t  power (kW)  T_fuel (C)  T_clad (C)  rho_temp ($)  rho_xe ($)
   0.5 s     120.778       58.04       44.78       -0.5706     -1.3457
    10 s     142.445       60.97       46.50       -0.6145     -1.3457
    30 s     140.050       66.20       49.99       -0.6930     -1.3457
   1 min     129.252       68.18       51.40       -0.7227     -1.3457
   2 min     127.421       67.88       51.22       -0.7183     -1.3456
  60 min     127.803       67.95       51.26       -0.7193     -1.3453
```

The prompt jump takes power to 121 kW, delayed neutrons carry it to a peak
near 142 kW while the fuel is still cold, and the temperature coefficient then
pulls it back to 127.8 kW. Fuel and clad settle on visibly different
timescales — which is the thing a single lumped capacity cannot show, since it
has only one.

Two checks by hand. The temperature coefficient has to absorb the insertion,
so the fuel must rise by 0.15 × β / |α_T| = **10.0 °C**; it rises 9.91. And
solving the pin directly at the settled 127.8 kW gives **67.95 °C**, exactly
what the transient reaches.

## Run it

```bash
python run.py
```

Requires numpy: `pip install "reactor-dt-tools[physics]"`.
