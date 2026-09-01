# 02 — A simplified UT TRIGA twin

Four components: reactivity balance, point kinetics, fuel temperature, and
xenon/samarium. It is the smallest model that shows both structures the
framework exists to handle.

```
[1] xenon_samarium
[2] CoupledGroup ['reactivity_balance', 'point_kinetics', 'fuel_temperature']
      feedback keys: ['rho_temp']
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
| `fuel_temperature` | solve for end-of-step T from the *committed* T | commit T |
| `xenon_samarium` | report the current inventory | advance the inventory one Bateman step |

Point kinetics and fuel temperature solve inside `execute` because power and
temperature must respond to reactivity within the step — that is what makes
the cycle real. Both read committed state without touching it, so a repeated
sweep gives a repeated answer, and both redo the solve once at the converged
value in `finalize_step`. The duplicated solve is a 7×7 system; correctness
is worth more than avoiding it.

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
  t (h)  power (kW)  T_fuel (C)  rho_temp ($)  rho_xe ($)      Xe-135
   0.00     119.314       60.58       -0.4587     -1.3905   3.639e+14
   0.50     133.421       70.03       -0.6004     -1.3901   3.637e+14
   ...
   6.00     130.259       69.08       -0.5862     -1.4044   3.732e+14
```

Power rises until the negative temperature coefficient cancels the step,
then the poisons readjust to the higher flux over the following hours.

Both numbers check out by hand. The temperature coefficient must absorb the
insertion, so ΔT = 0.15 × β / |α_T| = 10.0 °C, against 10.03 °C observed;
that puts the new power at (70 − 30)/R = 133.3 kW, against 133.4 kW.

## Run it

```bash
python run.py
```

Requires numpy: `pip install dt_tools[physics]`.
