# dt_tools

Physics and orchestration components for digital twins of nuclear reactors: kinetics, depletion, thermal and cross-section models that a twin steps through time alongside the plant.

## Kinetics

**Reactivity**:
The fractional departure of the multiplication factor from critical, Δk/k. Always absolute, never in dollars or cents.
_Avoid_: rho in dollars, excess reactivity (for this quantity)

**Point kinetics**:
The model that advances power and delayed-neutron precursor inventories in time from a given reactivity history.
_Avoid_: forward kinetics, PKE solver

**Inverse point kinetics**:
The model that reconstructs the reactivity history that produced a given (measured) power history.
_Avoid_: reactivity meter, inverse kinetics method, IK

**Critical equilibrium**:
The steady state at zero reactivity, with the precursor inventories that hold a given power constant.
_Avoid_: steady state (unqualified), initialized state

**Source-driven equilibrium**:
The steady state of a subcritical reactor, in which a neutron source holds a finite power against a negative reactivity.
_Avoid_: subcritical multiplication state

## Measurement

**Bad sample**:
A measured value that is missing, not finite, or outside the range the quantity can physically take.
_Avoid_: dropout (one cause of a bad sample, not the concept), glitch

**Gap**:
A run of one or more consecutive bad samples.
_Avoid_: outage, dropout

## Checkpoints

**State**:
What a twin evolves as it steps: a precursor inventory, a temperature profile, a filter's variance.
_Avoid_: whatever has moved since construction

**Configuration**:
What a person chose for an object, such as its parameters and settings, whether given at construction or edited afterwards.
_Avoid_: constructor arguments, settings (for the whole)

**Checkpoint**:
A twin saved as its configuration and its state, enough to step on exactly as the original would have.
_Avoid_: snapshot, restart file
