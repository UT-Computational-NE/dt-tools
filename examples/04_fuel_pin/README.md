# 04 — Fuel pin temperatures, steady state and transient

A radial heat-conduction solve for a clad fuel pin. Fuel and clad are
resolved separately, thermal properties depend on temperature, and both the
steady and transient problems come out of the same assembly.

```bash
python run.py
```

## The pin

A stack of concentric layers, read from the centre out:

```python
FuelPin([
    Layer(triga_zirconium(), thickness=0.003175, cells=10),
    Layer(triga_fuel(), thickness=0.014986, cells=10, generates_heat=True),
    Gap(thickness=6.35e-5, conductance=2840.0),
    Layer(triga_clad(), thickness=5.08e-4, cells=10),
], length=0.381, coolant_temperature=293.15,
   surface_htc=triga_surface_htc, pin_count=114)
```

A `Layer` is meshed. A `Gap` is not — it occupies radial space but carries
only a contact conductance, because a helium gap has negligible heat capacity
and its own conduction is not worth resolving. `triga_pin()` returns exactly
the stack above.

## Properties are arguments, not fixtures

Every property may be a number, polynomial coefficients in ascending powers
of temperature, or any callable:

```python
Material("clad", conductivity=[10.75, 0.013], heat_capacity=4.0344e6)
Material.from_density("zircaloy", conductivity=[12.767, -5.4e-4, 9.0e-6],
                      density=6560.0, specific_heat=[255.66, 0.1024])
```

The same holds for the radii, the mesh density, the gap conductance, the
coolant temperature, and the surface heat transfer correlation. The TRIGA
values are defaults so that a working pin is one call; nothing in the solver
knows what a TRIGA is.

## Where the temperature drop sits

```
   power  centreline  fuel avg  fuel surf  clad wall  gap drop  film drop
    (kW)         (C)       (C)        (C)        (C)       (C)        (C)
      10        24.5      23.9       23.4       22.5       0.8        2.5
     100        62.9      57.9       53.2       44.4       8.1       24.4
     500       200.4     178.7      157.9      114.8      40.0       94.8
```

The rise is *not* proportional to power. The fuel conductivity climbs with
temperature and the surface coefficient climbs with power, so the pin gets
relatively better at shedding heat as it heats up. That is the reason to
solve this rather than assume a constant K/kW.

The gap carries the largest single drop, which is what a lumped fuel-plus-clad
capacity throws away.

**One caveat the example prints too:** the clad wall passes 100 °C at about
388 kW, so a single-phase surface correlation is out of its range above that.
The solver does not know this — it is the correlation's limit, not the
numerics'. Substitute one that covers boiling before trusting those rows.

## Steady versus transient

`pin.solve(power)` is the steady state. `pin.solve(power, previous, dt)` is one
implicit-Euler step. The component wraps either:

```python
FuelTemperature(triga_pin()).initialise(power=1.0e5)   # transient, started settled
FuelTemperature(triga_pin(), steady_state=True)        # quasi-static
```

Transient mode gives the pin thermal inertia — after a 100 → 400 kW step it is
81% of the way there at 60 s. Steady-state mode jumps straight to the answer,
which is what a slow manoeuvre or an initialisation wants.

`initialise(power)` commits the steady profile, so a run does not begin with a
warm-up transient on top of whatever is being studied.

## Numerics

Cell-centred finite volume on a cylindrical mesh. Every face is one series
resistance — half of the inner cell, whatever sits on the face, half of the
outer cell — so a conductivity jump or a gap is resolved rather than smeared:

```
1/C = w₁/(2k₁) + R_face + w₂/(2k₂)
```

A material contact has `R_face = 0` and recovers the usual harmonic mean; a
gap contributes `1/conductance`. Including the half-cell terms matters more
than it looks: at ten cells per layer the fuel half-cell is **14% of the gap
resistance itself**, and because it shrinks with the mesh, leaving it out makes
the answer converge at first order instead of second.

The only nonlinearity is the temperature dependence of the properties, handled
by Picard iteration. The system is tridiagonal and solved by the Thomas
algorithm, so a sweep is O(cells) and refining is cheap.

## What is checked

Two properties make it possible to tell whether a mesh is assembled correctly,
and the test suite leans on both.

**Energy conservation is exact.** Steady state removes precisely what it
generates, at every mesh density, to about 1e-10 W:

```
 cells  fuel avg (C)  surface flow (W)  pin share (W)   error (W)
     2       58.9216        877.192982     877.192982    3.25e-11
    10       57.9279        877.192982     877.192982   -6.18e-10
   160       57.8878        877.192983     877.192982    1.73e-07
```

**It matches closed forms.** For a uniformly heated cylinder with constant
properties, `T(r) = T_c + QR/(2h) + Q(R²−r²)/(4k)`; the error falls by exactly
4.00 per mesh doubling, and the recovered wall temperature is exact to machine
precision at any mesh. The unheated annulus reproduces the logarithmic
profile, also at second order.

Also verified: the steady state is a fixed point of the transient march; the
transient relaxes to it from any start; a shutdown decays to the coolant
temperature; stored energy changes by the net heat that crossed the boundary;
and step refinement converges at first order, as implicit Euler should.

## Relationship to `rom_refactor`

The geometry, correlations and discretisation follow `dt_rom.py`'s `FuelPin`,
and the two agree to within 0.1 K at 100 kW. Two deliberate differences:

- **The gap conserves energy.** The original applies the gap conductance at
  the fuel-side radius on one side and the clad-side radius on the other, so
  0.35% more heat enters the clad than leaves the fuel. Using the mean radius
  closes the balance exactly.
- **Faces carry their half-cell resistances.** As above, this is what makes
  the scheme second order. The original reaches the same answer, but needs
  about 160 cells per layer to get there; this one is converged by ten.

The solver is also numpy-only — a tridiagonal solve rather than
`scipy.optimize.root` on a dense finite-difference Jacobian.
