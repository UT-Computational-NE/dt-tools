# Verification benchmarks

One analytic benchmark per component. Where a discretisation stands between
the code and the closed form, the benchmark measures the **order of
convergence** rather than a single tolerance — a scheme can pass a loose
tolerance while being wrong, but it cannot fake its convergence rate.

Two suites, and they verify different things.
`tests/test_verification.py` compares against exact solutions.
`tests/test_transitions.py` uses exact solutions only at the *ends*: a
model that is not being driven must not move, and one driven from one
steady state to another must start at the first, finish at the second, and
never leave the interval between. That needs no closed form for the
transient, and it catches what endpoint comparisons cannot -- an
overshoot, a conductance with the wrong sign, a round trip that comes back
short. `tests/reference.py` holds the closed forms both import.

The rest were already embedded in the unit tests and are cross-referenced
rather than duplicated.

## Physics components

| component | closed form | where |
|---|---|---|
| `PointKinetics` | `initialise` puts precursors at `C_i = β_i n / (λ_i Λ)` | `test_verification.py` |
| `PointKinetics` | exact transient `x(t) = e^{At}(x₀ + A⁻¹S) − A⁻¹S`, all 7 modes | `test_verification.py` |
| `PointKinetics` | implicit Euler is **1st order in dt** (4 reactivities) | `test_verification.py` |
| `PointKinetics` | inhour equation `ρ = ωΛ + Σ β_i ω/(ω+λ_i)` | `test_kinetics.py` |
| `PointKinetics` | prompt jump `P/P₀ = β/(β−ρ)` in its valid window | `test_kinetics.py` |
| `PointKinetics` | source-driven equilibrium `A x = −S` | both |
| `FuelPin` | solid cylinder `T(r) = T_∞ + qR/2h + q(R²−r²)/4k`, **2nd order in mesh** | `test_thermal.py` |
| `FuelPin` | implicit Euler **1st order in dt** | `test_thermal.py` |
| `DecayChain` | single nuclide `N = N₀e^{−λt}`, **1st order in dt** | `test_bateman.py` |
| `DecayChain` | saturation `N = N_eq(1 − e^{−(λ+σφ)t})` | `test_bateman.py` |
| `DecayChain` | equilibrium `N_eq = γΣ_f φ/(λ+σφ)` | `test_bateman.py`, `test_xs.py` |
| `MultigroupBalance` | one-group `k = νΣ_f/Σ_a`; two-group closed form | `test_multigroup.py` |
| `MultigroupBalance` | critical buckling `B² = (νΣ_f − Σ_a)/D` | `test_multigroup.py` |
| `RodBank`, `ReactivityFeedback` | direct evaluation of the fitted forms | `test_reactivity.py` |

## Numerics and glue

| component | closed form | where |
|---|---|---|
| coupled group | `x* = (c + a d)/(1 − a b)` for two affine legs | `test_verification.py` |
| Gauss-Seidel | contracts by **exactly `a b`** per sweep | `test_verification.py` |
| `Anderson` | Picard contracts at `ρ(M)`; Anderson terminates finitely in `depth+2` | `test_verification.py` |
| `Anderson` | the ridge biases the terminating step **in proportion to it** | `test_verification.py` |
| `Progress` | on `e_k = e₀rᵏ`: rate `= r`, estimate `= e_k r/(1−r)` | `test_verification.py` |
| `ControlSearch` | known roots: `√2`, a cubic, `ln 2` on a decreasing gauge | `test_verification.py`, `test_control.py` |
| `Mapped` | per-member saturation at scattered fluxes | `test_verification.py` |
| `Rate` | firing steps `k_n = 1 + ⌈nT/dt⌉`, exactly | `test_verification.py` |
| `Rate` | an unaligned interval keeps its mean (0.3 s on a 0.2 s step) | `test_verification.py` |
| `Sampled` | row count is the cadence, plus the final row | `test_verification.py` |
| `Derived`, `Rename` | function composition | `test_adapters.py` |

## Null transients

A model that is not being driven must not move. The sharp form is that it
must not move *at any step size*: implicit Euler at a state where
`A x + S = 0` returns `x` identically, so a null transient that decays away
for large steps is a balance bug rather than discretisation error.

| component | benchmark | where |
|---|---|---|
| `PointKinetics` | critical equilibrium fixed, dt from 1e-3 to 1e4 | `test_transitions.py` |
| `PointKinetics` | source equilibrium `n = −SΛ/ρ`, same dt range | `test_transitions.py` |
| `PointKinetics` | precursors in balance, `C_i = β_i n/(λ_i Λ)` | `test_transitions.py` |
| `FuelPin` | steady profile is a fixed point | `test_thermal.py` |
| `MultigroupBalance` | `k` invariant to normalisation and to self-scatter | `test_transitions.py` |
| `MultigroupKinetics` | fixed-source equilibrium `φ = S/(σ_a + DB² − νΣ_f)`, dt 1e-4 to 1e4 | `test_transitions.py` |
| `MultigroupKinetics` | precursor inventory holds too | `test_transitions.py` |
| `MultigroupKinetics` | critical set does not drift, any group count | `test_multigroup.py` |
| `MultigroupKinetics` | zero flux stays zero with no source | `test_multigroup.py` |
| `DecayChain` | equilibrium under constant flux | `test_bateman.py` |

The point-kinetics tolerance is written against `cond(I − dt·A)` rather
than picked. `A` carries `1/Λ ≈ 2×10⁴` on its diagonal, so the conditioning
grows linearly in dt — about 2.7×10⁶ at dt = 10⁴ s — and the observed drift
tracks it. A flat tolerance would either fail at large dt or be vacuous at
small.

The multigroup transient needs no such allowance: for a subcritical
source-driven state the asymptotic rate is essentially zero, the step guard
never binds, and the equilibrium holds at `2×10⁻¹⁶` across eight decades of
step size. The contrast is the point — the drift in the point-kinetics case
is conditioning, not physics.

## Transitions between steady states

| component | benchmark | where |
|---|---|---|
| `PointKinetics` | step ρ₁→ρ₂, lands on `−SΛ/ρ₂`, bounded and monotone | `test_transitions.py` |
| `PointKinetics` | linear ramp out, hold, ramp back, hold — returns to SS(ρ₁) | `test_transitions.py` |
| `FuelPin` | heated region bounded by the two steady profiles, cell by cell | `test_transitions.py` |
| `FuelPin` | round trip P₁→P₂→P₁ closes on `solve(P₁)` | `test_transitions.py` |
| `MultigroupBalance` | `k` monotone and bracketed while σ_a, νΣ_f, B² are swept | `test_transitions.py` |
| `MultigroupKinetics` | step σ_a, lands on the other closed-form flux, bounded and monotone | `test_transitions.py` |
| `MultigroupKinetics` | round trip in σ_a closes on the original flux | `test_transitions.py` |
| `MultigroupKinetics` | linear σ_a ramp out and back returns | `test_transitions.py` |
| `MultigroupKinetics` | arrives from a cold start: zero flux filled by the source alone | `test_transitions.py` |

The ramp is the strongest of these: the precursors lag both ramps, so the
holds are what the state needs to catch up — and having caught up it must
be the state it left, not merely close to it.

### One place the envelope is genuinely violated

Stepping the pin's power up makes the **cladding cool**, by up to 0.23 K,
briefly dipping below its own cold steady profile. `triga_surface_htc` is a
function of total core power, so the film coefficient improves the instant
the power is applied — 800 to 957 W/m²/K — while the extra heat has not yet
crossed the gap. The fuel is bounded and monotone to machine precision; the
clad is not, and asserting the dip is the only way a regression to a
constant film coefficient would be caught.

## System level

| benchmark | closed form | where |
|---|---|---|
| kinetics + linear feedback | `P = P_ref − ρ_ext/α`, independent of Λ and β | `test_verification.py` |

The feedback benchmark is the strongest of the set: the answer does not
depend on the kinetics parameters at all, so it cannot be satisfied by a
model that has been tuned to reproduce a transient.

## Not yet covered

| component | closed form to use | why not |
|---|---|---|
| `FuelPin` | lumped limit `k → ∞`: `T(t) = T_∞ + (T₀−T_∞)e^{−t/τ}`, `τ = ρc_p V/hA` | not written |
| `FuelPin` | gap drop `ΔT = q''/h_gap`, exactly | not written |
| `DecayChain` | two-nuclide Bateman `N₂(t) = N₁(0)λ₁/(λ₂−λ₁)(e^{−λ₁t} − e^{−λ₂t}) + N₂(0)e^{−λ₂t}` | not written |
| `PredictionComponent` | none — a trained model has no closed form | verified by stub instead |

## Rules for adding one

1. **State the closed form in the docstring**, so the benchmark can be
   checked by reading rather than by trusting the code.
2. **Measure the order, not a tolerance**, wherever a step or a mesh is
   involved. Refine by two and assert the error ratio.
3. **Prefer a benchmark whose answer is independent of the parameters
   being verified.** The feedback steady state does not involve Λ; the
   scattered-flux ensemble cannot be satisfied by the mean flux.
4. **Check the benchmark is reachable.** A closed form that predicts a
   negative power is not a solution the model can converge to — assert
   that before comparing.
