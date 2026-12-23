# dt_tools

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25498126.svg)](https://doi.org/10.5281/zenodo.25498126)

A plug-and-play framework for building digital twins out of independent
components.

You write components that declare what they need and what they produce.
`dt_tools` works out the order to run them in, detects the cycles that
physical feedback creates, and iterates those to convergence. Nobody writes
the loop, and nobody maintains a hand-ordered call list that silently goes
stale when a component is added.

```python
from dt_tools import Component, Twin


class Heater(Component):
    name = "heater"
    requires = {"power", "resistance"}
    provides = {"temperature"}

    def execute(self, ctx):
        ctx["temperature"] = 20.0 + ctx["power"] * ctx["resistance"]


twin = Twin().add(Heater())
result = twin.run({"power": 100.0, "resistance": 0.05})
print(result["temperature"])   # 25.0
```

## Install

```bash
pip install reactor-dt-tools
```

The package is installed as `reactor-dt-tools` and imported as `dt_tools`.
To work on dt-tools itself, install a checkout instead, as
[Development](#development) shows.

The core has no third-party dependencies. Optional extras add capability
without becoming mandatory:

```bash
pip install "reactor-dt-tools[physics]"  # numpy, scipy, for dt_tools.components
pip install "reactor-dt-tools[hdf5]"     # numpy, h5py, for HDF5 output and checkpoints
pip install "reactor-dt-tools[viz]"      # networkx, matplotlib, for plot_graph
pip install "reactor-dt-tools[net]"      # msgpack, pyzmq, numpy, for the network streams
```

Cross sections from a trained model need xs_tools, which is not on PyPI and
is installed by hand:

```bash
pip install "xs_tools @ git+https://github.com/veracity-nuclear/xs_tools"
```

That needs read access to the GitHub repository
`veracity-nuclear/xs_tools`, which is not public. pip installs it with
`git clone`. Without access, git asks for a username and password, or GitHub
answers "Repository not found". pip then reports
`git clone ... did not run successfully` and the install stops. To get
access, ask the maintainer named in the package metadata. Then give git a
GitHub credential for that account, for example with `gh auth setup-git`.
The core and every extra install without it.

## The three pieces

**`Component`** is the unit of physics. It declares `requires` and
`provides` as sets of context keys, and implements `execute`. That
declaration is the whole interface — a component knows nothing about which
other components exist.

**`Context`** is the shared data the components exchange, a dict of keys to
values. It is the only channel between components.

**`Twin`** owns the components, resolves the execution order, and runs it.

```python
twin = Twin().add_all([Kinetics(), Thermal(), Poisons()])
twin.print_graph()          # ASCII view of the resolved plan
twin.plot_graph()           # interactive view, needs the viz extra
result = twin.run(inputs)
```

## Wiring, without a class for it

Not every component is physics. A unit conversion, a key a trained model
wants under another name, one knob driving four model inputs — each is three
lines of arithmetic that would otherwise be fifteen of class:

```python
twin.add(Derived("watts", lambda ctx: 1.1e6 * ctx["fraction"],
                 requires={"fraction"}))
twin.add(Rename({"bank_position": ("rod_TR", "rod_RR", "rod_S1", "rod_S2")}))
```

`Derived` also takes a function per key, which is how a model's feature names
and units are supplied in one place. Its reads are declared, because a
callable's are not recoverable from the outside; `Rename` needs no
declaration, since its sources are its mapping.

## One component over a distribution

A physics component solves one thing: a fuel pin at a power, a nuclide chain
at a flux. The same physics over a distribution — 114 pins at their own
powers, one chain per core region — is that component many times, which
otherwise means a copy per element to keep in step.

```python
twin.add(SurfaceHTC(surface_htc))
twin.add(Mapped(lambda index: FuelTemperature(element(pin_count=1),
                                              power_key="pin_element_power",
                                              htc_key="surface_htc"),
                114, scatter={"pin_element_power": "pin_power"},
                prefix="pin_"))
```

Each member is built by its own call to the factory and carries its own
state, so the fan-out is independent by construction and the two-phase
contract composes: a member's `execute` stays repeatable, and `finalize_step`
advances each exactly once per step.

**Only the scattered keys vary.** Everything else is read from the shared
context, which is the right default — the step size and the coolant
temperature are shared, and it is the power that differs. A scattered key
must be a positional sequence of `count` values; a scalar is refused rather
than broadcast, and so are a mapping and a string, because each of those
where a distribution was meant is a mistake that cannot be seen in the
output. The same translation applies to
`finalizes_from`, so a chain that reads its flux at finalize can be scattered
on it too.

**Which power varies is a physics question, not a plumbing one.** A pin of an
ensemble is heated by its own power, but it shares a coolant channel with
every other element, so its surface correlation is a function of the core
total. So the coefficient is derived once, from that total, by `SurfaceHTC`,
and published as an ordinary context key; `FuelTemperature` reads it through
`htc_key`. Leave `htc_key` unset and the pin resolves its own from
`power_key`, which is right whenever it stands for the whole core. Let each
member of an ensemble do that instead and every pin gets a channel to itself:
at 900 kW on a 114-element core the ensemble then misses the averaged pin by
about a kelvin, in the direction that hides peaking. Split correctly, the two
agree to the last bit.

**The prefix is what lets two fidelities coexist.** A core-average pin inside
the feedback loop and a per-pin ensemble beside it both publish `fuel_temp`;
without a prefix the second one collides. Outputs are gathered into tuples in
member order, under the prefixed keys.

Reductions are deliberately absent. A mean would immediately need a weighted
mean, then a weight key, then a class for it — and `Derived` already reduces a
gathered key in the one place the weighting is worth reading:

```python
twin.add(Derived("fuel_temp",
                 lambda ctx: np.average(ctx["pin_fuel_temp"],
                                        weights=ctx["pin_power"]),
                 requires={"pin_fuel_temp", "pin_power"}))
```

## Coupled components

Feedback makes cycles. Reactor power depends on reactivity, reactivity
depends on fuel temperature, and fuel temperature depends on power — there
is no order that runs those three "after" their inputs, because each is
upstream of the others.

`dt_tools` detects such a cycle, groups the components, and iterates the
group Gauss-Seidel until the values stop moving:

```
[1] xenon_samarium
[2] CoupledGroup ['reactivity_balance', 'point_kinetics', 'fuel_temperature']
      feedback keys: ['rho_temp']
```

The *feedback keys* are the ones carried on the edges the resolver had to
cut to break the cycle. Each needs an initial guess, supplied as an input;
the resolver names the ones you are missing.

Convergence is tested per key against `atol + rtol * |value|`. The mixed
form matters as soon as one group couples quantities of different
magnitude: a purely absolute tolerance cannot converge a flux around 1e13,
and a purely relative one cannot converge a key heading to zero.

### Sweeping in parallel

A sweep visits the group's components in the resolver's internal order, each
reading what the one before it wrote — Gauss-Seidel, which is sequential by
construction. A twin can ask for the other one instead:

```python
Twin(sweep="jacobi", max_workers=4)
```

A Jacobi sweep runs every component against the same frozen snapshot and
applies the writes at the end, so no component can observe another's and the
sweep spreads over threads. The fixed point is the same either way; the path
is not. Jacobi generally needs more sweeps, and there are models where
Gauss-Seidel converges and it does not — it pays when the components are
individually expensive.

One caveat before reaching for it: if the components are already array-heavy
or hold a model that threads internally, pin the library threads
(`OMP_NUM_THREADS=1`, LightGBM's `num_threads`). Two components each spawning
a full pool oversubscribe the machine and run *slower* than one thread. And
give each component its own model — two threads inside one `predict` is not
documented as safe by either `ml_tools` or `xs_tools`.

Convergence is tested on every key the group exchanges, not only the keys on
its back edges. Under Jacobi that is because every read is a sweep behind;
under Gauss-Seidel it is because weak coupling lets a back-edge key settle
while another exchanged key is still far from its own answer.

### Converging faster

A sweep is a map, and iterating it until it stops moving converges at
whatever rate the physics dictates — slowly when the coupling is strong, and
not at all when it is stronger than that. Two settings change the rate
without changing a single component:

```python
Twin(acceleration="anderson", acceleration_depth=5)   # extrapolate
Twin(relaxation=0.4)                                  # damp
```

Anderson acceleration combines the last few iterates to make the residual as
small as the history allows — the derivative-free relative of Newton. On a
cycle whose gains multiply to 0.96, Picard takes **376 sweeps and Anderson
takes 3**, and Anderson lands nearer the true fixed point: a change-based
convergence test flatters a slow Picard iteration, which stops short by about
`rate / (1 - rate)` times its last step.

Relaxation damps instead of extrapolating, which is the fix for a group that
oscillates apart rather than converging. A cycle with gains multiplying to
−1.05 diverges under Picard, converges in 12 sweeps at `relaxation=0.4`, and
in 3 under Anderson.

Only what can be treated as a vector of numbers is accelerated. A key holding
a cross-section set or a flag is left at whatever the sweep made of it, which
is right — it is recomputed from the rest.

### Knowing when you have converged

The convergence test measures the residual of the fixed-point problem, which
is not the distance to the answer: for a contraction of rate `r` the two
differ by `r / (1 - r)`. Ask for `rtol=1e-8` on a group whose rate is 0.96 and
you get 2.4e-7; at 0.99, 1e-6. The rate is observable, so the correction is
available for the asking:

```python
Twin(criterion="estimate")     # converge on the estimated error, not the residual
```

That costs 20–30% more sweeps where the coupling is strong and nothing where
it is not, since a small rate makes a small correction.

The same rate makes a stuck model diagnosable. A group whose residual grows
ten sweeps running raises `DivergenceError` — a `ConvergenceError`, so
existing handling still catches it — instead of burning the whole iteration
budget, and one that is merely slow says how slow:

```
Coupled group [b, a] did not converge after 60 iterations
  worst key 'p': |change| = 2.810e-01, |value| = 1.742e+01
  observed rate 0.9989 per sweep: about 12983 more sweeps to converge
```

## Marching through time

`execute` is called repeatedly while a coupled group iterates, so it must
be repeatable — it reads the context and writes its provided keys, nothing
more. Anything that advances in time goes in `finalize_step`, which runs
exactly once per step, after the whole plan has converged:

```python
class Xenon(Component):
    name = "xenon"
    requires = set()
    provides = {"rho_xenon"}
    finalizes_from = {"flux", "dt"}      # read at finalize, not during the sweep

    def execute(self, ctx):
        ctx["rho_xenon"] = self._worth   # report committed state

    def finalize_step(self, ctx):
        self._advance(ctx["flux"], ctx["dt"])   # the only place state changes
```

`twin.step(inputs)` runs the plan and then finalizes. `twin.run(inputs)`
deliberately does not, so it stays usable for evaluating a model without
advancing it.

**`finalizes_from` creates no dependency edge.** Because `finalize_step`
runs after everything has converged, its reads cannot constrain the order.
That is how a component consumes a quantity it also, indirectly, helps
produce — without forming a cycle. Above, xenon reads the flux it partly
determines, and stays out of the group entirely.

The resolver still checks those keys are produced somewhere in the step, so
an unsatisfiable finalize read fails at resolve time rather than quietly
reading a stale value.

## Running at different rates

A twin marches at one timestep; its physics does not. The reactor ROM this
was written against runs kinetics at 20 Hz, fuel temperature at 2 Hz, xenon
every six minutes and a critical-position search every hour:

```python
twin.add(kinetics)
twin.add(thermal,   interval=0.5,    dt_key="dt_thermal")
twin.add(xenon,     interval=360.0,  dt_key="dt_xenon")
twin.add(critical,  interval=3600.0)
twin.add(time_to_activity, every=20)    # steps, for a forecast
```

The last one is the case `every` is for: a forecast that integrates forward
until a target is reached iterates thousands of times, and it answers a
question an operator asks once a minute, not fifty times a second.

Over an hour at 20 Hz that is 115,211 solves instead of 360,000, and xenon
runs 10 times rather than 72,000 for a quantity that has not measurably
moved.

`interval` is model seconds, `every` counts steps, and both measure from the
last time the component ran. An interval that does not divide the timestep is
served late — a run can only land on a step boundary — but the next deadline
is measured from the last *deadline*, so the periods come back on average
rather than settling one step slow forever.

`dt_key` is where the twin publishes that component's *elapsed* time: one
running every 360 s must integrate 360 s, not the twin's 0.05. Every
time-integrating component here already takes a `dt_key`, and one that names
a key the component does not read, or the twin's own `dt`, or a key another
component already claims, is refused.

A component that is not due keeps the values it last published and does not
finalize. The plan is resolved over every component whatever is due, so the
graph never changes shape. Rates apply to `step` only.

This is **operator splitting**, not a performance knob: the error grows with
the interval, and a held key inside a coupled group cannot move, so the
residual test does not see it.

## Filtering a noisy signal

A measured rod position is noisy, and so is a power reconstructed by a
reduced-order model. A `Filter` conditions one context key **in place** — it
writes back under the key it read, so nothing downstream has to know, and the
context never carries a `power` beside a `power_raw`:

```python
twin.add_filter(ScalarKalman("detector", measurement_variance=4.0))
```

A filter can also repair a **gap**: `HoldLastGood` replaces a bad sample —
missing, not finite, or out of range — with the last good value of its key,
and publishes `{key}_held`, the number of samples held in a row. Register it
before any smoothing filter on the same key, and set `max_held` in a twin
that runs unattended; a longer gap raises `GapError`:

```python
twin.add_filter(HoldLastGood("power", above=0.0, max_held=10))
```

A filter is not a component. It has no `requires` or `provides`, never appears
in the graph, and so can neither create a cycle nor cut one.

**Where it runs is inferred, not chosen.** A key nothing provides is a seeded
input, conditioned before the plan. A key a component provides is conditioned
*where it is produced* — immediately after its producer, so whatever reads it
next reads the conditioned value. There is no `pre=`/`post=` argument to get
wrong.

That includes a key produced *and consumed* inside a cycle, which is the case
that matters: a noisy reconstructed power that a thermal solve reads and whose
feedback returns to the power. It is conditioned on every sweep, so **the group
converges on the filtered value.**

This works because conditioning is split from advancing, exactly as a
component's `execute` is split from its `finalize_step`:

| | |
|---|---|
| `estimate(value, ctx)` | conditions; pure, may run once per sweep |
| `commit(value)` | folds the converged measurement in, once per step |

Freezing the filter for the duration of the step is what makes a fixed point
exist — and with the usual settings the filtered loop converges *faster*,
since a gain below one damps the feedback like under-relaxation. Advancing per
sweep instead fails twice: the group barely converges, and the filter stops
filtering, because fed one measurement repeatedly it converges onto it.

One caveat for a filter used in place inside a cycle: the gain the loop sees is
`P'H/(H²P' + R)`, which is below one at the default `observation = 1` but
exceeds it for small `H` with a small `measurement_variance`, amplifying the
feedback instead of damping it.

A filter is a stateful transform of one value, and nothing about it says
*where* that happens. `add_filter` conditions a key in place, inside the loop.
Handing **the same object** to an `Estimator` — a component — applies it at
finalize instead, which *removes* the cycle rather than converging inside it,
at the cost of one step of lag:

```python
twin.add(Estimator("power_filter", ScalarKalman("power_rom"),
                   estimate_key="power"))
```

So a recursion is written once and gets both roles. There is no parallel
hierarchy of estimator classes to keep in step, and a new filter needs no
extra work to serve as a component.
## Solving backwards

The forward question is "given these rod positions, what is *k*". The
operational one is usually the reverse — **what position makes the core
critical?** `ControlSearch` turns a *knob* it writes until a *gauge* read back
from the model reaches a target:

```python
ControlSearch(
    "critical_position",
    knob_key="rod_position", gauge_key="k_eff", target=1.0,
    bounds=(0.0, 960.0), model=core,        # `core` is a Twin
)
```

Nothing about it mentions rods — the same shape finds the buckling that makes
a configuration critical, or the flow that holds a clad temperature.

This works only because of a contract already enforced elsewhere: `Twin.run()`
does not advance component state and `execute` must be repeatable, so the
dozen-odd trial evaluations a solve needs leave nothing behind. The model being
searched can be built from the very same component instances the outer twin
steps.

Like every stateful component here it is two-phase — `execute` publishes the
committed position, `finalize_step` re-solves once per step — which keeps a
search out of the loop it sits beside, at the cost of one step of lag.

A target the knob cannot reach is a normal state, not an error: rods fully
withdrawn and still subcritical really happens. The knob then holds at that
bound and an optional flag says so.

## Streams

A twin is a step function of `(component state, inputs)`. Acquisition and
emission are not — a socket read blocks and a file write is a side effect, and
neither belongs in `execute`, which runs once per sweep. So the streams sit
outside:

```python
from dt_tools.io import CsvSource, MemoryReporter, run

history = MemoryReporter()
with CsvSource("plant.csv", key_map={"TR": "rod_TR"}, time_column="t") as src:
    run(twin, src, [history, Hdf5Reporter("run.h5")])
```

A run carries **any number of reporters** — an archive, a display feed, a
console trace — and `Reporters` is itself a `Reporter`, so groups nest. Order
is registration order; one reporter failing does not stop the others receiving
the step, and closing reaches every member. Reporters get a read-only view, so
none can corrupt what the next one sees.

`Averaged` wraps any source and serves it a window at a time: rows are
pulled until their steps add up to the interval, numeric keys are published
as their time-weighted mean, strings as the last value seen, and `dt` as the
span. A plant records at 10 Hz; a steady-state model steps by the hour.

```python
with Averaged(CsvSource("plant.csv", time_column="t"), interval=3600.0,
              spread_suffix="_spread") as src:
    run(twin, src, history)          # power, and power_spread, once an hour
```

`pipe` is the same loop with no twin in it, and `CsvReporter` writes each
row as a line of a CSV file, with a wall-clock column accumulated from `dt`
if given a start. Together they turn a 10 Hz recording into one a model can
step through by the half hour, once, in the site's own format:

```bash
python -m dt_tools.io.average_csv --start 01/01/2026 --end 09/19/2026 --interval 30m
```

The CSV source and the plain reporters need only the standard library. 
`Hdf5Reporter` archives a run as one group per step, so an interrupted run
leaves every completed step readable and a key may change shape between steps:

```
/STATE_0001/power       scalar
/STATE_0001/flux        (2,)
/STATE_0001/xsset/XSTR  (2,)      a mapping value becomes a subgroup
/STATE_0002/...
```

A reporter can have its own cadence:

```python
run(twin, source, [
    Sampled(Hdf5Reporter("run.h5"), interval=60.0),   # a minute apart
    display,                                          # every step
])
```

`every` and `interval` mean what they mean for a component. The first step is
always kept, and so is the last, at `close`. Sixty seconds of a 20 Hz run
archived at `interval=10.0` is 7 rows instead of 1200.

It samples rather than averages: a peak between two samples is not in the
archive.

The trade is on reading — one key's time series means walking every group,
which `read_series(path, key)` does. It needs
`pip install "reactor-dt-tools[hdf5]"`.

`ComparisonReporter` scores the twin against the plant as the run goes, and
prints the score at close. The source's row is in the context beside the
prediction, so a pair is two keys — or a key and a number, `("rho_total", 0.0)`,
for a residual that should vanish:

```python
score = ComparisonReporter(
    [PairSpec("power", "LinPower"),
     PairSpec("fuel_temp", "FuelTemp1", label="fuel temp", units="C",
              predicted_transform=lambda k: k - 273.15)],
    gates={"all": None, "at power": lambda s: s["LinPower"] > 1e5},
    settle=600.0,              # unscored for ten minutes after reaching power
    path="agreement.csv",
)
run(twin, source, [archive, score])
```

```
Twin against measurement   2,880 steps, 48.00 h
  at power: scored once held 10.0 min

power   power vs LinPower
  gate          n     time    bias    std    MAE   RMSE  max|e|  NRMSE        r
  all       2,880  48.00 h   +3277   7547   6523   8228   27928  2.45%   0.9999
  at power    940  15.67 h  +10083   5857  10266  11660   27928  1.17%  -0.0257

fuel temp [C]   fuel_temp vs FuelTemp1
  gate          n     time    bias    std    MAE   RMSE  max|e|  NRMSE        r
  all       2,879  47.98 h  -2.980  2.213  3.164  3.712   10.73  2.34%   0.9999
  at power    940  15.67 h  -2.980  2.224  3.158  3.718   10.73  0.87%   0.0121
  skipped, a value missing or not finite: all 1
```

The statistics are running sums, so memory does not grow with the run; there
is no median. `r` measures how the two move together, and means little where
the plant holds steady, as it does at power here. `group_by` scores every gate per day or per experiment as
well, and `lag=1` scores each measurement against the prediction a step
before it, for a twin stepping a recording rather than windows.
`score.agreement("fuel temp", "at power").rmse` reads one number back.

### Over the network

A twin can be fed by, and publish to, programs running elsewhere: a console,
a data acquisition system, a dashboard, another twin. Two transports carry the
same message:

```python
from dt_tools.io import SocketSource, ZmqReporter, run

with SocketSource("console.local", 6000, timeout=5.0) as src:
    run(twin, src, ZmqReporter(port=5555, keys=["power", "fuel_temp"]))
```

| | TCP: `SocketSource`, `SocketReporter` | ZeroMQ: `ZmqSource`, `ZmqReporter` |
|---|---|---|
| Shape | one connection per consumer | publish/subscribe, with topics |
| A consumer that falls behind | disconnected once its queue fills | loses messages past `hwm` |
| A sender that restarts | ends the run | reconnected transparently |
| Requires | msgpack; numpy unless `arrays=False` | msgpack, pyzmq; numpy unless `arrays=False` |

TCP suits a fixed pair of programs that should see every step. ZeroMQ suits a
feed several readers watch, or a sender that comes and goes.

**The message is the interface, not the class.** Each message is a MessagePack
map:

```
{"v": 1, "seq": <int>, "timestamp_ns": <int>, "data": {<str>: <value>}}
```

`data` is the step: string keys to null, bool, int, float, str, or lists of
these. `timestamp_ns` is the send time, which a source's `max_age` checks
against its own clock. `seq` counts published steps, so a gap marks a lost one,
and a sender may omit it. `v` lets the format change without an old reader
misreading a new message, and fields a reader does not know are ignored. A
sender in C or LabVIEW therefore needs a MessagePack library and nothing from
`dt_tools`, and a reporter's output is read the same way. Over ZeroMQ a message
is `[payload]` or `[topic, payload]`; a source given a topic matches it
exactly, not by ZeroMQ's prefix rule.

**Arrays arrive as arrays.** MessagePack has no array type, so a numpy array
is sent as a nested list, without its dtype. A source turns a list of numbers
back into a numpy array before the twin sees it; otherwise `flux * 2` would
repeat the list instead of doubling it. A list that is not purely numeric
(strings, None, maps) is left as it is. Pass `arrays=False` to receive lists,
which also removes the need for numpy. Converting an array costs a Python
object per element, so reduce a large field with `Translated` before it
reaches a network reporter.

**Delivery is best effort; encoding is not.** A consumer that disconnects or
falls behind is dropped, and the twin carries on: a run should not stop
because someone closed a dashboard. A value the format cannot carry, such as a
complex number, raises `TypeError` from `report`, because it fails on every
step until the twin changes, and a reporter that skipped it silently would
publish nothing while appearing to work. `Reporters` still hands the step to
every other reporter before the error propagates. On the receiving side, a
malformed message raises `ValueError`, and a sample older than `max_age`
raises `StaleSampleError`.

**A live source can carry events.** Both sources implement `poll`, so either
can serve as the event stream of `Joined` without a quiet sender stalling the
twin. Leave `drain` off for an event stream: it keeps only the newest message
and discards the rest.

## Checkpoints

`save_checkpoint` writes a twin to HDF5: each component's state, and the
constructor calls that rebuild it. `load_checkpoint` rebuilds the twin from
the file alone, at the state it was saved in:

```python
from dt_tools.io.checkpoint import save_checkpoint, load_checkpoint

save_checkpoint(twin, "restart.h5")
twin = load_checkpoint("restart.h5")       # steps on exactly as the original
```

```
/twin                                      constructor calls
/state/components/point_kinetics/state     (7,)
/state/components/fuel_temperature/temperature
/state/schedule/clock
```

A component records its constructor arguments without doing anything. It
lists its state, what it evolves as the twin steps, in `state_attrs`, or saves
it through `state_dict` / `load_state_dict` when it lives in children:

```python
class Xenon(Component):
    state_attrs = ("_inventory", "_worth")   # saved as "inventory", "worth"
```

A component that overrides `finalize_step` but lists nothing warns when
saved.

What a person may edit after construction, a class names in
`configuration_attrs`: each is a constructor parameter held in the attribute
of the same name, and the checkpoint writes it as it is now. The parameter
classes do, so `constant.value = 0.0072` survives a restart.
`restore_checkpoint` loads only the state, so the twin you build keeps its
own configuration:

```python
class Gain(Component):
    configuration_attrs = ("gain",)          # gain.gain = 3.0 is kept

    def __init__(self, gain):
        self.gain = gain
```

A lambda cannot be stored. Name it at module level, or save with
`rebuild=False` and restore the state into a twin you build:

```python
save_checkpoint(twin, "restart.h5", rebuild=False)
restore_checkpoint(build_twin(), "restart.h5")
```

`CheckpointReporter(twin, path, every=100)` checkpoints during a `run`, and
at its end. Each write replaces the last, through a temporary file, and
`checkpoint_metadata(path)["steps"]` says how far it got — the source is not
in the checkpoint, so start it from there.

Loading imports and constructs the classes the file names: only load
checkpoints you trust.

## Errors

Everything the resolver rejects, it rejects before executing anything, and
it names what to do about it:

| | |
|---|---|
| `MissingKeysError` | a required key nothing provides |
| `CollisionError` | two components providing the same key |
| `MissingInitialGuessError` | a feedback key with no initial value |
| `MissingFinalizeKeysError` | a `finalizes_from` key the step never produces |
| `ConvergenceError` | a coupled group that did not converge, with the worst key and the tolerances in force |
| `FilterKeyError` | a filtered key nothing provides or seeds — a silent no-op otherwise |
| `FilterCollisionError` | a filter diagnostic that would overwrite a component's output, a seeded input, or another filter's |
| `FilterReuseError` | one filter object registered in place and also owned by an `Estimator`, so advanced twice |
| `GapError` | a bad sample `HoldLastGood` cannot hold: the first one it sees, or one past `max_held` (raised while stepping) |
| `SearchDidNotConvergeError` | a control search whose bracket would not close, usually a noisy gauge |
| `TargetUnreachableError` | a strict control search whose target is outside the knob's range |

## Examples

Each directory under `examples/` is runnable with `python run.py`.

| | |
|---|---|
| `00_minimal_twin` | the contract, three acyclic components |
| `01_coupled_twin` | a feedback loop, checked against its analytical solution |
| `02_simple_triga` | kinetics, radial fuel conduction and poisons: a coupled group plus a lagged chain |

## Development

The documentation, with an API reference generated from the docstrings, is
published at [dt-tools.readthedocs.io](https://dt-tools.readthedocs.io/).

From a checkout of the repository:

```bash
pip install -e ".[dev,viz,physics,hdf5]"
pytest                    # the suite
pylint dt_tools           # the package is held at 10.00/10
```

CI runs the suite on Python 3.11, 3.12 and 3.13, lints, verifies the core
still imports with no extras installed, runs every example, builds the docs
and builds the package. To build the docs locally, on Python 3.13:

```bash
pip install -e ".[docs,viz,physics,hdf5,net]"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

The coding standards are in
[CONTRIBUTING.md](https://github.com/UT-Computational-NE/dt-tools/blob/master/CONTRIBUTING.md).
The terms the code and its docs use, such as *reactivity* and *gap*, are
defined in [GLOSSARY.md](https://github.com/UT-Computational-NE/dt-tools/blob/master/GLOSSARY.md),
and the reasons behind project decisions are recorded in
[docs/adr/](https://github.com/UT-Computational-NE/dt-tools/tree/master/docs/adr).

Everyone taking part in the project is expected to follow the
[code of conduct](https://github.com/UT-Computational-NE/dt-tools/blob/master/CODE_OF_CONDUCT.md).

## License

Copyright (c) 2026, Board of Regents, The University of Texas System.

Licensed under the BSD 3-Clause License — see
[LICENSE](https://github.com/UT-Computational-NE/dt-tools/blob/master/LICENSE).

To cite dt-tools, use
[CITATION.cff](https://github.com/UT-Computational-NE/dt-tools/blob/master/CITATION.cff),
or GitHub's "Cite this repository" button, which reads it.
