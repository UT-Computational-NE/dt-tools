"""Signal conditioning at the two ends of a step.

A measured rod position is noisy; so is a power reconstructed by a reduced
order model; and a measured power sometimes arrives missing.  A filter
conditions such a signal **in place** -- smoothing it, or holding it over a
gap -- by reading a context key and writing the same key back, so nothing
downstream has to know whether a value was filtered, and the context never
carries a ``power`` beside a ``power_raw``.

A :class:`Filter` is deliberately **not** a
:class:`~dt_tools.core.component.Component`.  It declares no ``requires`` and
no ``provides``, never appears in the dependency graph, and therefore can
neither create a cycle nor break one.  It is a pass over the context, not a
node in the plan.

Where they run
--------------

Two passes, at the two ends of a step::

    1. seed the context (initial data, then inputs)
    2. pre-loop filters      <- condition the inputs
    3. resolve and run the plan
    4. post-loop filters     <- condition the results
    5. finalize_step on every component

Both passes sit **outside** the iteration, which is the whole point.  A filter
applied inside a Gauss-Seidel sweep moves the target every time the sweep
tries to hit it, and the group stops converging -- the same failure as a state
update or a random number inside ``execute``.  Placing the passes at the ends
makes that unrepresentable rather than merely discouraged.

``finalize_step`` runs *last*, after both passes.  If the filtered value is
the better estimate -- which is why it is being filtered -- then advancing
precursor inventories and xenon concentrations on the raw one would be
incoherent, and the error would be carried forward forever.

Conditioning happens in :meth:`~dt_tools.core.twin.Twin.run` as well as
:meth:`~dt_tools.core.twin.Twin.step`.  A filter is part of the model now that
it sits inside the loop -- it changes the fixed point a coupled group settles
on -- so a ``run`` that skipped it would not be evaluating the model that was
built.

Only ``step`` *advances* a filter.  That is what keeps ``run`` free of side
effects, and it is :meth:`Filter.estimate` being pure that makes the
separation possible at all.

Placement is inferred
---------------------

There is only one valid placement per key, so it is not a choice:

* a key **nobody provides** is a seeded input, and the plan consumes it, so it
  must be filtered **before** the plan runs;
* a key a component **provides** does not exist until the plan has run, so it
  can only be filtered **after**.

:class:`~dt_tools.core.twin.Twin` works this out from the same provider map
the resolver builds, and :meth:`~dt_tools.core.twin.Twin.add_filter` takes no
``pre=``/``post=`` argument to get wrong.

On a step that skips the provider
---------------------------------

A component on a rate (``Twin.add(..., every=...)`` or ``interval=...``)
does not run on every step, and on a step it skips, its keys keep the values
it last published.  A filter on one of those keys is not applied on that
step, and is not committed: nothing measured the key again.

Its diagnostics are held with the key.  The skipped step repeats the values
the filter published on the provider's last run, rather than asking the
filter again: a :class:`ScalarKalman` reports its state as last committed,
and the commit came after it published, so asking again would give a
variance and an innovation that do not belong with the held value.  A
:class:`HoldLastGood` part-way through a gap repeats its count, so
``{key}_held`` stays above zero for as long as the held value does.

An input that overrides the held key drops them.  The filter is not applied
to the caller's value, so a count or a variance beside it would describe
something else.  They stay out while the caller's value is the one held,
and come back when the provider next runs.

Filtering inside a loop
-----------------------

The interesting case is a key that is produced *and consumed* inside the
plan -- a power a thermal solve reads, whose reactivity feeds back into the
power.  Conditioning that after the plan would be pointless: the consumer
read the raw value long before.  So it is conditioned **where it is
produced**, on every sweep, and the group converges on the filtered value.

That works because :meth:`Filter.estimate` does not advance the filter.  The
map the group iterates therefore stays fixed for the whole step, so a fixed
point exists -- and with the usual settings it converges *faster* than the
unfiltered loop, because the filter's gain is below one and damps the feedback
the way under-relaxation does.

That last part is not guaranteed for every setting.  What the loop sees is
``d(estimate)/dz``, which for a Kalman filter is ``K = P'H / (H^2 P' + R)``
-- below one whenever the observation scaling ``H`` is one, but *above* it
when ``H`` is small and the measurement variance is small with it: ``H = 0.1``
with ``R = 1e-3`` gives 9.1, which amplifies rather than damps and can stop a
loop converging that converged unaided.  A filter used in place inside a cycle
should have a gain below one; a :class:`Estimator` is not exposed to this,
since it takes itself out of the loop.

Advancing the filter on every sweep instead fails twice over.  The group
converges slowly or not at all, because the target moves as it is chased;
and worse, the filter *stops filtering* -- fed the same measurement
repeatedly it converges onto it, so by the time the sweeps settle the
"estimate" is the raw value again.  On one measured case: 17 sweeps and a 6.7x
noise reduction with the state frozen, against 149-197 sweeps and no noise
reduction at all with it advancing.

Two phases, then, exactly as a stateful component has:
:meth:`Filter.estimate` conditions and may run many times;
:meth:`Filter.commit` folds the converged measurement in, once.

One filter, two roles
---------------------

A filter is a stateful transform of one value, and nothing about it says
where that transform happens.  Adding it with
:meth:`~dt_tools.core.twin.Twin.add_filter` conditions a key in place, inside
the loop.  Handing the same object to an :class:`Estimator` -- a component --
applies it at finalize instead, which takes it *out* of the loop at the cost
of a step of lag.

So there is one implementation of any given recursion and one extension
point.  Writing a new filter gets both roles for free, and there is no
parallel hierarchy of estimator classes to keep in step.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

from dt_tools.core.checkpoint import Checkpointable
from dt_tools.core.component import Component

__all__ = [
    "Estimator",
    "Filter",
    "FilterCollisionError",
    "FilterError",
    "FilterKeyError",
    "FilterReuseError",
    "GapError",
    "HoldLastGood",
    "ScalarKalman",
]


class FilterError(RuntimeError):
    """Base class for filter failures."""


class FilterKeyError(FilterError):
    """Raised when a filtered key is neither seeded nor provided.

    Without this, ``add_filter(ScalarKalman("powr"))`` is a silent no-op: the
    key never appears, so the filter never fires, and the model runs happily
    on unfiltered data.

    Attributes:
        key: The key that has nothing behind it.
    """

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(
            f"filter on {key!r} has nothing to filter: no component provides "
            f"that key and it is not in the initial data or the inputs. "
            f"Check the spelling, or seed it with set_initial({key!r}, ...)."
        )


class FilterCollisionError(FilterError):
    """Raised when a filter's diagnostics would overwrite something else.

    Diagnostics are written straight into the context, so a name already in
    use is silently replaced -- and which value survives depends on ordering
    nobody chose.

    Attributes:
        key: The diagnostic key that collides.
        owner: What else writes it: a component name, another filter, or the
            seeded inputs.
    """

    def __init__(self, key: str, owner: str) -> None:
        self.key = key
        self.owner = owner
        super().__init__(
            f"filter diagnostic {key!r} is also written by {owner}, so one "
            f"would silently overwrite the other. Rename the filtered key, "
            f"or whatever else writes that name."
        )


class FilterReuseError(FilterError):
    """Raised when one filter object is registered in two roles at once.

    A filter added with :meth:`~dt_tools.core.twin.Twin.add_filter` is
    advanced once per step by the twin; a filter wrapped in an
    :class:`Estimator` is advanced by that component.  The same object in
    both places is advanced **twice** per step, which silently halves its
    time constant -- and the two roles condition different keys, so sharing
    one filter's state between them means nothing anyway.

    Attributes:
        key: The key the filter conditions.
        component: Name of the component that also owns it.
    """

    def __init__(self, key: str, component: str) -> None:
        self.key = key
        self.component = component
        super().__init__(
            f"the filter on {key!r} is registered with add_filter() and also "
            f"owned by component {component!r}, so it would be advanced "
            f"twice per step. Use two filter instances, or pick one role."
        )


class GapError(FilterError):
    """Raised when a bad sample cannot be held.

    Either the first sample a :class:`HoldLastGood` ever sees is bad, so
    there is no last good value to hold, or a gap has run past its
    ``max_held``.

    Attributes:
        key: The key the filter conditions.
        value: The bad sample.
        held: How many consecutive bad samples were held before this one:
            zero for a bad first sample.
        max_held: The filter's limit, or None for a bad first sample.
    """

    def __init__(
        self, key: str, value: Any, held: int, max_held: int | None = None
    ) -> None:
        self.key = key
        self.value = value
        self.held = held
        self.max_held = max_held
        if held == 0:
            reason = (
                f"{key!r} has no last good value to hold: no step has "
                f"committed a good sample yet, and this one is bad "
                f"({value!r}). Start the twin on a good sample."
            )
        else:
            samples = "sample" if max_held == 1 else "samples"
            reason = (
                f"{key!r} has been bad for more than {max_held} consecutive "
                f"{samples} (now {value!r}). Check the instrument, or raise "
                "max_held if a gap that long is expected."
            )
        super().__init__(reason)


def _as_float(number: Any) -> float:
    """*number* as a float, or ±inf for an int too large for one.

    Args:
        number: A real number.

    Returns:
        The float, infinite when *number* is out of a float's range.
    """
    try:
        return float(number)
    except OverflowError:
        return math.inf if number > 0 else -math.inf


class Filter(Checkpointable, ABC):
    """Conditions one context key in place, once per step.

    Subclasses implement :meth:`estimate`, and :meth:`commit` if they carry
    state.  The framework calls :meth:`apply_to`, which guarantees the value
    goes back under the key it came from, and :meth:`commit_step` once the
    step has converged.

    The split is the same one the ``Component`` contract makes, and for the
    same reason: a filtered key produced inside a coupled group is
    conditioned on every sweep, so conditioning must not advance anything.

    Args:
        key: The context key to condition.

    Raises:
        ValueError: If *key* is empty.
    """

    state_attrs = ("_last_input", "_seen")
    configuration_attrs = ("key",)

    def __init__(self, key: str) -> None:
        if not str(key):
            raise ValueError("a filter needs a key to condition")
        self.key = str(key)
        self._last_input: Any = None
        self._seen = False

    @property
    def diagnostic_keys(self) -> frozenset[str]:
        """Extra keys :meth:`diagnostics` writes.

        Declared separately from the values so that a collision with a
        component's output can be caught before anything runs.  A subclass
        returning diagnostics must list their keys here.

        Returns:
            The keys, empty by default.
        """
        return frozenset()

    def apply_to(self, ctx: Any) -> None:
        """Condition the key in place, and publish any diagnostics.

        May be called many times within one step -- once per sweep, when the
        filtered key is produced inside a coupled group -- so it must not
        advance the filter.  It records the raw input for
        :meth:`commit_step` to fold in later.

        Args:
            ctx: The mutable context.

        Raises:
            KeyError: If the key is absent.  The twin checks for this before
                running, so reaching it here means the context was built by
                hand.
        """
        raw = ctx[self.key]
        # Remembered, not used: the filtered value replaces the raw one in
        # the context, so at finalize there would otherwise be no
        # measurement left to fold in. This is a cache, not state -- it does
        # not affect what estimate() returns, so repeating a sweep still
        # gives the same answer.
        self._last_input = raw
        self._seen = True
        ctx[self.key] = self.estimate(raw, ctx)
        for name, value in self.diagnostics().items():
            ctx[name] = value

    def commit_step(self) -> None:
        """Fold the last input in, once per step.

        Called after the plan has converged, so the input folded in is the
        converged one.  Does nothing if the filter never ran.
        """
        if self._seen:
            self.commit(self._last_input)

    def state_dict(self) -> dict[str, Any]:
        """The state, with a real last input saved as a float.

        The raw input is kept as it arrived, so the context and any error
        carry the sample itself.  Saved, an int too large for the 64 bits a
        checkpoint stores an int in would not fit, so a real number is saved
        as a float: ±inf past a float's range.  Any other last input --
        None, a bool, a non-number -- is saved as it is.

        Losing precision costs nothing: a restored last input is never
        folded in, because a twin always runs :meth:`apply_to`, which
        overwrites it, before :meth:`commit_step` reads it.

        Returns:
            As :meth:`~dt_tools.core.checkpoint.Checkpointable.state_dict`.
        """
        state = super().state_dict()
        # Absent when a subclass's state_attrs replace the base ones.
        raw = state.get("last_input")
        if isinstance(raw, Real) and not isinstance(raw, bool):
            state["last_input"] = _as_float(raw)
        return state

    @abstractmethod
    def estimate(self, value: Any, ctx: Mapping[str, Any]) -> Any:
        """Return the conditioned value, **without advancing the filter**.

        This has to be a pure function of *value*, the context, and the
        filter's *committed* state.  A coupled group calls it on every sweep
        while hunting its fixed point, and a filter that moved as it was
        called would move the target -- and, worse, would chase the
        measurement until it equalled it, filtering nothing at all.

        Args:
            value: The current value of the key.
            ctx: The rest of the state, for a filter that needs it.

        Returns:
            The value to write back under the same key.
        """

    def commit(self, value: Any) -> None:
        """Advance the filter's own state.  A no-op for a stateless filter.

        Called once per step, with the converged input.

        Args:
            value: The raw value the filter last conditioned.
        """

    def diagnostics(self) -> dict[str, Any]:
        """Extra values to publish alongside the conditioned key.

        Returns:
            A mapping whose keys are those listed in
            :attr:`diagnostic_keys`.  Empty by default.
        """
        return {}

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"{type(self).__name__}({self.key!r})"


class ScalarKalman(Filter):
    """A scalar Kalman filter on one context key.

    The usual reason to reach for this: a signal that is noisy but whose
    truth moves slowly, such as a detector count rate or a reconstructed
    power.  Tune with the ratio ``process_variance / measurement_variance``
    -- large tracks the measurement, small trusts the model.

    Wrap it in an :class:`Estimator` to use the same recursion as a
    component instead of in place.  There is deliberately no second Kalman
    class for that: the recursion is written once, here.

    Publishes ``{key}_variance`` and ``{key}_innovation``.  The innovation is
    the part of the measurement the filter did not predict, and watching it is
    how the two variances get tuned: it should look like noise, not like a
    trend the filter is failing to follow.

    Example:
        >>> twin.add_filter(ScalarKalman("detector", measurement_variance=4.0))

    Args:
        key: The context key to condition.
        process_variance: Q, how much the truth is expected to move between
            steps.  Larger tracks faster and smooths less.
        measurement_variance: R, how noisy the measurement is.  Larger
            smooths more and lags more.
        transition: F, the state transition.  One for a quantity expected to
            stay put between steps.
        observation: H, the measurement scaling.  One when the measurement is
            of the state itself.  **Leaving it at one matters for a filter
            used in place inside a cycle**: the gain the loop sees is
            ``P'H / (H^2 P' + R)``, which is below one at ``H = 1`` but
            exceeds it for small *H* with a small *measurement_variance* --
            9.1 at ``H = 0.1``, ``R = 1e-3`` -- and then amplifies the
            feedback instead of damping it, which can stop a group
            converging that converged unaided.
        initial_variance: P at the first sample.

    Raises:
        ValueError: If *key* is empty or a variance is unusable.
    """

    state_attrs = ("_last_input", "_seen", "_estimate", "_variance", "_innovation")
    configuration_attrs = (
        "key", "process_variance", "measurement_variance", "transition",
        "observation",
    )

    def __init__(  # pylint: disable=too-many-arguments
        self,
        key: str,
        *,
        process_variance: float = 1e-3,
        measurement_variance: float = 0.5,
        transition: float = 1.0,
        observation: float = 1.0,
        initial_variance: float = 1.0,
    ) -> None:
        super().__init__(key)
        if process_variance < 0.0:
            raise ValueError(
                f"process_variance must be >= 0, got {process_variance}"
            )
        if measurement_variance <= 0.0:
            raise ValueError(
                "measurement_variance must be > 0 -- a zero-noise "
                f"measurement gives an infinite gain; got "
                f"{measurement_variance}"
            )
        if initial_variance < 0.0:
            raise ValueError(
                f"initial_variance must be >= 0, got {initial_variance}"
            )
        self.process_variance = float(process_variance)
        self.measurement_variance = float(measurement_variance)
        self.transition = float(transition)
        self.observation = float(observation)
        self._estimate: float | None = None
        self._variance = float(initial_variance)
        self._innovation = 0.0

    @property
    def diagnostic_keys(self) -> frozenset[str]:
        """The variance and innovation keys."""
        return frozenset({f"{self.key}_variance", f"{self.key}_innovation"})

    @property
    def variance(self) -> float:
        """Current estimate variance, P."""
        return self._variance

    @property
    def innovation(self) -> float:
        """The last measurement residual, zero before the first sample."""
        return self._innovation

    def _predict_update(
        self, measurement: Any
    ) -> tuple[float, float, float]:
        """One predict/update, returned rather than stored.

        The whole recursion, in one place::

            predict   x' = F x           P' = F P F + Q
            update    y  = z - H x'      K  = P' H / (H P' H + R)
                      x  = x' + K y      P  = (1 - K H) P'

        Args:
            measurement: z, the observed value.

        Returns:
            ``(estimate, variance, innovation)``.
        """
        z = float(measurement)
        if self._estimate is None:
            # Initialised from the first measurement rather than a supplied
            # guess: a guess wrong by orders of magnitude takes a long time
            # to forget, and there is nothing better to use.
            return z, self._variance, 0.0

        predicted = self.transition * self._estimate
        predicted_variance = (
            self.transition * self._variance * self.transition
            + self.process_variance
        )
        innovation = z - self.observation * predicted
        gain = (
            predicted_variance
            * self.observation
            / (
                self.observation * predicted_variance * self.observation
                + self.measurement_variance
            )
        )
        return (
            predicted + gain * innovation,
            (1.0 - gain * self.observation) * predicted_variance,
            innovation,
        )

    def estimate(self, value: Any, ctx: Mapping[str, Any]) -> float:
        """The estimate *value* implies, without advancing the filter."""
        return self._predict_update(value)[0]

    def commit(self, value: Any) -> None:
        """Fold the converged measurement in."""
        self._estimate, self._variance, self._innovation = (
            self._predict_update(value)
        )

    def diagnostics(self) -> dict[str, Any]:
        """The variance and the innovation, as last committed."""
        return {
            f"{self.key}_variance": self._variance,
            f"{self.key}_innovation": self._innovation,
        }


class HoldLastGood(Filter):
    """Replaces a bad sample with the last good value of its key.

    A bad sample is a measured value that is missing, not finite, or outside
    the range the quantity can physically take: ``None`` (a MessagePack
    ``null``), an empty or blank string (an empty CSV cell), NaN or ±inf (or
    an int too large for a float), or a number not strictly inside the
    bounds.  A good sample is passed on as a ``float``.  A gap -- one or
    more consecutive bad samples -- is bridged by holding the last good
    value across it, and nothing else: no interpolation, no extrapolation.

    Publishes ``{key}_held``, the number of consecutive samples held **for
    the current step**: 0 when this step's sample was good, 1 for the first
    sample of a gap, and so on.  That is the record of a hold; nothing is
    logged or warned.

    Using it:

    * **Register it before any smoothing filter on the same key.**  Filters
      on one key run in registration order, so a hold added after a
      :class:`ScalarKalman` comes too late to stop a NaN.
    * **Set** ``max_held`` **in any twin that runs unattended.**  Without a
      limit a dead instrument is held forever, and the twin runs on a value
      that stopped being measured.
    * On a key a component *provides*, a hold can mask a coupled group that
      is genuinely diverging, which
      :class:`~dt_tools.core.resolve.NonFiniteError` would otherwise catch.
      That is allowed, for a model output that is occasionally NaN, but
      discouraged for physics outputs.

    Example:
        >>> twin.add_filter(HoldLastGood("power", above=0.0, max_held=10))

    Args:
        key: The context key to condition.
        above: A sample must be strictly greater than this to be good.
            None for no lower bound.
        below: A sample must be strictly less than this to be good.  None
            for no upper bound.
        max_held: The most consecutive bad samples held before the next one
            raises.  None for no limit.

    Raises:
        ValueError: If *key* is empty, *max_held* is not a whole number
            of at least 1, a bound is NaN, or *above* is not below *below*.
        GapError: When conditioning, if the first sample the filter sees is
            bad, so there is nothing to hold, or a gap runs past
            *max_held*.
        TypeError: When conditioning, if a sample is not a real number and
            not one of the bad values above: ``"NA"``, a boolean, a list.
            That is a wiring mistake, not a gap.
    """

    state_attrs = ("_last_input", "_seen", "_last_good", "_held")
    configuration_attrs = ("key", "above", "below", "max_held")

    def __init__(
        self,
        key: str,
        *,
        above: float | None = None,
        below: float | None = None,
        max_held: int | None = None,
    ) -> None:
        super().__init__(key)
        if max_held is not None and (
            isinstance(max_held, bool)
            or not isinstance(max_held, Integral)
            or max_held < 1
        ):
            raise ValueError(
                f"max_held must be a whole number of samples, at least 1, or "
                f"None for no limit; got {max_held!r}"
            )
        self.above = None if above is None else _as_float(above)
        self.below = None if below is None else _as_float(below)
        for name, bound in (("above", self.above), ("below", self.below)):
            if bound is not None and math.isnan(bound):
                raise ValueError(
                    f"{name} is NaN, so it would bound nothing; pass a number, "
                    "or None for no bound"
                )
        if (
            self.above is not None
            and self.below is not None
            and self.above >= self.below
        ):
            raise ValueError(
                f"above must be less than below, or every sample is bad; got "
                f"above={above}, below={below}"
            )
        self.max_held = None if max_held is None else int(max_held)
        self._last_good: float | None = None
        self._held = 0
        # This step's count, for diagnostics() to publish. A cache, not
        # state: estimate() overwrites it on every sweep and commit() drops
        # it, so it never changes what estimate() returns.
        self._pending_held: int | None = None

    @property
    def diagnostic_keys(self) -> frozenset[str]:
        """The held-count key."""
        return frozenset({f"{self.key}_held"})

    def _is_bad(self, value: Any) -> bool:
        """Whether *value* is a bad sample.

        Args:
            value: The sample.

        Returns:
            True for a missing, non-finite or out-of-range sample.

        Raises:
            TypeError: If *value* is neither a real number nor one of the
                missing values.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return True
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"{type(self).__name__} on {self.key!r} needs a real number, "
                f"got {value!r}. That is a wiring mistake, not a gap: only "
                "None, a blank string or a non-finite or out-of-range number "
                "is a bad sample. Convert it to a number in the source or "
                "reader, or filter a different key."
            )
        number = _as_float(value)
        return (
            not math.isfinite(number)
            or (self.above is not None and number <= self.above)
            or (self.below is not None and number >= self.below)
        )

    def _hold(self, value: Any) -> tuple[float, int]:
        """The value to pass on and this step's held count, not stored.

        Args:
            value: The sample.

        Returns:
            ``(value to pass on, consecutive held count)``.

        Raises:
            GapError: If there is no last good value yet, or the gap has
                already held *max_held* samples.
        """
        if not self._is_bad(value):
            return _as_float(value), 0
        if self._last_good is None:
            raise GapError(self.key, value, 0)
        if self.max_held is not None and self._held >= self.max_held:
            raise GapError(self.key, value, self._held, self.max_held)
        return self._last_good, self._held + 1

    def estimate(self, value: Any, ctx: Mapping[str, Any]) -> float:
        """The sample, or the last good value in its place."""
        held_value, self._pending_held = self._hold(value)
        return held_value

    def commit(self, value: Any) -> None:
        """Store a good sample, or count one more held."""
        held_value, self._held = self._hold(value)
        self._last_good = held_value
        self._pending_held = None

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Put back the saved state, dropping any uncommitted count."""
        super().load_state_dict(state)
        self._pending_held = None

    def diagnostics(self) -> dict[str, Any]:
        """This step's held count, or the last committed one."""
        held = self._held if self._pending_held is None else self._pending_held
        return {f"{self.key}_held": held}


class Estimator(Component):
    """Applies a :class:`Filter` as a component, taking itself out of the loop.

    A filter conditions a value *in* the loop, so a coupled group converges
    on it.  An estimator does the opposite: it wraps the same filter in a
    component that publishes a **committed** estimate, folding the
    measurement in only at ``finalize_step``.  With no ``requires`` and the
    measurement arriving through ``finalizes_from`` -- which creates no
    dependency edge -- it **removes** the cycle rather than converging inside
    it.  The cost is one step of lag.

    Reach for it when the iteration is the problem and the lag is not: an
    expensive model, or a measurement whose key differs from the estimate's.

    It is concrete, and composes rather than being subclassed.  Any filter
    works in either role, so there is no second class per filter type and no
    duplicated recursion -- the filter it is given is the one and only
    implementation.

    Example:
        >>> twin.add(Estimator("power_filter", ScalarKalman("power_rom"),
        ...                    estimate_key="power"))

    Args:
        name: Component name.
        conditioner: The filter to apply.  Its ``key`` is the measurement
            read at finalize.
        estimate_key: Key the estimate is published under.
        initial: What to publish before the first measurement is folded in.
            ``execute`` runs before the first ``finalize_step``, so something
            has to be there.

    Raises:
        ValueError: If *name* or *estimate_key* is empty, or if
            *estimate_key* is the key the filter reads -- an estimator
            publishes a different key from the one it measures, or it would
            be conditioning in place and should be a plain filter.
        TypeError: If *conditioner* is not a :class:`Filter`.
    """

    state_attrs = ("_committed",)
    configuration_attrs = ("conditioner", "estimate_key")

    def __init__(
        self,
        name: str,
        conditioner: Filter,
        *,
        estimate_key: str,
        initial: Any = 0.0,
    ) -> None:
        if not str(name):
            raise ValueError("an estimator needs a name")
        if not isinstance(conditioner, Filter):
            raise TypeError(
                f"conditioner must be a Filter, got "
                f"{type(conditioner).__name__}"
            )
        if not str(estimate_key):
            raise ValueError("an estimator needs an estimate_key")
        if estimate_key == conditioner.key:
            raise ValueError(
                f"estimate_key and the filter's key are both "
                f"{estimate_key!r}; an estimator publishes a different key "
                "from the one it measures. To condition a key in place, add "
                "the filter with twin.add_filter() instead."
            )
        self._name = str(name)
        self.conditioner = conditioner
        self.estimate_key = str(estimate_key)
        self._committed = initial

    @property
    def measurement_key(self) -> str:
        """The key the filter reads, taken from the filter itself."""
        return self.conditioner.key

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """Nothing: the measurement is read at finalize, not during a sweep.

        This is what takes an estimator out of the cycle beside it.
        """
        return set()

    @property
    def provides(self) -> set[str]:
        """The estimate, and whatever diagnostics the filter publishes."""
        return {self.estimate_key} | set(self.conditioner.diagnostic_keys)

    @property
    def finalizes_from(self) -> set[str]:
        """The measurement, read once the step has converged."""
        return {self.measurement_key}

    @property
    def estimate(self) -> Any:
        """The committed estimate."""
        return self._committed

    def execute(self, ctx: Any) -> None:
        """Publish the committed estimate.  Repeatable by construction."""
        ctx[self.estimate_key] = self._committed
        for key, value in self.conditioner.diagnostics().items():
            ctx[key] = value

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Fold in this step's measurement, exactly once."""
        measurement = ctx[self.measurement_key]
        # estimate() then commit() both read the same committed prior, so the
        # value stored here is exactly what the filter now holds.
        self._committed = self.conditioner.estimate(measurement, ctx)
        self.conditioner.commit(measurement)

    def state_dict(self) -> dict[str, Any]:
        """The committed estimate, and the filter's own state."""
        return {**super().state_dict(), "conditioner": self.conditioner.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Put back the estimate and the filter's state."""
        own = dict(state)
        conditioner = own.pop("conditioner", None)
        super().load_state_dict(own)
        self.conditioner.load_state_dict(conditioner or {})

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"Estimator(name={self._name!r}, {self.measurement_key!r} -> "
            f"{self.estimate_key!r}, {type(self.conditioner).__name__})"
        )
