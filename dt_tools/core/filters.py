"""Signal conditioning at the two ends of a step.

A measured rod position is noisy; so is a power reconstructed by a reduced
order model.  A filter smooths such a signal **in place** -- it reads a
context key and writes the same key back, so nothing downstream has to know
whether a value was filtered, and the context never carries a ``power`` beside
a ``power_raw``.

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

Filters run in :meth:`~dt_tools.core.twin.Twin.step` and **not** in
:meth:`~dt_tools.core.twin.Twin.run`.  A filter carries state; advancing it is
exactly the kind of thing ``run`` promises not to do.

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

Filtering inside a loop
-----------------------

The interesting case is a key that is produced *and consumed* inside the
plan -- a power a thermal solve reads, whose reactivity feeds back into the
power.  Conditioning that after the plan would be pointless: the consumer
read the raw value long before.  So it is conditioned **where it is
produced**, on every sweep, and the group converges on the filtered value.

That works because :meth:`Filter.estimate` does not advance the filter.  The
map the group iterates therefore stays fixed for the whole step, so a fixed
point exists -- and measurement shows it converges *faster* than the
unfiltered loop, because a filter with gain ``K < 1`` damps the feedback in
the same way under-relaxation does.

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
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from dt_tools.core.component import Component

__all__ = [
    "Estimator",
    "Filter",
    "FilterCollisionError",
    "FilterError",
    "FilterKeyError",
    "KalmanEstimator",
    "ScalarKalman",
]


class FilterError(RuntimeError):
    """Base class for filter wiring failures."""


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
    """Raised when a filter's diagnostics would overwrite a component's output.

    Diagnostics are written straight into the context, so a name shared with
    something a component provides would silently replace it -- and which one
    survived would depend on whether the filter ran before or after the plan.

    Attributes:
        key: The diagnostic key that collides.
        provider: Name of the component that also provides it.
    """

    def __init__(self, key: str, provider: str) -> None:
        self.key = key
        self.provider = provider
        super().__init__(
            f"filter diagnostic {key!r} is also provided by {provider!r}, so "
            f"one would silently overwrite the other. Rename the filtered "
            f"key, or the component's output."
        )


class Filter(ABC):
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


# One public method by design: it is the recursion, shared by the filter
# and the estimator so the two cannot drift apart.
class _ScalarKalman:  # pylint: disable=too-few-public-methods
    """The scalar Kalman recursion, shared by the filter and the estimator.

    One state, one measurement, no matrices::

        predict   x' = F x           P' = F P F + Q
        update    y  = z - H x'      K  = P' H / (H P' H + R)
                  x  = x' + K y      P  = (1 - K H) P'

    The estimate initialises from the first measurement rather than from a
    supplied guess, because a guess that is wrong by orders of magnitude
    takes a long time to forget and there is nothing better to use.

    Args:
        process_variance: Q, how much the truth is expected to move between
            steps.  Larger tracks faster and smooths less.
        measurement_variance: R, how noisy the measurement is.  Larger
            smooths more and lags more.
        transition: F, the state transition.  One for a quantity that is
            expected to stay put between steps.
        observation: H, the measurement scaling.  One when the measurement is
            of the state itself.
        initial_variance: P at the first sample.

    Raises:
        ValueError: If a variance is negative, or *measurement_variance* is
            zero, which would make the gain infinite.
    """

    def __init__(
        self,
        *,
        process_variance: float = 1e-3,
        measurement_variance: float = 0.5,
        transition: float = 1.0,
        observation: float = 1.0,
        initial_variance: float = 1.0,
    ) -> None:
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
        self.variance = float(initial_variance)
        self.estimate: float | None = None
        self.innovation = 0.0

    def _step(self, measurement: float) -> tuple[float, float, float]:
        """One predict/update, returning it rather than storing it.

        Args:
            measurement: z, the observed value.

        Returns:
            ``(estimate, variance, innovation)``.
        """
        z = float(measurement)
        if self.estimate is None:
            return z, self.variance, 0.0

        predicted = self.transition * self.estimate
        predicted_variance = (
            self.transition * self.variance * self.transition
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

    def peek(self, measurement: float) -> float:
        """The estimate this measurement would give, without advancing.

        Args:
            measurement: z, the observed value.

        Returns:
            The estimate.
        """
        return self._step(measurement)[0]

    def update(self, measurement: float) -> float:
        """Fold in one measurement, advancing the filter.

        Args:
            measurement: z, the observed value.

        Returns:
            The updated estimate.
        """
        self.estimate, self.variance, self.innovation = self._step(measurement)
        return self.estimate


class ScalarKalman(Filter):
    """A scalar Kalman filter on one context key.

    The usual reason to reach for this: a signal that is noisy but whose
    truth moves slowly, such as a detector count rate or a reconstructed
    power.  Tune with the ratio ``process_variance / measurement_variance``
    -- large tracks the measurement, small trusts the model.

    Publishes ``{key}_variance`` and ``{key}_innovation``.  The innovation is
    the part of the measurement the filter did not predict, and watching it is
    how the two variances get tuned: it should look like noise, not like a
    trend the filter is failing to follow.

    Example:
        >>> twin.add_filter(ScalarKalman("detector", measurement_variance=4.0))

    Args:
        key: The context key to condition.
        process_variance: Q.
        measurement_variance: R.
        transition: F.
        observation: H.
        initial_variance: P at the first sample.

    Raises:
        ValueError: If *key* is empty or a variance is unusable.
    """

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
        self._kalman = _ScalarKalman(
            process_variance=process_variance,
            measurement_variance=measurement_variance,
            transition=transition,
            observation=observation,
            initial_variance=initial_variance,
        )

    @property
    def diagnostic_keys(self) -> frozenset[str]:
        """The variance and innovation keys."""
        return frozenset({f"{self.key}_variance", f"{self.key}_innovation"})

    @property
    def variance(self) -> float:
        """Current estimate variance, P."""
        return self._kalman.variance

    @property
    def innovation(self) -> float:
        """The last measurement residual, zero before the first sample."""
        return self._kalman.innovation

    def estimate(self, value: Any, ctx: Mapping[str, Any]) -> float:
        """The estimate *value* implies, without advancing the filter."""
        return self._kalman.peek(value)

    def commit(self, value: Any) -> None:
        """Fold the converged measurement in."""
        self._kalman.update(value)

    def diagnostics(self) -> dict[str, Any]:
        """The variance and the innovation, as last committed."""
        return {
            f"{self.key}_variance": self._kalman.variance,
            f"{self.key}_innovation": self._kalman.innovation,
        }


class Estimator(Component, ABC):
    """A filter that has a position in the plan, for a key others consume.

    A :class:`Filter` conditions a value *in* the loop, so the group
    converges on it.  An estimator does something different: it takes itself
    *out* of the loop.  Reach for it when the lag is acceptable and the
    iteration is not -- an expensive model, or a measurement whose key
    differs from the estimate's.

    It splits the two phases:

    * ``execute`` publishes the **committed** estimate.  It folds nothing in,
      so it is repeatable -- which is exactly what a Kalman update in
      ``execute`` gets wrong, moving the target a group is trying to converge
      on.
    * ``finalize_step`` folds in the measurement, once per step.

    That split does more than make it safe in a cycle: it **removes the
    cycle**.  ``requires`` is empty and the measurement is read through
    ``finalizes_from``, which creates no dependency edge, so an estimator
    dropped between a noisy producer and its consumer turns what would have
    been a coupled group into a plain chain.  It is the same mechanism
    :class:`~dt_tools.components.bateman.ChainBatemanComponent` uses to keep
    xenon out of the flux loop.

    The cost is one step of lag: consumers see the estimate formed from
    measurements up to the *previous* step.  That is the price of breaking the
    cycle, and it is why :class:`Filter` exists for the cases that do not need
    it.

    Args:
        name: Component name.
        measurement_key: Key holding the noisy value, read at finalize.
        estimate_key: Key the estimate is published under.

    Raises:
        ValueError: If a key is empty, or the two keys are the same -- which
            would make the component provide what it measures and put it in a
            cycle with itself.
    """

    def __init__(
        self, name: str, *, measurement_key: str, estimate_key: str
    ) -> None:
        if not str(name):
            raise ValueError("an estimator needs a name")
        if not str(measurement_key) or not str(estimate_key):
            raise ValueError("an estimator needs both of its keys")
        if measurement_key == estimate_key:
            raise ValueError(
                f"measurement_key and estimate_key are both "
                f"{estimate_key!r}; an estimator publishes a different key "
                "from the one it measures, or it would depend on itself"
            )
        self._name = str(name)
        self.measurement_key = str(measurement_key)
        self.estimate_key = str(estimate_key)

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """Nothing: the measurement is read at finalize, not during a sweep.

        This is what keeps an estimator out of the cycle it sits beside.
        """
        return set()

    @property
    def provides(self) -> set[str]:
        """The estimate, and any diagnostics."""
        return {self.estimate_key} | set(self.diagnostic_keys)

    @property
    def finalizes_from(self) -> set[str]:
        """The measurement, read once the step has converged."""
        return {self.measurement_key}

    @property
    def diagnostic_keys(self) -> frozenset[str]:
        """Extra keys :meth:`diagnostics` writes, empty by default."""
        return frozenset()

    def execute(self, ctx: Any) -> None:
        """Publish the committed estimate.  Repeatable by construction."""
        ctx[self.estimate_key] = self.estimate
        for name, value in self.diagnostics().items():
            ctx[name] = value

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Fold in this step's measurement, exactly once."""
        self.advance(ctx[self.measurement_key], ctx)

    @property
    @abstractmethod
    def estimate(self) -> Any:
        """The current committed estimate."""

    @abstractmethod
    def advance(self, measurement: Any, ctx: Mapping[str, Any]) -> None:
        """Fold *measurement* into the estimate.

        Args:
            measurement: The value read from ``measurement_key``.
            ctx: The converged state, read-only.
        """

    def diagnostics(self) -> dict[str, Any]:
        """Extra values to publish, empty by default."""
        return {}

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"{type(self).__name__}(name={self._name!r}, "
            f"{self.measurement_key!r} -> {self.estimate_key!r})"
        )


class KalmanEstimator(Estimator):
    """A scalar Kalman estimator, for a key the plan consumes.

    The same recursion as :class:`ScalarKalman`, in the shape that is safe
    inside a coupled group.  Reach for it when the noisy value feeds back --
    a reduced-order model's power driving a temperature that drives the
    reactivity that drives the power.

    Example:
        >>> twin.add(KalmanEstimator("power_filter",
        ...                          measurement_key="power_rom",
        ...                          estimate_key="power"))

    Args:
        name: Component name.
        measurement_key: Key holding the noisy value.
        estimate_key: Key the estimate is published under.
        initial_estimate: What to publish before the first measurement has
            been folded in.  ``execute`` runs before the first
            ``finalize_step``, so something has to be there.
        process_variance: Q.
        measurement_variance: R.
        transition: F.
        observation: H.
        initial_variance: P at the first sample.

    Raises:
        ValueError: If a key is unusable or a variance is.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        name: str,
        *,
        measurement_key: str,
        estimate_key: str,
        initial_estimate: float = 0.0,
        process_variance: float = 1e-3,
        measurement_variance: float = 0.5,
        transition: float = 1.0,
        observation: float = 1.0,
        initial_variance: float = 1.0,
    ) -> None:
        super().__init__(
            name, measurement_key=measurement_key, estimate_key=estimate_key
        )
        self._kalman = _ScalarKalman(
            process_variance=process_variance,
            measurement_variance=measurement_variance,
            transition=transition,
            observation=observation,
            initial_variance=initial_variance,
        )
        self._initial = float(initial_estimate)

    @property
    def diagnostic_keys(self) -> frozenset[str]:
        """The variance and innovation keys."""
        return frozenset(
            {f"{self.estimate_key}_variance", f"{self.estimate_key}_innovation"}
        )

    @property
    def estimate(self) -> float:
        """The committed estimate, or the initial value before any measurement."""
        if self._kalman.estimate is None:
            return self._initial
        return self._kalman.estimate

    @property
    def variance(self) -> float:
        """Current estimate variance, P."""
        return self._kalman.variance

    @property
    def innovation(self) -> float:
        """The last measurement residual."""
        return self._kalman.innovation

    def advance(self, measurement: Any, ctx: Mapping[str, Any]) -> None:
        """Fold in one measurement."""
        self._kalman.update(measurement)

    def diagnostics(self) -> dict[str, Any]:
        """The variance and the innovation."""
        return {
            f"{self.estimate_key}_variance": self._kalman.variance,
            f"{self.estimate_key}_innovation": self._kalman.innovation,
        }
