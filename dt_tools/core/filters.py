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

When a filter is the wrong tool
-------------------------------

A key that is provided by one component *and required by another* cannot be
conditioned this way: the post-loop pass runs after its consumer has already
read the raw value.  That is reported as a
:class:`FilterPlacementError` rather than quietly half-working, and the answer
is an :class:`Estimator`, which is a component and so has a position in the
plan.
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
    "FilterPlacementError",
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


class FilterPlacementError(FilterError):
    """Raised when a filtered key is consumed inside the plan.

    A post-loop filter runs once the whole plan has finished.  If a component
    *requires* the key, it read the raw value long before that, so the filter
    would condition the published number while the model ran on the noise --
    the half-working case, which is worse than either extreme.

    Attributes:
        key: The key that is filtered too late.
        provider: Name of the component that provides it.
        consumers: Names of the components that require it.
    """

    def __init__(self, key: str, provider: str, consumers: list[str]) -> None:
        self.key = key
        self.provider = provider
        self.consumers = consumers
        super().__init__(
            f"{key!r} is provided by {provider!r} and required by "
            f"{consumers!r}, so a filter on it would run too late: those "
            f"components read the unfiltered value while the plan ran. "
            f"Use an Estimator instead -- it is a component, so it has a "
            f"position in the plan -- or filter a key that nothing consumes."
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

    Subclasses implement :meth:`update`.  The framework calls
    :meth:`apply_to`, which is what guarantees the value goes back under the
    key it came from.

    Args:
        key: The context key to condition.

    Raises:
        ValueError: If *key* is empty.
    """

    def __init__(self, key: str) -> None:
        if not str(key):
            raise ValueError("a filter needs a key to condition")
        self.key = str(key)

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

        Args:
            ctx: The mutable context.

        Raises:
            KeyError: If the key is absent.  The twin checks for this before
                running, so reaching it here means the context was built by
                hand.
        """
        ctx[self.key] = self.update(ctx[self.key], ctx)
        for name, value in self.diagnostics().items():
            ctx[name] = value

    @abstractmethod
    def update(self, value: Any, ctx: Mapping[str, Any]) -> Any:
        """Return the conditioned value.

        Args:
            value: The current value of the key.
            ctx: The rest of the state, for a filter that needs it.

        Returns:
            The value to write back under the same key.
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

    def update(self, measurement: float) -> float:
        """Fold in one measurement and return the new estimate.

        Args:
            measurement: z, the observed value.

        Returns:
            The updated estimate.
        """
        z = float(measurement)
        if self.estimate is None:
            self.estimate = z
            self.innovation = 0.0
            return self.estimate

        predicted = self.transition * self.estimate
        predicted_variance = (
            self.transition * self.variance * self.transition
            + self.process_variance
        )
        self.innovation = z - self.observation * predicted
        gain = (
            predicted_variance
            * self.observation
            / (
                self.observation * predicted_variance * self.observation
                + self.measurement_variance
            )
        )
        self.estimate = predicted + gain * self.innovation
        self.variance = (1.0 - gain * self.observation) * predicted_variance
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

    def update(self, value: Any, ctx: Mapping[str, Any]) -> float:
        """Fold *value* in as a measurement and return the estimate."""
        return self._kalman.update(value)

    def diagnostics(self) -> dict[str, Any]:
        """The variance and the innovation."""
        return {
            f"{self.key}_variance": self._kalman.variance,
            f"{self.key}_innovation": self._kalman.innovation,
        }


class Estimator(Component, ABC):
    """A filter that has a position in the plan, for a key others consume.

    :class:`Filter` conditions the two ends of a step, which is the wrong
    shape when a value is produced *and* consumed inside the plan -- a power
    a thermal solve reads, say.  An estimator is a component, so it has a
    position in the graph and its consumers can be ordered after it.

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
