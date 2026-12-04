"""Twin: the digital twin runner that orchestrates component execution.

The Twin class manages a collection of components, resolves their execution
order based on dependencies, and runs them in sequence.  When the dependency
graph contains cycles (coupled components), the runner iterates the coupled
group using a Gauss-Seidel scheme until convergence.
"""

# Past the 1000-line cap. The convergence numerics (_flatten, _equal,
# _convergence_metric) and the filter plumbing each want their own module;
# that is a move, not a change, and not this module's to make here.
# pylint: disable=too-many-lines

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from dt_tools.core.checkpoint import check_state_keys
from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.filters import (
    Filter,
    FilterCollisionError,
    FilterKeyError,
    FilterReuseError,
)
from dt_tools.core.accelerate import ACCELERATIONS, ANDERSON, PICARD, Accelerator
from dt_tools.core.converge import CRITERIA, ESTIMATE, RESIDUAL, Progress
from dt_tools.core.rates import Schedule
from dt_tools.core.sweep import (
    GAUSS_SEIDEL,
    JACOBI,
    SWEEPS,
    gauss_seidel_sweep,
    jacobi_sweep,
)
from dt_tools.core.resolve import (
    DivergenceError,
    ConvergenceError,
    CoupledGroup,
    DependencyResolver,
    ExecutionStep,
    NonFiniteError,
)


def _provided(components: list[Component]) -> set[str]:
    """Every key a set of components provides."""
    return {key for component in components for key in component.provides}


def _flatten(value: Any) -> tuple[float, ...] | None:
    """Return *value* as a flat tuple of floats, or None if it is not numeric.

    Handles a scalar, an array of any shape, and a sequence, without
    importing numpy -- core ``dt_tools`` has no third-party dependencies.
    Anything exposing a no-argument ``ravel`` is taken through it, so an
    n-dimensional array is flattened rather than iterated a row at a time.

    A mapping is read by *value* in sorted key order rather than iterated,
    since iterating one yields its keys: a dict keyed by numbers would
    otherwise report those keys as its value and appear converged however
    much the values moved.

    A sequence whose items are themselves numeric -- a ``Mapped`` gather of
    one profile per member -- is flattened through them.  Only a leaf that
    is not a number refuses.

    Args:
        value: The value to reduce.  Iterated more than once, so a one-shot
            iterator is not a valid argument.

    Returns:
        Its elements as floats, or None if any leaf is not a number.
    """
    try:
        return (float(value),)
    except (TypeError, ValueError):
        pass

    # Iterating a mapping yields its keys, so a dict of numeric keys would
    # report those keys as its value and look converged however much the
    # values moved. Read the values instead, in a fixed order -- which is
    # also the only way a cross-section set converges on the group's own
    # tolerances rather than on whatever its __eq__ happens to allow.
    keys = getattr(value, "keys", None)
    if isinstance(value, Mapping) or (
        callable(keys) and hasattr(value, "__getitem__")
    ):
        return _flatten_mapping(value)

    ravel = getattr(value, "ravel", None)
    if callable(ravel):
        try:
            value = ravel()
        except TypeError:
            # Something else called ravel; it is not an array we can read.
            return None

    # LookupError too: an object with __getitem__ but no __iter__ is
    # iterated by index, so asking it for item 0 can raise KeyError rather
    # than saying it is not a sequence.
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError, LookupError):
        pass

    # One element at a time, for a sequence of sequences. Kept off the path
    # above because that one converts a whole array in a single pass.
    return _flatten_items(value)


def _flatten_items(value: Any) -> tuple[float, ...] | None:
    """Flatten a sequence whose items need flattening themselves.

    Args:
        value: A sequence none of whose items converted directly.

    Returns:
        Every leaf as a float, or None if one of them is not a number.
    """
    try:
        items = list(value)
    except (TypeError, LookupError):
        return None

    flattened: list[float] = []
    for item in items:
        # Iterating a one-character string yields that string again, so
        # following one would recurse forever. A numeric string has already
        # been converted by the caller's first attempt.
        if isinstance(item, (str, bytes, bytearray)):
            return None
        part = _flatten(item)
        if part is None:
            return None
        flattened.extend(part)
    return tuple(flattened)


def _flatten_mapping(value: Any) -> tuple[float, ...] | None:
    """Return a mapping's values as a flat tuple of floats, or None.

    Sorted by name, so the same set of names always reduces to the same
    ordering and successive sweeps are compared entry against entry.

    Args:
        value: Something with ``keys()`` and ``__getitem__``.

    Returns:
        Its values' elements as floats, or None if any of them is not a
        number, or if its names cannot be ordered.
    """
    try:
        names = sorted(value.keys())
    except TypeError:
        return None
    flattened: tuple[float, ...] = ()
    for name in names:
        part = _flatten(value[name])
        if part is None:
            return None
        flattened += part
    return flattened


def _all_finite(values: tuple[float, ...]) -> bool:
    """Whether every element is a real number rather than a NaN or infinity."""
    return all(map(math.isfinite, values))


def _equal(left: Any, right: Any) -> bool:
    """Compare two values, treating an ambiguous comparison as unequal.

    ``==`` on two arrays returns an array, and taking its truth value
    raises.  A key that cannot say whether it changed is treated as having
    changed, which is the safe direction: it delays convergence rather than
    declaring it early.
    """
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _convergence_metric(
    old: dict[str, Any],
    new: dict[str, Any],
    atol: float,
    rtol: float,
) -> tuple[float, str | None, float, float]:
    """Normalised convergence error across a group's feedback keys.

    Each key's change is measured against the change allowed for *that key*,
    ``atol + rtol * |value|``.  The group has converged when the worst key
    scores below 1.0.

    The mixed form matters whenever one group couples quantities of different
    magnitude.  A purely absolute test cannot converge a key of magnitude
    1e13 against a tolerance of 1e-6; a purely relative test cannot converge
    a key heading to 0.0, because its change and its value shrink together
    and their ratio never falls.  Scaling by ``atol + rtol * |value|`` is
    relative for large values and absolute near zero.

    An array-valued key is reduced by its worst element: the largest change
    against the largest magnitude.  One unconverged entry of a profile
    therefore holds the whole key back, and a key whose length changed
    counts as not converged at all.

    Non-numeric values contribute 0 when unchanged and 1 otherwise, so a
    flipped flag counts as not-yet-converged.

    A key holding a non-finite value scores infinity and reports an
    *infinite* change, which is how the caller tells it apart from a merely
    large one.  It cannot be scored: NaN compares false against everything,
    so both ``max`` and the worst-key test below would otherwise settle it
    by the order the keys are visited in.  The alphabetically first such key
    is reported, so the failure does not move with the iteration order.

    Args:
        old: Feedback-key values before the sweep.
        new: Feedback-key values after the sweep.
        atol: Absolute tolerance; must be > 0 so the scale is never zero.
        rtol: Relative tolerance.

    Returns:
        ``(worst error, worst key, that key's change, that key's magnitude)``.
        The key is None only when there are no feedback keys.
    """
    worst = 0.0
    worst_key: str | None = None
    worst_delta = 0.0
    worst_value = 0.0
    nonfinite: dict[str, float] = {}

    for key in old:
        o, n = old[key], new[key]
        before, after = _flatten(o), _flatten(n)
        if before is None or after is None or len(before) != len(after):
            delta = 0.0 if _equal(o, n) else 1.0
            value = 0.0
        else:
            if not _all_finite(before) or not _all_finite(after):
                nonfinite[key] = max((abs(b) for b in after), default=0.0)
                continue
            # Worst element decides, so one unconverged entry of a profile
            # holds the whole key back.  An empty array is trivially
            # converged.
            delta = max((abs(b - a) for a, b in zip(before, after)), default=0.0)
            value = max((abs(b) for b in after), default=0.0)
        error = delta / (atol + rtol * value)
        if worst_key is None or error > worst:
            worst, worst_key, worst_delta, worst_value = error, key, delta, value

    if nonfinite:
        key = min(nonfinite)
        return math.inf, key, math.inf, nonfinite[key]

    return worst, worst_key, worst_delta, worst_value


# Fourteen attributes: the components and their data, the filters, the
# schedule, and ten settings for how a coupled group is solved. The ten are
# what wants grouping into a per-group policy object -- the exemption is
# here rather than in pyproject so the cap still protects everything else.
@dataclass
class Twin:  # pylint: disable=too-many-instance-attributes
    """Digital twin runner that orchestrates component execution.

    The Twin manages components, resolves execution order, and runs
    components in sequence while passing data through a shared context.

    When the dependency graph contains coupled components (cycles), the
    runner iterates those groups using a Gauss-Seidel scheme until the
    feedback-key residual drops below *tolerance* or *max_iterations*
    is reached.

    Attributes:
        components: List of components to execute.
        initial_data: Initial data to populate the context before execution.
        max_iterations: Maximum iterations for coupled groups.
        atol: Absolute convergence tolerance for feedback keys.  Dominates
            the test for keys at or near zero.  Must be > 0.
        rtol: Relative convergence tolerance for feedback keys.  Dominates
            the test for large-magnitude keys such as a neutron flux.  The
            default is tighter than a bare 1e-6 so that ordinary-scale
            models are not silently converged less far than they were under
            the old absolute-only test.
        tolerance: Deprecated.  Setting it is equivalent to
            ``atol=tolerance, rtol=0`` -- a purely absolute test, which
            cannot converge a key whose magnitude far exceeds it.
        filters: Signal conditioners applied in place.  See
            :mod:`dt_tools.core.filters`.

    Example:
        >>> twin = Twin()
        >>> twin.add(InputComponent())
        >>> twin.add(ProcessComponent())
        >>> twin.add(OutputComponent())
        >>> result = twin.run({"input_value": 42})
        >>> print(result["output_value"])
    """

    components: list[Component] = field(default_factory=list)
    initial_data: dict[str, Any] = field(default_factory=dict)
    max_iterations: int = 100
    atol: float = 1e-9
    rtol: float = 1e-8
    tolerance: float | None = None
    filters: list[Filter] = field(default_factory=list)
    sweep: str = GAUSS_SEIDEL
    max_workers: int = 1
    acceleration: str = PICARD
    acceleration_depth: int = 5
    relaxation: float = 1.0
    criterion: str = RESIDUAL
    schedule: Schedule = field(default_factory=Schedule, repr=False)

    def __post_init__(self) -> None:
        """Validate the iteration and convergence settings.

        Raises:
            ValueError: If *max_iterations* < 1, *atol* <= 0, *rtol* < 0,
                a *tolerance* <= 0 is supplied, or the sweep settings do not
                go together.
        """
        if self.max_iterations < 1:
            raise ValueError(
                f"max_iterations must be >= 1, got {self.max_iterations}"
            )
        self._check_tolerances()
        self._check_sweep()
        self._check_acceleration()
        self._check_criterion()

    def _check_sweep(self) -> None:
        """Validate the sweep settings.

        Resolved per run rather than only at construction, so assigning
        ``twin.sweep`` afterwards is checked too.

        Raises:
            ValueError: If the sweep is not one of :data:`SWEEPS`, if
                *max_workers* < 1, or if workers are asked for alongside a
                Gauss-Seidel sweep -- which cannot use them, since each
                component reads what the one before it wrote.
        """
        if self.sweep not in SWEEPS:
            raise ValueError(
                f"sweep must be one of {list(SWEEPS)}, got {self.sweep!r}"
            )
        if self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {self.max_workers}"
            )
        if self.max_workers > 1 and self.sweep != JACOBI:
            raise ValueError(
                f"a {self.sweep!r} sweep is sequential by construction: each "
                "component reads what the one before it wrote, so its order "
                f"is the algorithm. Set sweep={JACOBI!r} to spread a sweep "
                "over max_workers threads"
            )

    def _check_tolerances(self) -> None:
        """Validate the tolerance settings.

        *atol* must be strictly positive: it is the floor of the per-key
        scale ``atol + rtol * |value|``, so a zero *atol* would divide by
        zero for a feedback key sitting at 0.0.

        Raises:
            ValueError: If any tolerance is out of range.
        """
        if self.tolerance is not None and self.tolerance <= 0:
            raise ValueError(f"tolerance must be > 0, got {self.tolerance}")
        if self.atol <= 0:
            raise ValueError(f"atol must be > 0, got {self.atol}")
        if self.rtol < 0:
            raise ValueError(f"rtol must be >= 0, got {self.rtol}")

    def _effective_tolerances(self) -> tuple[float, float]:
        """Resolve the (atol, rtol) pair actually used for convergence.

        Resolved per run rather than cached in ``__post_init__`` so that
        assigning ``twin.tolerance`` after construction still takes effect.

        Returns:
            The (atol, rtol) pair to use.
        """
        self._check_tolerances()
        if self.tolerance is not None:
            warnings.warn(
                "Twin.tolerance is deprecated; use atol and rtol instead. "
                f"tolerance={self.tolerance!r} is being applied as "
                f"atol={self.tolerance!r}, rtol=0 -- a purely absolute test, "
                "which cannot converge feedback keys whose magnitude is much "
                "larger than that.",
                DeprecationWarning,
                stacklevel=3,
            )
            return self.tolerance, 0.0
        return self.atol, self.rtol

    def add(
        self,
        component: Component,
        *,
        every: int | None = None,
        interval: float | None = None,
        dt_key: str | None = None,
    ) -> "Twin":
        """Add a component to the twin, optionally on its own cadence.

        A component with neither *every* nor *interval* runs on every step.
        Rates apply to :meth:`step` only: :meth:`run` evaluates the model
        without advancing it, so it runs all of it.  See
        :mod:`dt_tools.core.rates`.

        On a step the component skips, its keys keep the values it last
        published.  So do the diagnostics of a filter on one of those keys:
        the filter is not applied, and its diagnostics repeat what it
        published when the component last ran, unless an input overrides
        the key.  See :mod:`dt_tools.core.filters`.

        Args:
            component: The component to add.
            every: Run on every *n*-th step.
            interval: Run when this many seconds of model time have passed.
            dt_key: Context key for the time since this component last ran.

        Returns:
            Self for method chaining.

        Raises:
            ValueError: If the cadence is malformed, if *dt_key* names a
                key the component does not read -- which would look like it
                worked while the component kept using the twin's ``dt`` --
                or if another component already has this one's name.
        """
        self._check_name(component)
        self.components.append(component)
        if every is not None or interval is not None or dt_key is not None:
            self.schedule.add(component, every, interval, dt_key)
        return self

    def add_all(self, components: list[Component]) -> "Twin":
        """Add multiple components to the twin.

        Args:
            components: List of components to add.

        Returns:
            Self for method chaining.

        Raises:
            ValueError: If two of them share a name, or one takes the name
                of a component already added.
        """
        for component in components:
            self._check_name(component)
            self.components.append(component)
        return self

    def _check_name(self, component: Component) -> None:
        """Refuse a component whose name is already taken.

        The resolver keys components, their dependencies and their rates by
        name, so a second component answering to one already present
        replaces the first in the plan while its keys still look provided.
        The run then fails on a missing key that nothing appears to be
        missing.

        Args:
            component: The component about to be added.

        Raises:
            ValueError: If the name is already in use.
        """
        name = component.name
        if any(existing.name == name for existing in self.components):
            raise ValueError(
                f"a component named {name!r} is already in this twin. "
                "Names identify components to the resolver, the schedule "
                "and the graph, so they have to be unique -- give one of "
                "them its own name, which for two instances of the same "
                "class usually means making the name a constructor argument"
            )

    def add_filter(self, filter_: Filter) -> "Twin":
        """Register a signal conditioner.

        Where it runs is inferred from the key: a seeded input is
        conditioned before the plan, and a computed key is conditioned
        wherever it is computed -- including on every sweep of a coupled
        group, so the group converges on the filtered value.  See
        :mod:`dt_tools.core.filters`.

        Conditioning happens in :meth:`run` as well as :meth:`step`,
        because a filter is part of the model -- it changes the fixed point
        a coupled group settles on, so a ``run`` that skipped it would not
        be evaluating the model that was built.  Only :meth:`step`
        *advances* a filter, which is what keeps ``run`` free of side
        effects.

        Args:
            filter_: The filter to add.

        Returns:
            Self for method chaining.
        """
        self.filters.append(filter_)
        return self

    def set_initial(self, key: str, value: Any) -> "Twin":
        """Set an initial value in the context.

        Args:
            key: The context key to set.
            value: The value to set.

        Returns:
            Self for method chaining.
        """
        self.initial_data[key] = value
        return self

    def set_initial_data(self, data: dict[str, Any]) -> "Twin":
        """Set multiple initial values in the context.

        Args:
            data: Dictionary of key-value pairs to set.

        Returns:
            Self for method chaining.
        """
        self.initial_data.update(data)
        return self

    def run(self, inputs: dict[str, Any] | None = None) -> Context:
        """Run the digital twin simulation.

        This method:
        1. Creates a new context with initial data and inputs
        2. Resolves component execution order
        3. Executes each component (or iterates coupled groups) in order
        4. Returns the final context

        It does *not* advance component state; use :meth:`step` for that.

        Args:
            inputs: Optional additional inputs to merge with initial_data.
                   These take precedence over initial_data for duplicate keys.

        Returns:
            The context after all components have executed.

        Raises:
            ResolutionError: If dependency resolution fails (missing keys,
                           collisions, or missing initial guesses).
            ConvergenceError: If a coupled group does not converge.
        """
        # Create context with initial data
        self._check_filters(inputs)
        ctx = self._seed(inputs, self._diagnostics_by_key())
        for conditioner in self.seeded_filters():
            conditioner.apply_to(ctx)
        self._execute(ctx)
        return ctx

    def _seed(
        self,
        inputs: dict[str, Any] | None,
        diagnostics: Mapping[str, set[str]],
    ) -> Context:
        """Build a fresh context from the initial data and the inputs.

        Args:
            inputs: Per-call inputs, which win over the initial data.
            diagnostics: As :meth:`_diagnostics_by_key` returns them.

        Returns:
            The seeded context.
        """
        ctx = Context()
        ctx.update(self.initial_data)
        # Under the initial data and the inputs: a caller overriding a key
        # by hand means it, and the hold is only standing in for a
        # component that did not run. A filter's held diagnostics describe
        # the held value, so they go with it.
        self.schedule.seed(
            ctx,
            without={
                name for key in inputs or () for name in diagnostics.get(key, ())
            },
        )
        if inputs:
            ctx.update(inputs)
        return ctx

    def _diagnostics_by_key(self) -> dict[str, set[str]]:
        """The diagnostic keys of the filters on each key.

        Returns:
            Filtered key to the keys its filters publish beside it.
        """
        diagnostics: dict[str, set[str]] = {}
        for conditioner in self.filters:
            diagnostics.setdefault(conditioner.key, set()).update(
                conditioner.diagnostic_keys
            )
        return diagnostics

    def _execute(self, ctx: Context, due: set[str] | None = None) -> None:
        """Resolve the plan and run it against *ctx*.

        The plan is resolved over *every* component, whatever is due, so
        the graph is the same on every step; one that is not due is stepped
        over, its outputs already in the context from the hold.

        Args:
            ctx: The seeded context, modified in place.
            due: Names of the components to run, or None for all of them.

        Raises:
            ResolutionError: If dependency resolution fails.
            ConvergenceError: If a coupled group does not converge.
        """
        resolver = DependencyResolver(initial_keys=ctx.keys())
        conditioners = self._filters_by_provider()
        for step in resolver.resolve(self.components):
            if isinstance(step, CoupledGroup):
                members = [
                    c for c in step.components if due is None or c.name in due
                ]
                if not members:
                    continue
                self._iterate_coupled_group(
                    CoupledGroup(members, step.feedback_keys & _provided(members))
                    if len(members) != len(step.components) else step,
                    ctx,
                    conditioners,
                )
            elif due is None or step.name in due:
                step.execute(ctx)
                for conditioner in conditioners.get(step.name, ()):
                    conditioner.apply_to(ctx)

    def step(self, inputs: dict[str, Any] | None = None) -> Context:
        """Run one time step: execute the plan, then advance component state.

        Equivalent to :meth:`run` followed by a call to
        ``finalize_step`` on every component.  Call it repeatedly to march
        a model through time; each call resolves and executes exactly as
        :meth:`run` does, and components carry their own state across calls.

        :meth:`run` deliberately does *not* finalize, so it stays usable for
        evaluating a model without advancing it.

        Args:
            inputs: Optional additional inputs, as for :meth:`run`.

        Returns:
            The context after the plan has run.  Note that state advanced
            during finalization lives inside the components, not here.

        Raises:
            ResolutionError: If dependency resolution fails.
            ConvergenceError: If a coupled group does not converge.
        """
        if not self.schedule:
            ctx = self.run(inputs)
            for conditioner in self.filters:
                conditioner.commit_step()
            self._finalize(ctx)
            return ctx

        self._check_filters(inputs)
        diagnostics = self._diagnostics_by_key()
        ctx = self._seed(inputs, diagnostics)
        elapsed = self.schedule.tick(ctx)
        due = self.schedule.due(self.components, ctx, elapsed)
        for conditioner in self.seeded_filters():
            conditioner.apply_to(ctx)
        self._execute(ctx, due)
        for conditioner in self._filters_for(due):
            conditioner.commit_step()
        self._finalize(ctx, due)
        self.schedule.hold(self.components, ctx, due, diagnostics)
        return ctx

    def _filters_for(self, due: set[str] | None) -> list[Filter]:
        """Filters whose key was produced this step.

        A filter on a held key must not commit: nothing measured it again,
        so folding it in would have the filter learn from its own memory.

        Args:
            due: Names of the components that ran, or None for all of them.

        Returns:
            The filters to commit.
        """
        if due is None:
            return list(self.filters)
        stale = self.schedule.stale_keys(self.components, due)
        return [f for f in self.filters if f.key not in stale]

    def seeded_filters(self) -> list[Filter]:
        """Filters on keys nothing provides, conditioned before the plan.

        A seeded input is what the plan is about to consume, so the only
        useful moment is before it runs.

        Returns:
            The filters, in registration order.
        """
        provided = {key for c in self.components for key in c.provides}
        return [f for f in self.filters if f.key not in provided]

    def _filters_by_provider(self) -> dict[str, list[Filter]]:
        """Filters on computed keys, indexed by the component that writes them.

        A computed key is conditioned where it is computed, immediately after
        its producer, so whatever reads it next reads the conditioned value.
        Inside a coupled group that means every sweep, which is what lets the
        group converge on the filtered value instead of having it smoothed
        afterwards.

        Returns:
            Component name to the filters applied after it, in registration
            order.  Empty when no filters are registered.
        """
        if not self.filters:
            return {}
        provider = {
            key: c.name for c in self.components for key in c.provides
        }
        by_provider: dict[str, list[Filter]] = {}
        for conditioner in self.filters:
            name = provider.get(conditioner.key)
            if name is not None:
                by_provider.setdefault(name, []).append(conditioner)
        return by_provider

    def _check_filters(self, inputs: dict[str, Any] | None = None) -> None:
        """Check every filter has something to condition, at the right time.

        Args:
            inputs: Per-call inputs, which count as seeded keys.

        Raises:
            FilterKeyError: If a filtered key is neither seeded nor provided,
                which would make the filter a silent no-op.
            FilterCollisionError: If a filter's diagnostics would overwrite
                a component's output, a seeded input, or another filter's
                diagnostics.
            FilterReuseError: If one filter object is both registered here
                and owned by a component, which would advance it twice.
        """
        if not self.filters:
            return

        provider = {
            key: c.name for c in self.components for key in c.provides
        }
        seeded = set(self.initial_data)
        if inputs:
            seeded |= set(inputs)

        # A component that owns a filter -- an Estimator -- advances it
        # itself, so the twin must not advance it as well.  Duck-typed, to
        # keep the runner from needing to know the component's type.
        owners = {
            id(getattr(c, "conditioner", None)): c.name for c in self.components
        }

        claimed: dict[str, str] = {}
        for conditioner in self.filters:
            key = conditioner.key
            if key not in provider and key not in seeded:
                raise FilterKeyError(key)

            owner = owners.get(id(conditioner))
            if owner is not None:
                raise FilterReuseError(key, owner)

            for diagnostic in sorted(conditioner.diagnostic_keys):
                if diagnostic in provider:
                    raise FilterCollisionError(
                        diagnostic, f"component {provider[diagnostic]!r}"
                    )
                if diagnostic in seeded:
                    raise FilterCollisionError(
                        diagnostic, "the seeded inputs"
                    )
                if diagnostic in claimed:
                    raise FilterCollisionError(
                        diagnostic,
                        f"the filter on {claimed[diagnostic]!r}",
                    )
                claimed[diagnostic] = key

    def _finalize(self, ctx: Context, due: set[str] | None = None) -> None:
        """Call finalize_step on the components that ran.

        The order is unspecified by contract.  Handing each component a
        read-only view is what makes that safe: no component can write, so
        none can observe another's finalization.

        A component that did not execute does not finalize either --
        advancing state it never computed would be incoherent.

        Args:
            ctx: The converged context.
            due: Names of the components that ran, or None for all of them.
        """
        view = MappingProxyType(ctx.data)
        for component in self.components:
            if due is None or component.name in due:
                component.finalize_step(view)

    def _iterate_coupled_group(
        self,
        group: CoupledGroup,
        ctx: Context,
        conditioners: dict[str, list[Filter]] | None = None,
    ) -> None:
        """Iterate a coupled group until convergence.

        Each iteration sweeps every component in the group and then tests
        the feedback keys against ``atol``/``rtol``.  How a sweep visits
        them is :attr:`sweep`: Gauss-Seidel in the group's internal order,
        or Jacobi against a frozen snapshot, which
        :attr:`max_workers` can spread over threads.  See
        :mod:`dt_tools.core.sweep`.

        **The first sweep is always Gauss-Seidel.**  Only the keys on the
        cycle's back-edges need seeding, so a group's other internal keys
        do not exist until their producer has run once; priming sequentially
        is what lets a Jacobi twin be a drop-in rather than a demand for
        more initial guesses.  It costs nothing: a first sweep is a guess
        either way, and it cannot be judged for convergence regardless --
        a key seen once has nothing to be compared against.

        A filter on a key produced inside the group is applied immediately
        after its producer, on every sweep, so the group converges on the
        *filtered* value rather than smoothing it afterwards.  That is only
        sound because :meth:`~dt_tools.core.filters.Filter.estimate` does not
        advance the filter: the map being iterated stays fixed for the whole
        step, so a fixed point exists.

        Raises:
            ConvergenceError: If convergence is not achieved within
                *max_iterations*.
            ValueError: If the sweep settings do not go together.
        """
        atol, rtol = self._effective_tolerances()
        self._check_sweep()
        self._check_acceleration()
        self._check_criterion()

        # Guard: __post_init__ keeps max_iterations >= 1, so the loop runs.
        error = math.inf
        worst_key: str | None = None
        worst_delta = 0.0
        worst_value = 0.0

        with self._executor_for(group) as executor:
            (
                error, worst_key, worst_delta, worst_value, progress
            ) = self._sweep_to_convergence(
                group, ctx, conditioners, executor, atol, rtol
            )
        judged = progress.estimate if self.criterion == ESTIMATE else error
        if judged < 1.0:
            return

        raise ConvergenceError(
            group_names=group.names,
            iterations=self.max_iterations,
            residual=error,
            worst_key=worst_key,
            worst_delta=worst_delta,
            worst_value=worst_value,
            atol=atol,
            rtol=rtol,
            progress=progress,
        )

    def _executor_for(self, group: CoupledGroup) -> AbstractContextManager:
        """A thread pool for this group's sweeps, or nothing.

        One pool per group per step rather than per sweep: creating one
        costs about 0.2 ms, which is noise beside a group that iterates
        twenty times and nothing at all beside a group that does not run in
        threads.

        Args:
            group: The group about to be iterated.

        Returns:
            A context manager yielding an executor, or ``None``.
        """
        if self.sweep != JACOBI or self.max_workers < 2:
            return nullcontext(None)
        return ThreadPoolExecutor(
            max_workers=min(self.max_workers, len(group.components))
        )

    def _check_acceleration(self) -> None:
        """Validate the acceleration settings.

        Raises:
            ValueError: If the method is unknown, the depth is negative, or
                the relaxation is not positive.
        """
        if self.acceleration not in ACCELERATIONS:
            raise ValueError(
                f"acceleration must be one of {list(ACCELERATIONS)}, got "
                f"{self.acceleration!r}"
            )
        if self.acceleration_depth < 0:
            raise ValueError(
                f"acceleration_depth must be >= 0, got "
                f"{self.acceleration_depth}"
            )
        if self.relaxation <= 0.0:
            raise ValueError(
                f"relaxation must be > 0, got {self.relaxation}"
            )

    def _check_criterion(self) -> None:
        """Validate the convergence criterion.

        Raises:
            ValueError: If it is not one of
                :data:`~dt_tools.core.converge.CRITERIA`.
        """
        if self.criterion not in CRITERIA:
            raise ValueError(
                f"criterion must be one of {list(CRITERIA)}, got "
                f"{self.criterion!r}"
            )

    def _accelerator(self) -> Accelerator | None:
        """An accelerator for one group's iteration, or nothing.

        Returns:
            An :class:`~dt_tools.core.accelerate.Accelerator`, or None when
            the iteration is plain undamped Picard and there is nothing for
            one to do.
        """
        if self.acceleration == ANDERSON:
            return Accelerator(self.acceleration_depth, self.relaxation)
        if self.relaxation != 1.0:
            # A depth of zero extrapolates from nothing, which is Picard
            # with the relaxation applied -- the fix for a group that
            # oscillates rather than converges.
            return Accelerator(0, self.relaxation)
        return None

    def _sweep_to_convergence(
        self,
        group: CoupledGroup,
        ctx: Context,
        conditioners: dict[str, list[Filter]] | None,
        executor: Any,
        atol: float,
        rtol: float,
    ) -> tuple[float, str | None, float, float, Progress]:
        """Sweep until the feedback keys stop moving, or give up.

        Args:
            group: The group to iterate.
            ctx: The shared context.
            conditioners: Filters by producing component.
            executor: Where a parallel sweep runs, or None.
            atol: Absolute tolerance.
            rtol: Relative tolerance.

        Returns:
            ``(error, worst key, its change, its magnitude, progress)`` from
            the last sweep.

        Raises:
            DivergenceError: If the residual grows sweep after sweep, which
                more sweeps cannot fix.
            NonFiniteError: If a watched key holds a NaN or an infinity.
        """
        error = math.inf
        worst_key: str | None = None
        worst_delta = 0.0
        worst_value = 0.0
        accelerator = self._accelerator()
        progress = Progress()

        for iteration in range(1, self.max_iterations + 1):
            parallel = self.sweep == JACOBI and iteration > 1
            # Tested on every key the group exchanges, not only the back
            # edges: see CoupledGroup.internal_keys. Only the back edges are
            # seeded, so on the first sweep the rest have no previous value,
            # and a sweep that produces one for the first time cannot be
            # judged at all.
            watched = group.internal_keys
            unseen = [key for key in watched if key not in ctx]
            old_values = {key: ctx[key] for key in watched if key in ctx}

            if parallel:
                jacobi_sweep(group.components, ctx, conditioners, executor)
            else:
                gauss_seidel_sweep(group.components, ctx, conditioners)

            if unseen:
                # Nothing to compare against: the next sweep judges the lot.
                continue

            new_values = {key: ctx[key] for key in old_values}

            error, worst_key, worst_delta, worst_value = _convergence_metric(
                old_values, new_values, atol, rtol
            )

            # Before Progress sees it: a non-finite residual has no rate to
            # measure, and no number of further sweeps recovers from one.
            if not math.isfinite(worst_delta):
                raise NonFiniteError(
                    group_names=group.names,
                    iterations=iteration,
                    residual=error,
                    worst_key=worst_key,
                    worst_delta=worst_delta,
                    worst_value=worst_value,
                    atol=atol,
                    rtol=rtol,
                )

            progress.observe(error, worst_delta)
            judged = (
                progress.estimate if self.criterion == ESTIMATE else error
            )
            if judged < 1.0:
                break

            # More iterations do not help something that is getting worse,
            # so stop where the diagnosis is still readable.
            if progress.diverging:
                raise DivergenceError(
                    group_names=group.names,
                    iterations=iteration,
                    residual=error,
                    worst_key=worst_key,
                    worst_delta=worst_delta,
                    worst_value=worst_value,
                    atol=atol,
                    rtol=rtol,
                    progress=progress,
                )

            # Accelerate only once the sweep has been judged: the test is on
            # what the components produced, and the extrapolation is where
            # the *next* sweep starts from.
            if accelerator is not None:
                ctx.update(accelerator.next(old_values, new_values))

        return error, worst_key, worst_delta, worst_value, progress

    def validate(
        self, inputs: dict[str, Any] | None = None
    ) -> list[ExecutionStep]:
        """Validate the component graph without executing.

        Args:
            inputs: Optional inputs to consider as initial keys.

        Returns:
            The resolved execution order (list of Component | CoupledGroup).

        Raises:
            ResolutionError: If dependency resolution fails.
        """
        self._check_filters(inputs)

        initial_keys = set(self.initial_data.keys())
        if inputs:
            initial_keys |= set(inputs.keys())

        resolver = DependencyResolver(initial_keys=initial_keys)
        return resolver.resolve(self.components)

    def state_dict(self) -> dict[str, Any]:
        """Everything that has moved since the twin was built, copied.

        Each component's state under its name, each filter's in order, and
        the schedule's model time, rates and held values.  Restoring it into
        a twin built the same way puts that twin exactly where this one is.
        See :mod:`dt_tools.io.checkpoint` for writing it to a file.

        Returns:
            ``{"components": {name: state}, "filters": [state],
            "schedule": state}``.
        """
        return {
            "components": {c.name: c.state_dict() for c in self.components},
            "filters": [f.state_dict() for f in self.filters],
            "schedule": self.schedule.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> "Twin":
        """Put back what :meth:`state_dict` saved.

        Components are matched by name and filters by position.  Both sets
        are checked before anything is loaded, so a twin built differently
        is refused rather than half restored.

        Args:
            state: As :meth:`state_dict` returned it.

        Returns:
            Self for method chaining.

        Raises:
            KeyError: If the components or filters are not the ones saved.
        """
        components = {c.name: c for c in self.components}
        saved = state["components"]
        check_state_keys(self, saved, components)
        filters = list(state["filters"])
        if len(filters) != len(self.filters):
            raise KeyError(
                f"the saved state has {len(filters)} filters but this twin "
                f"has {len(self.filters)}"
            )
        for name, component in components.items():
            component.load_state_dict(saved[name])
        for filter_, filter_state in zip(self.filters, filters):
            filter_.load_state_dict(filter_state)
        self.schedule.load_state_dict(state["schedule"])
        return self

    def clear(self) -> "Twin":
        """Remove all components and initial data.

        Returns:
            Self for method chaining.
        """
        self.components.clear()
        self.initial_data.clear()
        self.filters.clear()
        return self

    def print_graph(self, inputs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        """Print an ASCII representation of the component graph."""
        from dt_tools.core.visualize import print_graph

        return print_graph(self, inputs, **kwargs)

    def plot_graph(self, inputs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        """Plot the component graph using networkx and matplotlib.

        Returns the matplotlib Figure.
        """
        from dt_tools.core.visualize import plot_graph

        return plot_graph(self, inputs, **kwargs)

    def __len__(self) -> int:
        """Return the number of components."""
        return len(self.components)

    def __repr__(self) -> str:
        """Return a string representation of the twin."""
        comp_names = [c.name for c in self.components]
        return f"Twin(components={comp_names!r}, initial_keys={set(self.initial_data.keys())!r})"
