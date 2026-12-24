"""Solving backwards: what input puts an output on target.

The forward question a twin answers is "given these rod positions, what is
*k*".  The operational one is the reverse, and comes up in more places than
rods -- the buckling that makes a configuration critical, the flow that holds
a clad temperature.  So nothing here mentions rods: a :class:`ControlSearch`
turns one *knob* it writes until one *gauge*, read back from the model,
reaches a target.

Trial evaluations are safe because
:meth:`~dt_tools.core.twin.Twin.run` does not advance component state and
``execute`` must be repeatable, so the searched model can share component
instances with the outer twin.

Two-phase like any stateful component: ``execute`` publishes the committed
knob position, ``finalize_step`` re-solves once per step.  That keeps the
search out of the loop beside it, at one step of lag -- right for a
controller, whose move answers what it last saw.

``same_step=True`` solves in ``execute`` instead, against the step's own
context, and ``finalize_step`` only commits that answer.  That is the other
question a search answers -- where *would* the knob have had to be, this
step -- and it costs the search its place outside the plan: it requires
what the gauge reads, so the resolver orders it after them, and a search
whose gauge reads its own knob's consequences joins a coupled group.

A target the knob cannot reach is a normal state -- rods fully withdrawn and
still subcritical -- so the knob holds at that bound and a flag says so,
rather than the midpoint the production code returned.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from dt_tools.components.parameters import ParameterLike, as_parameter
from dt_tools.core.component import Component

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dt_tools.core.twin import Twin

__all__ = [
    "ControlSearch",
    "SearchDidNotConvergeError",
    "TargetUnreachableError",
    "solve_scalar",
]


class SearchDidNotConvergeError(RuntimeError):
    """Raised when a bracketed search runs out of iterations.

    Usually means the gauge is noisy: something in the model has a looser
    convergence tolerance than the search, so the bracket cannot close.

    Attributes:
        iterations: Evaluations performed.
        bracket: The interval it was reduced to.
        tolerance: The width it needed to reach.
    """

    def __init__(
        self, iterations: int, bracket: tuple[float, float], tolerance: float
    ) -> None:
        self.iterations = iterations
        self.bracket = bracket
        self.tolerance = tolerance
        width = abs(bracket[1] - bracket[0])
        super().__init__(
            f"the search narrowed to [{bracket[0]:.6g}, {bracket[1]:.6g}] "
            f"-- width {width:.3g} against a tolerance of {tolerance:.3g} -- "
            f"in {iterations} evaluations and stopped. A bracketing method "
            f"that cannot close usually means the gauge is noisy: check that "
            f"the model's own convergence is tighter than this tolerance."
        )


class TargetUnreachableError(RuntimeError):
    """Raised when the target lies outside what the knob can achieve.

    Only when the search is strict; by default the knob saturates at the
    bound instead.

    Attributes:
        target: The value asked for.
        bounds: The knob's limits.
        achieved: What the gauge reads at each bound.
    """

    def __init__(
        self,
        target: float,
        bounds: tuple[float, float],
        achieved: tuple[float, float],
    ) -> None:
        self.target = target
        self.bounds = bounds
        self.achieved = achieved
        super().__init__(
            f"target {target:.6g} is outside what the knob can reach: over "
            f"[{bounds[0]:.6g}, {bounds[1]:.6g}] the gauge spans "
            f"[{achieved[0]:.6g}, {achieved[1]:.6g}]. Widen the bounds, or "
            f"drop strict= to let the knob saturate at the bound and report "
            f"it."
        )


#: Consecutive iterations the bracket may fail to halve before bisecting.
#: Measured: two keeps ordinary gauges at 13-29 evaluations while bounding a
#: flat triple root at 62, inside the default budget.  Four is faster on
#: ordinary gauges but lets the pathological case exceed 100.
_STALL_PATIENCE = 2


def solve_scalar(  # pylint: disable=too-many-arguments
    func: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    tolerance: float = 1e-9,
    max_iterations: int = 100,
    f_lower: float | None = None,
    f_upper: float | None = None,
) -> tuple[float, int]:
    """Find where *func* crosses zero between *lower* and *upper*.

    The Illinois variant of false position -- interpolates towards the root,
    never leaves the bracket -- with a bisection forced when the bracket
    stalls.  Not simply bisection because an evaluation may mean converging a
    whole model.

    Args:
        func: The function to zero.  Must be continuous, and must have
            opposite signs at the two ends.
        lower: One end of the bracket.
        upper: The other end.
        tolerance: Stop once the bracket is narrower than this.
        max_iterations: Give up after this many iterations.  Each costs one
            evaluation, so the total is this plus the two endpoints.
        f_lower: *func* at *lower*, if the caller already has it.
        f_upper: *func* at *upper*, if the caller already has it.

    Returns:
        ``(root, evaluations)`` -- evaluations made *here*, so a caller that
        supplied both endpoints is not charged for them twice.

    Raises:
        ValueError: If the bracket is empty or the signs do not differ.
        SearchDidNotConvergeError: If the bracket will not close.
    """
    if lower == upper:
        raise ValueError(f"the bracket is empty: both ends are {lower}")
    if lower < upper:
        low, high, f_low, f_high = lower, upper, f_lower, f_upper
    else:
        low, high, f_low, f_high = upper, lower, f_upper, f_lower
    calls = 0
    if f_low is None:
        f_low = func(low)
        calls += 1
    if f_high is None:
        f_high = func(high)
        calls += 1
    if f_low == 0.0:
        return low, calls
    if f_high == 0.0:
        return high, calls
    if f_low * f_high > 0.0:
        raise ValueError(
            f"the bracket does not contain a sign change: f({low:.6g}) = "
            f"{f_low:.6g} and f({high:.6g}) = {f_high:.6g}"
        )

    # (left, f_left) and (right, f_right) always straddle the root.
    left, f_left, right, f_right = low, f_low, high, f_high
    stalls = 0
    for _ in range(max_iterations):
        width = abs(right - left)
        if f_right == f_left or stalls >= _STALL_PATIENCE:
            trial = 0.5 * (left + right)
        else:
            trial = right - f_right * (right - left) / (f_right - f_left)
            if not min(left, right) < trial < max(left, right):
                trial = 0.5 * (left + right)
        f_trial = func(trial)
        calls += 1
        if f_trial == 0.0 or width < tolerance:
            return trial, calls
        if f_trial * f_right < 0.0:
            left, f_left = right, f_right
        else:
            # Illinois: shrink the retained end's value so the next
            # interpolation is not dragged towards it forever.
            f_left *= 0.5
        right, f_right = trial, f_trial
        # A bisection always halves the bracket, so this zeroes the count
        # after one -- which is why the branches above need no reset.
        stalls = stalls + 1 if abs(right - left) > 0.5 * width else 0

    raise SearchDidNotConvergeError(
        calls, (min(left, right), max(left, right)), tolerance
    )


# Seventeen attributes: a knob, a gauge, a target, bounds, four numerical
# controls and the committed state. Each is one distinct piece of
# configuration, and grouping them would be arbitrary.
class ControlSearch(Component):  # pylint: disable=too-many-instance-attributes
    """Turns a knob until a gauge reads a target.

    The gauge comes from a *model* -- a :class:`~dt_tools.core.twin.Twin`
    run at each trial position -- or from an *evaluate* callable, for a
    relationship cheap enough not to need one.

    Example:
        The rod position that makes a core critical, where ``core`` is a twin
        holding whatever computes ``k_eff``::

            ControlSearch(
                "critical_position",
                knob_key="rod_position",
                gauge_key="k_eff",
                target=1.0,
                bounds=(0.0, 960.0),
                model=core,
            )

    Args:
        name: Component name.
        knob_key: Context key the search writes -- the input it solves for.
        target: What the gauge should read.  May depend on the state, so a
            target can follow a demand signal.
        bounds: ``(lower, upper)`` limits on the knob.
        gauge_key: Key read out of *model*.  Required with *model*.
        model: A twin evaluated at each trial position.  May share
            component instances with the outer twin.
        evaluate: ``f(knob_value, state) -> gauge`` for the model-free case.
        depends_on: Keys read while solving.  Inferred from *model* -- the
            keys it needs but does not itself provide -- and required with
            *evaluate*, since a callable's reads cannot be inspected.
        initial: Knob position published before the first solve.  Defaults to
            the midpoint of *bounds*.
        tolerance: Knob-space width the search closes to.
        max_iterations: Solver iterations before giving up.
        warm_start: Fraction of the bound range to try around the previous
            solution first, falling back to the full range.  Saves about
            16%; None disables it.
        strict: Raise :class:`TargetUnreachableError` instead of saturating.
        saturation_key: Publish whether the knob is against a bound.  A
            saturated knob means the target is not being met.
        same_step: Solve in ``execute`` against the step's own state, with
            no lag, rather than at finalize for the next step.  The search
            then requires what the gauge and target read.

    Raises:
        ValueError: If neither or both of *model* and *evaluate* are given,
            if *gauge_key* is missing for a model, if *depends_on* is missing
            for a callable, if the bounds are degenerate, or if *initial* is
            outside them.
    """

    state_attrs = ("_knob", "_saturated", "_evaluations", "_solved", "_pending")
    configuration_attrs = (
        "knob_key", "target", "bounds", "gauge_key", "model", "evaluate",
        "tolerance", "max_iterations", "warm_start", "strict",
        "saturation_key", "same_step",
    )

    def __init__(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        name: str,
        *,
        knob_key: str,
        target: ParameterLike,
        bounds: tuple[float, float],
        gauge_key: str | None = None,
        model: "Twin | None" = None,
        evaluate: Callable[[float, Mapping[str, Any]], float] | None = None,
        depends_on: Iterable[str] | None = None,
        initial: float | None = None,
        tolerance: float = 1e-9,
        max_iterations: int = 100,
        warm_start: float | None = 0.05,
        strict: bool = False,
        saturation_key: str | None = None,
        same_step: bool = False,
    ) -> None:
        if (model is None) == (evaluate is None):
            raise ValueError(
                "give exactly one of model= (a Twin to evaluate) or "
                "evaluate= (a callable); they are the two ways of getting a "
                "gauge and there is no sensible combination of both"
            )
        if model is not None and gauge_key is None:
            raise ValueError(
                "gauge_key= names the key to read out of the model, so it is "
                "required with model="
            )
        if evaluate is not None and depends_on is None:
            raise ValueError(
                "depends_on= is required with evaluate=: a callable's context "
                "reads cannot be inspected, and an undeclared key is never "
                "checked by the resolver"
            )
        lower, upper = (float(bounds[0]), float(bounds[1]))
        if lower >= upper:
            raise ValueError(
                f"bounds must be (lower, upper) with lower < upper, got "
                f"{bounds}"
            )
        if tolerance <= 0.0:
            raise ValueError(f"tolerance must be > 0, got {tolerance}")
        if max_iterations < 1:
            raise ValueError(
                f"max_iterations must be >= 1, got {max_iterations}"
            )
        if warm_start is not None and not 0.0 < warm_start <= 1.0:
            raise ValueError(
                f"warm_start is a fraction of the bound range, so it must be "
                f"in (0, 1]; got {warm_start}. Pass None to disable it."
            )
        start = 0.5 * (lower + upper) if initial is None else float(initial)
        if not lower <= start <= upper:
            raise ValueError(
                f"initial {start} is outside the bounds {(lower, upper)}. "
                "Give an initial within the bounds, or widen them. When "
                "loading a checkpoint, initial is where the knob was saved: "
                "widen the bounds to include it, or call solve_now() to move "
                "the knob inside them, before saving."
            )

        self._name = str(name)
        self.knob_key = knob_key
        self.gauge_key = gauge_key
        self.target = as_parameter(target)
        self.bounds = (lower, upper)
        self.model = model
        self.evaluate = evaluate
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.warm_start = warm_start
        self.strict = bool(strict)
        self.saturation_key = saturation_key
        self.same_step = bool(same_step)
        # Stored, not resolved: a model built up with chained add() calls
        # after this component is constructed must still be described
        # correctly, so the inference runs on access.
        self._declared = None if depends_on is None else frozenset(depends_on)
        self._knob = start
        self._saturated = False
        self._evaluations = 0
        self._solved = False
        # The solve execute made this step, committed at finalize.  None
        # until one is made, and cleared by the commit.
        self._pending: tuple[float, bool, int] | None = None

    def checkpoint_args(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The configuration as it is now, starting from the committed knob.

        Written as *initial*, whatever the search was built with, so the
        rebuild checks the knob against the bounds as they are now.  The
        loaded state sets the knob anyway.  A subclass with its own
        constructor is rebuilt from its own arguments.

        Returns:
            ``(args, kwargs)`` for ``type(self)(*args, **kwargs)``.
        """
        args, kwargs = super().checkpoint_args()
        # Only this constructor is known to take initial, so a subclass
        # with its own is left as the base class leaves it.
        if type(self).__init__ is ControlSearch.__init__:
            kwargs = {**kwargs, "initial": self._knob}
        return args, kwargs

    def state_dict(self) -> dict[str, Any]:
        """The committed solve, and the model twin's state if there is one.

        The model is only ever run, never stepped, but its components can
        have been given a state by hand before it was passed in.
        """
        state = super().state_dict()
        if self.model is not None:
            state["model"] = self.model.state_dict()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Put back the committed solve, and the model's state."""
        own = dict(state)
        model = own.pop("model", None)
        super().load_state_dict(own)
        if self.model is not None:
            self.model.load_state_dict(model or {})

    def _model_reads(self) -> frozenset[str]:
        """Keys the model needs from outside itself.

        Everything its components require, less what they provide among
        themselves, less the knob.  Declaring them lets the resolver check
        them before the run rather than inside a trial evaluation.
        """
        assert self.model is not None  # guarded in __init__
        needs: set[str] = set()
        provided: set[str] = set()
        for component in self.model.components:
            needs |= set(component.requires) | set(component.finalizes_from)
            provided |= set(component.provides)
        return frozenset(needs - provided - {self.knob_key})

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """Nothing, since the solve happens at finalize and that keeps the
        search out of the loop beside it -- unless it solves in the same
        step, when it needs what the gauge and target read."""
        return self._reads() if self.same_step else set()

    @property
    def provides(self) -> set[str]:
        """The knob, and the saturation flag if asked for."""
        keys = {self.knob_key}
        if self.saturation_key is not None:
            keys.add(self.saturation_key)
        return keys

    @property
    def finalizes_from(self) -> set[str]:
        """What the gauge and the target read, checked by the resolver.

        Inferred from the model on every access rather than cached, so
        components added to it after this one was constructed are still
        declared -- and still checked before the run rather than inside a
        trial evaluation.
        """
        return set() if self.same_step else self._reads()

    def _reads(self) -> set[str]:
        """What the gauge and the target read."""
        declared = (
            self._model_reads() if self._declared is None else self._declared
        )
        return set(declared) | set(self.target.depends_on)

    def execute(self, ctx: Any) -> None:
        """Publish the knob position.  Repeatable by construction.

        The committed one, or with *same_step* one solved against *ctx*
        now.  That solve reads only *ctx* and the committed state, so a
        repeated sweep over the same context gives the same answer.
        """
        if self.same_step:
            self._pending = self._search(ctx)
            knob, saturated, _ = self._pending
        else:
            knob, saturated = self._knob, self._saturated
        ctx[self.knob_key] = knob
        if self.saturation_key is not None:
            ctx[self.saturation_key] = saturated

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Re-solve for the knob, once per step -- or with *same_step*,
        commit the solve ``execute`` already made.

        Raises:
            TargetUnreachableError: If strict and the target is out of range.
            SearchDidNotConvergeError: If the bracket will not close.
        """
        if self.same_step and self._pending is not None:
            outcome, self._pending = self._pending, None
        else:
            outcome = self._search(ctx)
        self._knob, self._saturated, self._evaluations = outcome
        self._solved = True

    # -- Solving ------------------------------------------------------

    def _gauge(self, knob: float, state: Mapping[str, Any]) -> float:
        """Read the gauge at a trial knob position.

        Args:
            knob: The trial position.
            state: The surrounding state.

        Returns:
            The gauge value.

        Raises:
            KeyError: If the model does not produce *gauge_key*.
        """
        if self.evaluate is not None:
            return float(self.evaluate(knob, state))
        assert self.model is not None and self.gauge_key is not None
        # run(), not step(): trial evaluations must not advance any state.
        result = self.model.run({**dict(state), self.knob_key: knob})
        if self.gauge_key not in result:
            raise KeyError(
                f"{self._name}: the model produced "
                f"{sorted(result.keys())} and not {self.gauge_key!r}"
            )
        return float(result[self.gauge_key])

    def _search(
        self, state: Mapping[str, Any]
    ) -> tuple[float, bool, int]:
        """Solve for the knob against the current state.

        Returns:
            ``(knob, saturated, evaluations)``.

        Raises:
            TargetUnreachableError: If strict and the target is out of range.
            SearchDidNotConvergeError: If the bracket will not close.
        """
        target = float(self.target(state))
        lower, upper = self.bounds

        def residual(knob: float) -> float:
            return self._gauge(knob, state) - target

        warm, wasted = self._warm_solve(residual)
        if warm is not None:
            return warm

        at_lower, at_upper = residual(lower), residual(upper)
        probes = wasted + 2
        if at_lower == 0.0:
            return lower, False, probes
        if at_upper == 0.0:
            return upper, False, probes
        if at_lower * at_upper > 0.0:
            if self.strict:
                raise TargetUnreachableError(
                    target,
                    self.bounds,
                    (at_lower + target, at_upper + target),
                )
            # Saturate at whichever bound comes closest to the target.
            nearer = lower if abs(at_lower) < abs(at_upper) else upper
            return nearer, True, probes

        root, calls = solve_scalar(
            residual,
            lower,
            upper,
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
            f_lower=at_lower,
            f_upper=at_upper,
        )
        return root, False, probes + calls

    def _warm_solve(
        self, residual: Callable[[float], float]
    ) -> tuple[tuple[float, bool, int] | None, int]:
        """Try a narrow bracket around the previous solution.

        Args:
            residual: Gauge minus target.

        Returns:
            ``(outcome, spent)``.  *outcome* is ``(knob, saturated,
            evaluations)``, or None to fall back to the full range; *spent*
            is what this attempt cost either way, so a miss is still charged
            for.
        """
        if self.warm_start is None or not self._solved or self._saturated:
            return None, 0
        lower, upper = self.bounds
        span = self.warm_start * (upper - lower)
        # near < far always: the knob is inside the bounds -- initial is
        # validated, a solve returns a bracketed root, and a saturated solve
        # returns a bound -- and the span is positive.
        near, far = max(lower, self._knob - span), min(upper, self._knob + span)
        at_near, at_far = residual(near), residual(far)
        if at_near == 0.0:
            return (near, False, 2), 2
        if at_far == 0.0:
            return (far, False, 2), 2
        if at_near * at_far > 0.0:
            return None, 2
        root, calls = solve_scalar(
            residual,
            near,
            far,
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
            f_lower=at_near,
            f_upper=at_far,
        )
        return (root, False, 2 + calls), 2 + calls

    # -- State --------------------------------------------------------

    @property
    def knob(self) -> float:
        """The committed knob position."""
        return self._knob

    @property
    def saturated(self) -> bool:
        """Whether the knob is held against a bound."""
        return self._saturated

    @property
    def evaluations(self) -> int:
        """Gauge evaluations used by the last solve."""
        return self._evaluations

    def solve_now(self, state: Mapping[str, Any] | None = None) -> float:
        """Solve immediately and commit, without stepping the twin.

        For seeding a model at a consistent starting position, since
        ``execute`` publishes the initial guess until the first
        ``finalize_step``.

        Args:
            state: State to solve against.

        Returns:
            The knob position found.

        Raises:
            TargetUnreachableError: If strict and the target is out of range.
            SearchDidNotConvergeError: If the bracket will not close.
        """
        self._knob, self._saturated, self._evaluations = self._search(
            state or {}
        )
        self._solved = True
        return self._knob

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        gauge = self.gauge_key if self.gauge_key is not None else "callable"
        lag = ", same_step" if self.same_step else ""
        return (
            f"ControlSearch(name={self._name!r}, {self.knob_key!r} -> "
            f"{gauge!r}, knob={self._knob:.6g}{lag})"
        )
