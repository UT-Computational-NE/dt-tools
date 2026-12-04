"""How often a component runs.

    twin.add(kinetics)                                  # every step
    twin.add(xenon, interval=360.0, dt_key="dt_xenon")  # model seconds
    twin.add(forecast, every=20)                        # steps

``dt_key`` is where the twin publishes the time since that component last
ran, which is what it must integrate over rather than the twin's ``dt``.

A component that is not due keeps the values it last published.  That is
operator splitting: the error grows with the interval, and a held key
inside a coupled group cannot move, so the residual test does not see it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from dt_tools.core.checkpoint import Checkpointable

if TYPE_CHECKING:
    from dt_tools.core.component import Component

__all__ = ["Ran", "Rate", "Schedule"]

#: The twin's own timestep, which no component may take as its own.
STEP_KEY = "dt"

#: Fraction of an interval a component may be early, against float error.
_SLACK = 1e-9


@dataclass(frozen=True)
class Ran:
    """When a component last ran, and when it was due to.

    Args:
        step: The step it ran on, counting from one.
        clock: Model time at the end of that step.
        deadline: The model time it was due at.  The next deadline is
            measured from this, not from *clock*, so one late period does
            not make every period after it late.
    """

    step: int
    clock: float
    deadline: float


@dataclass(frozen=True)
class Rate:
    """When a component is due, and where its timestep is published.

    Args:
        every: Run on every *n*-th step.
        interval: Run when this many seconds of model time have passed.
        dt_key: Context key for the time since this component last ran.
            Omit it for a component that does not integrate.

    Raises:
        ValueError: If both or neither of *every* and *interval* are given,
            or if either is not positive.
    """

    every: int | None = None
    interval: float | None = None
    dt_key: str | None = None

    def __post_init__(self) -> None:
        """Check that exactly one cadence is given, and that it is positive."""
        if (self.every is None) == (self.interval is None):
            raise ValueError(
                "give either every= (steps) or interval= (seconds of model "
                f"time), not {'both' if self.every is not None else 'neither'}"
            )
        if self.every is not None and self.every < 1:
            raise ValueError(f"every must be >= 1, got {self.every}")
        if self.interval is not None and self.interval <= 0.0:
            raise ValueError(f"interval must be > 0, got {self.interval}")

    def due(self, step: int, clock: float, last: "Ran | None") -> bool:
        """Whether a component on this rate should run.

        Both cadences measure from the last one: "every four steps" means
        four steps since the last, as "every 0.5 s" means half a second
        since the last.

        Args:
            step: The step about to be taken, counting from one.
            clock: Model time at the *end* of that step.
            last: When it last ran, or None if it never has.

        Returns:
            True if it is due.  Always true the first time: there is
            nothing held to stand in for it, and no elapsed time to
            integrate over.
        """
        if last is None:
            return True
        if self.every is not None:
            return step - last.step >= self.every
        return clock >= last.deadline + self.interval - _SLACK * self.interval

    def ran(self, step: int, clock: float, last: "Ran | None") -> Ran:
        """The record to keep after a run.

        The next deadline is one interval on from the last *deadline*.  A
        run can only land on a step boundary, so measuring from when it
        happened would make a 1.0 s interval on a 0.3 s step into a 1.2 s
        one, forever.

        More than a whole interval behind, the missed periods are dropped
        rather than caught up.

        Args:
            step: The step it ran on.
            clock: Model time at the end of that step.
            last: The previous record, or None for the first run.

        Returns:
            The new record.
        """
        if last is None or self.interval is None:
            return Ran(step, clock, clock)
        deadline = last.deadline + self.interval
        if clock - deadline >= self.interval:
            deadline = clock
        return Ran(step, clock, deadline)

    def __str__(self) -> str:
        """Return a short description, for a plan listing."""
        if self.every is not None:
            return f"every {self.every} steps"
        return f"every {self.interval:g} s"





class Schedule(Checkpointable):
    """The rates, model time, and what a component last published.

    A twin owns one.  Empty by default, and an empty schedule changes
    nothing.
    """

    state_attrs = ("rates", "clock", "steps", "_last_ran", "_held")

    def __init__(self) -> None:
        self.rates: dict[str, Rate] = {}
        self.clock = 0.0
        self.steps = 0
        self._last_ran: dict[str, Ran] = {}
        self._held: dict[str, Any] = {}

    def __bool__(self) -> bool:
        """Whether anything is on a rate."""
        return bool(self.rates)

    def add(
        self,
        component: Component,
        every: int | None,
        interval: float | None,
        dt_key: str | None,
    ) -> None:
        """Put a component on a cadence.

        Args:
            component: The component.
            every: Run on every *n*-th step.
            interval: Run when this much model time has passed.
            dt_key: Where to publish its elapsed time.

        Raises:
            ValueError: If the cadence is malformed, or if *dt_key* names a
                key the component does not read -- which would look like it
                worked while the component kept using the twin's ``dt``.
        """
        rate = Rate(every=every, interval=interval, dt_key=dt_key)
        if dt_key is not None:
            self._check_dt_key(component, dt_key)
        self.rates[component.name] = rate

    def _check_dt_key(self, component: Component, dt_key: str) -> None:
        """Check that a component's elapsed time has somewhere of its own.

        Args:
            component: The component being scheduled.
            dt_key: Where its elapsed time would go.

        Raises:
            ValueError: If the component does not read the key, if the key
                is the twin's own timestep, or if another component is
                already using it.
        """
        if dt_key not in (
            set(component.requires) | set(component.finalizes_from)
        ):
            raise ValueError(
                f"{component.name} does not read {dt_key!r}, so publishing "
                "its elapsed time there would do nothing. Build it with "
                f"dt_key={dt_key!r} too, or drop the argument and let it "
                "read the twin's dt"
            )
        if dt_key == STEP_KEY:
            raise ValueError(
                f"{component.name} cannot take its elapsed time in "
                f"{STEP_KEY!r}: that is the twin's own timestep, and "
                "overwriting it would hand this component's interval to "
                "every other component in the model. Give it a key of its "
                f"own, such as 'dt_{component.name}'"
            )
        owner = next(
            (
                name
                for name, rate in self.rates.items()
                if rate.dt_key == dt_key
            ),
            None,
        )
        if owner is not None:
            raise ValueError(
                f"{owner} already publishes its elapsed time to {dt_key!r}. "
                "Two components on different cadences would overwrite each "
                f"other there, and {component.name} would integrate "
                f"{owner}'s timestep"
            )

    def tick(self, ctx: Any) -> float:
        """Move model time on by this step's dt.

        Args:
            ctx: The seeded context, which is where ``dt`` arrives.

        Returns:
            The step's dt.

        Raises:
            KeyError: If a component runs on an interval and nothing
                supplies a ``dt`` to measure it against.
        """
        step_dt = ctx.get(STEP_KEY)
        if step_dt is None:
            if any(rate.interval is not None for rate in self.rates.values()):
                raise KeyError(
                    "a component runs on an interval, so the twin needs a "
                    f"{STEP_KEY!r} to accumulate model time from. Supply "
                    "one, or use every= to count steps instead"
                )
            step_dt = 0.0
        self.steps += 1
        self.clock += float(step_dt)
        return float(step_dt)

    def due(
        self, components: Iterable[Component], ctx: Any, elapsed: float
    ) -> set[str]:
        """Which components run this step, publishing their timesteps.

        ``dt_key`` gets the time since that component last ran, published
        whether or not it is due: the plan is resolved over every
        component, so a key that came and went would make the graph valid
        only on some steps.

        Args:
            components: The twin's components.
            ctx: The seeded context, written to.
            elapsed: This step's dt.

        Returns:
            The names of the components that are due.
        """
        running: set[str] = set()
        for component in components:
            rate = self.rates.get(component.name)
            if rate is None:
                running.add(component.name)
                continue
            last = self._last_ran.get(component.name)
            if rate.dt_key is not None:
                ctx[rate.dt_key] = (
                    elapsed if last is None else self.clock - last.clock
                )
            if rate.due(self.steps, self.clock, last):
                running.add(component.name)
        return running

    def seed(self, ctx: Any, without: Collection[str]) -> None:
        """Put the held values into a fresh context.

        The context is rebuilt every step, so a component that does not run
        would otherwise leave its keys missing rather than unchanged.

        Args:
            ctx: The context being seeded.
            without: Held keys to leave out.
        """
        ctx.update(
            {key: value for key, value in self._held.items()
             if key not in without}
        )

    def hold(
        self,
        components: Iterable[Component],
        ctx: Any,
        due: set[str],
        diagnostics: Mapping[str, Iterable[str]],
    ) -> None:
        """Remember what the rate-limited components published.

        With each key, the diagnostics of any filter on it.  A filter runs
        only where its key is produced, so on a step that holds the key it
        publishes nothing.  What it published on the last run is what goes
        with the held value: asking it again would report the state its
        commit has since moved on to.

        What the step ended without is forgotten, so a diagnostic left out
        beside a caller's value stays out while that value is the one held.

        Args:
            components: The twin's components.
            ctx: The context at the end of the step.
            due: Names of the components that ran.
            diagnostics: Each filtered key's diagnostic keys.
        """
        for component in components:
            rate = self.rates.get(component.name)
            if rate is None:
                continue
            if component.name in due:
                self._last_ran[component.name] = rate.ran(
                    self.steps, self.clock, self._last_ran.get(component.name)
                )
            for key in component.provides:
                for held in (key, *diagnostics.get(key, ())):
                    if held in ctx:
                        self._held[held] = ctx[held]
                    else:
                        self._held.pop(held, None)

    def stale_keys(
        self, components: Iterable[Component], due: set[str]
    ) -> set[str]:
        """Keys held rather than produced this step.

        Args:
            components: The twin's components.
            due: Names of the components that ran.

        Returns:
            The keys nothing recomputed.
        """
        return {
            key
            for component in components
            if component.name not in due
            for key in component.provides
        }
