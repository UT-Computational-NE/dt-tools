"""How often a component runs.

A twin marches at one timestep, but its physics does not.  The reactor ROM
this library was written against runs kinetics at 20 Hz, fuel temperature at
2 Hz, xenon every six minutes and a critical-position search every hour --
because that is what each of them is worth, not because anything forces it.
Running xenon at 20 Hz would burn 7,200 solves for a quantity that has not
measurably moved.

A :class:`Rate` says when a component is due:

    twin.add(kinetics)                                     # every step
    twin.add(thermal, interval=0.5, dt_key="dt_thermal")
    twin.add(xenon, interval=360.0, dt_key="dt_xenon")
    twin.add(time_to_activity, every=20)

``interval`` is model seconds, which is what the physics means -- xenon
wants six minutes of burn, not one hundred and twenty steps, and a source
that derives ``dt`` from timestamps makes those two different things.
``every`` counts steps, for the things that genuinely do: the last one
above is a forecast that integrates forward to a target, iterating
thousands of times to answer a question nobody asks fifty times a second.

The timestep a slow component sees
----------------------------------

A component that runs every 360 s must integrate 360 s, not the twin's 0.05.
``dt_key`` is where the twin publishes its *elapsed* time, and every
time-integrating component in this library already takes one -- so the
component is built with ``dt_key="dt_xenon"`` and reads its own timestep
like any other input.  Nothing rewrites the shared ``dt`` behind anyone's
back, and the effective timestep is in the context, where a reporter
archives it and a reader can check it.

What this is, and is not
------------------------

It is **operator splitting**: a component that is not due has its outputs
held at what it last published, and everything else advances against them.
That is an approximation, and its error grows with the interval.  It can
destabilise a loop that is stable when tightly coupled.  An interval is a
statement about the physics, not a performance knob.

One consequence is worth stating on its own: a held key inside a coupled
group does not change during the step, so it converges trivially and **the
residual test cannot see the splitting error**.  The group will report
converged whatever interval it was given.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dt_tools.core.component import Component

__all__ = ["Ran", "Rate", "Schedule"]


@dataclass(frozen=True)
class Ran:
    """When a component last ran, and when it was due to.

    Two clocks, because a cadence in steps and one in model time measure
    the same thing differently, and a third number because *due* and *ran*
    are not the same: a step lands where it lands, and an interval that is
    not a multiple of the timestep is always served a little late.

    Args:
        step: The step it ran on, counting from one.
        clock: Model time at the end of that step.
        deadline: The model time it was due at, which the next deadline is
            measured from.  Keeping that rather than *clock* is what stops
            the lateness of one period becoming the lateness of every one
            after it.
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

        Both cadences measure from the last time it ran, not from an
        absolute grid: "every four steps" means four steps since the last
        one, the way "every 0.5 seconds" means half a second since the
        last one.  A grid would make the first gap a short one.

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

        The next deadline is one interval on from the last *deadline*, not
        from when the run actually happened.  A timestep that does not
        divide the interval means every run is a little late; measuring the
        next one from the last deadline gives the periods back on average,
        where measuring from the run would make a 1.0 s interval on a 0.3 s
        step into a 1.2 s one, forever.

        Missed periods are dropped rather than caught up: a component that
        has fallen more than a whole interval behind -- because the
        timestep grew, or because it is on an interval shorter than one
        step -- starts again from now rather than firing repeatedly to
        settle a debt it cannot pay.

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


#: Fraction of an interval a component may be early.  A twin stepping at
#: 0.05 s against a 0.5 s interval accumulates float error, and being one
#: step late every tenth interval is a worse answer than being 1e-9 early.
_SLACK = 1e-9


class Schedule:
    """Which components are due, and what they missed while they waited.

    Holds everything a twin needs to know across steps to run components
    at different cadences: the rates themselves, model time, and the last
    values a rate-limited component published.  A twin owns one.

    Empty by default, and an empty schedule changes nothing: a twin whose
    components have no rates takes the path it always took.
    """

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
        if dt_key is not None and dt_key not in (
            set(component.requires) | set(component.finalizes_from)
        ):
            raise ValueError(
                f"{component.name} does not read {dt_key!r}, so publishing "
                "its elapsed time there would do nothing. Build it with "
                f"dt_key={dt_key!r} too, or drop the argument and let it "
                "read the twin's dt"
            )
        self.rates[component.name] = rate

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
        step_dt = ctx.get("dt")
        if step_dt is None:
            if any(rate.interval is not None for rate in self.rates.values()):
                raise KeyError(
                    "a component runs on an interval, so the twin needs a "
                    "'dt' to accumulate model time from. Supply one, or use "
                    "every= to count steps instead"
                )
            step_dt = 0.0
        self.steps += 1
        self.clock += float(step_dt)
        return float(step_dt)

    def due(
        self, components: Iterable[Component], ctx: Any, elapsed: float
    ) -> set[str]:
        """Which components run this step, publishing their timesteps.

        A component's ``dt_key`` gets the time since it last ran, which for
        one on an interval is not the twin's ``dt``.  Published whether or
        not it is due: the plan is resolved over every component, and a key
        that came and went would make the graph valid only on the steps
        that happened to need it.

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

    def seed(self, ctx: Any) -> None:
        """Put the held values into a fresh context.

        The context is rebuilt every step, so a component that does not run
        would leave its keys missing rather than unchanged.

        Args:
            ctx: The context being seeded.
        """
        ctx.update(self._held)

    def hold(
        self, components: Iterable[Component], ctx: Any, due: set[str]
    ) -> None:
        """Remember what the rate-limited components published.

        Args:
            components: The twin's components.
            ctx: The context at the end of the step.
            due: Names of the components that ran.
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
                if key in ctx:
                    self._held[key] = ctx[key]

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
