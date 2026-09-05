"""Sweeping a coupled group: sequential Gauss-Seidel, or parallel Jacobi.

A coupled group is iterated to a fixed point.  How each sweep visits its
components is a choice, and the two are not interchangeable:

**Gauss-Seidel** runs them in the resolver's internal order, each reading
what the one before it just wrote.  It usually converges in fewer sweeps,
and it is sequential by construction -- the order *is* the algorithm.

**Jacobi** runs them all against the same frozen snapshot and applies every
write at the end of the sweep.  Each component's reads no longer depend on
its neighbours having finished, so a sweep is embarrassingly parallel.  The
price is convergence: with the same model Jacobi generally needs more sweeps
than Gauss-Seidel, and there are models where Gauss-Seidel converges and
Jacobi does not.  It pays when the components are individually expensive --
a trained model's ``predict``, a thermal solve -- and not otherwise.

The fixed point is the same either way.  It is defined by the components,
not by the order they are visited in, so a converged answer does not depend
on this choice; only the path to it, and whether the path arrives.

Threads, not processes: the work worth parallelising here (numpy, a trained
model) releases the GIL, and a process pool would have to serialise the whole
context every sweep.

Which means the components have to be worth a thread.  Two 700x700 linear
solves in a cycle, measured:

=====================  ========  =====================================
Gauss-Seidel              138 ms
Jacobi, one thread        279 ms  twice the sweeps, as expected
Jacobi, two threads       140 ms  the sweeps back in parallel
=====================  ========  =====================================

Parallelism buys back what Jacobi's extra sweeps cost, and with two
components that is all it buys; the win grows with the number of components
in the group.

**Pin your library threads.**  The same case with numpy left to thread its
own solves runs the two-thread sweep at 409 ms -- three times *slower* than
one thread -- because two components each spawning a full BLAS pool
oversubscribe every core.  ``OMP_NUM_THREADS=1`` is the fix when the
components are already array-heavy, and the same applies to a trained model
that threads internally: LightGBM, which is what a POD flux model is made of,
has its own pool and its own ``num_threads``.

**One model, one component.**  Two components sharing a trained strategy
means two threads inside one ``predict`` at once, and neither ``ml_tools``
nor ``xs_tools`` documents that as safe -- ``xs_tools``' own activity manager
takes a lock around its state, which is the tell.  Predicting two things from
one model is a job for one component that returns both, or for two copies.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from concurrent.futures import Executor
from typing import Any

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.filters import Filter

#: Sequential, each component reading the last one's writes.
GAUSS_SEIDEL = "gauss-seidel"
#: Every component reads the same snapshot; writes land after the sweep.
JACOBI = "jacobi"
#: What ``Twin.sweep`` accepts.
SWEEPS = (GAUSS_SEIDEL, JACOBI)


class _Scratch:
    """One component's private view of a frozen context.

    Reads fall through to the snapshot, writes are recorded rather than
    shared.  That is what makes a Jacobi sweep safe to run in threads: no
    two components touch the same object, and nothing another component
    writes during the sweep can be observed.

    Implements the part of :class:`~dt_tools.core.context.Context` a
    component can reach -- item access, ``in``, ``get``, ``keys``,
    ``update``, ``data`` -- so ``execute`` cannot tell the difference.
    Anything missing would work under Gauss-Seidel and fail here, in a
    worker thread, a long way from its cause.
    """

    __slots__ = ("_base", "writes")

    def __init__(self, base: Mapping[str, Any]) -> None:
        self._base = base
        self.writes: dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        """Read a value, preferring this component's own writes."""
        if key in self.writes:
            return self.writes[key]
        return self._base[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Record a write, without publishing it to the other components."""
        self.writes[key] = value

    def __contains__(self, key: str) -> bool:
        """Whether the key is readable."""
        return key in self.writes or key in self._base

    def get(self, key: str, default: Any = None) -> Any:
        """Read a value with a default."""
        return self[key] if key in self else default

    def keys(self) -> set[str]:
        """Every readable key."""
        return set(self._base) | set(self.writes)

    def update(self, other: Mapping[str, Any]) -> None:
        """Record several writes at once."""
        self.writes.update(other)

    @property
    def data(self) -> dict[str, Any]:
        """What this component can see, as a plain dict.

        A copy: writing to it would not reach the context, and a component
        reaching for ``ctx.data`` to mutate it is outside the contract
        under either sweep.
        """
        return {**self._base, **self.writes}

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"_Scratch(wrote={sorted(self.writes)!r})"


def gauss_seidel_sweep(
    components: Iterable[Component],
    ctx: Context,
    conditioners: Mapping[str, list[Filter]] | None = None,
) -> None:
    """Run one sweep in order, each component reading the last one's writes.

    Args:
        components: The group's components, in internal order.
        ctx: The shared context, written in place.
        conditioners: Filters to apply, by the name of the component that
            writes the key.
    """
    for component in components:
        component.execute(ctx)
        if conditioners:
            for conditioner in conditioners.get(component.name, ()):
                conditioner.apply_to(ctx)


def jacobi_sweep(
    components: Iterable[Component],
    ctx: Context,
    conditioners: Mapping[str, list[Filter]] | None = None,
    executor: Executor | None = None,
) -> None:
    """Run one sweep against a frozen snapshot, applying writes at the end.

    Deterministic whatever the workers do: results are merged in the group's
    own order, and the resolver has already ruled out two components
    providing the same key.

    A filter is applied to its producer's writes before they are merged,
    which is the same place a Gauss-Seidel sweep applies it -- immediately
    after the component that wrote the key, before anything else reads it.

    Args:
        components: The group's components, in internal order.
        ctx: The shared context, written once at the end of the sweep.
        conditioners: Filters to apply, by the name of the component that
            writes the key.
        executor: Where to run the components.  ``None`` runs them in this
            thread, which is still a Jacobi sweep -- the reads are what
            makes it one, not the concurrency.

    Raises:
        Exception: Whatever a component raised, from the first that did.
    """
    components = list(components)
    base = dict(ctx.data)

    def run(component: Component) -> dict[str, Any]:
        """Execute one component against the snapshot, in isolation."""
        scratch = _Scratch(base)
        component.execute(scratch)
        if conditioners:
            for conditioner in conditioners.get(component.name, ()):
                conditioner.apply_to(scratch)
        return scratch.writes

    if executor is None or len(components) < 2:
        produced = [run(component) for component in components]
    else:
        # map re-raises the first failure when the results are consumed,
        # which is what the list() here does, inside the caller's pool.
        produced = list(executor.map(run, components))

    for writes in produced:
        ctx.update(writes)
