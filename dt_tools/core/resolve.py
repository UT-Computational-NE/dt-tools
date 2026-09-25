"""DependencyResolver: resolves component execution order from dependencies.

The resolver performs topological sorting of components based on their
requires/provides declarations.  When the dependency graph contains
cycles (coupled components), it identifies strongly connected components
(SCCs) using Tarjan's algorithm and wraps them in ``CoupledGroup``
objects that the runner iterates until convergence.

It detects and reports:
- Missing keys: keys required but not provided by any component
- Collisions: keys provided by multiple components
- Missing initial guesses: feedback keys in coupled groups without values
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias, Union

if TYPE_CHECKING:
    from dt_tools.core.component import Component


class ResolutionError(Exception):
    """Base exception for dependency resolution errors."""


@dataclass
class MissingKeysError(ResolutionError):
    """Raised when required keys are not provided by any component.

    Attributes:
        missing: Mapping from missing key to list of component names needing it.
    """

    missing: dict[str, list[str]]

    def __str__(self) -> str:
        lines = ["Missing keys detected:"]
        for key, components in sorted(self.missing.items()):
            comp_list = ", ".join(sorted(components))
            lines.append(f"  - Key '{key}' required by: {comp_list}")
        return "\n".join(lines)


@dataclass
class MissingFinalizeKeysError(ResolutionError):
    """Raised when a finalize_step reads a key the step never produces.

    Unlike a missing *required* key this cannot be caught by ordering --
    finalize_step runs after everything else -- so the only question is
    whether the key exists at all by then.

    Attributes:
        missing: Mapping from missing key to the component names whose
            finalize_step declares it.
    """

    missing: dict[str, list[str]]

    def __str__(self) -> str:
        lines = ["Keys read by finalize_step that nothing provides:"]
        for key, components in sorted(self.missing.items()):
            comp_list = ", ".join(sorted(components))
            lines.append(
                f"  - Key '{key}' is in finalizes_from of: {comp_list}"
            )
        lines.append(
            "  Provide it from a component, or supply it as an initial value."
        )
        return "\n".join(lines)


@dataclass
class CollisionError(ResolutionError):
    """Raised when multiple components provide the same key.

    Attributes:
        collisions: Mapping from colliding key to list of component names.
    """

    collisions: dict[str, list[str]]

    def __str__(self) -> str:
        lines = ["Key collisions detected:"]
        for key, components in sorted(self.collisions.items()):
            comp_list = ", ".join(sorted(components))
            lines.append(f"  - Key '{key}' provided by: {comp_list}")
        return "\n".join(lines)


@dataclass
class MissingInitialGuessError(ResolutionError):
    """Raised when feedback keys in a coupled group lack initial values.

    Attributes:
        missing: Mapping from missing key to the coupled group component names.
        group_keys: Mapping from missing key to every context key the coupled
            group exchanges internally.  Used to make the message actionable,
            since which back-edge becomes the feedback key is an internal
            detail of the resolver.
    """

    missing: dict[str, list[str]]
    group_keys: dict[str, set[str]] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = ["Missing initial guesses for coupled feedback keys:"]
        for key, components in sorted(self.missing.items()):
            comp_list = ", ".join(sorted(components))
            lines.append(
                f"  - Key '{key}' is a feedback key in coupled group: [{comp_list}]"
            )
            exchanged = self.group_keys.get(key)
            if exchanged:
                key_list = ", ".join(sorted(exchanged))
                lines.append(
                    f"    Seed ctx['{key}'] before running; the group "
                    f"internally exchanges {{{key_list}}}."
                )
        return "\n".join(lines)


@dataclass
class ConvergenceError(Exception):
    """Raised when a coupled group does not converge within max iterations.

    ``residual`` is the *normalised* convergence error: each feedback key's
    change is divided by the change allowed for it, ``atol + rtol * |value|``,
    and the group has converged once the worst key scores below 1.0.

    Attributes:
        group_names: Component names in the coupled group.
        iterations: Number of iterations performed.
        residual: Final normalised error (converged when < 1.0).
        worst_key: The feedback key furthest from convergence.
        worst_delta: That key's change on the final sweep.
        worst_value: That key's magnitude on the final sweep.
        atol: Absolute tolerance in force.
        rtol: Relative tolerance in force.
        progress: What the residual history says about the rate.  See
            :class:`~dt_tools.core.converge.Progress`.
    """

    group_names: list[str]
    iterations: int
    residual: float
    worst_key: str | None = None
    worst_delta: float | None = None
    worst_value: float | None = None
    atol: float | None = None
    rtol: float | None = None
    progress: Any = None

    #: How the headline reads.  A subclass says what happened instead.
    outcome = "did not converge after"

    def __str__(self) -> str:
        names = ", ".join(self.group_names)
        lines = [
            f"Coupled group [{names}] {self.outcome} "
            f"{self.iterations} iterations "
            f"(normalised error {self.residual:.3e}, need < 1)"
        ]
        if self.worst_key is not None:
            lines.append(
                f"  worst key '{self.worst_key}': "
                f"|change| = {self.worst_delta:.3e}, "
                f"|value| = {self.worst_value:.3e}"
            )
            if self.atol is not None and self.rtol is not None:
                allowed = self.atol + self.rtol * abs(self.worst_value or 0.0)
                lines.append(
                    f"  atol={self.atol:.3e} rtol={self.rtol:.3e} "
                    f"allows |change| <= {allowed:.3e}"
                )
        if self.progress is not None:
            summary = self.progress.summary()
            if summary:
                lines.append(summary)
        return "\n".join(lines)


@dataclass
class DivergenceError(ConvergenceError):
    """Raised when a coupled group's residual grows sweep after sweep.

    A separate failure from running out of iterations, and a separate fix:
    more iterations will not help something that is getting worse.  Caught
    by ``except ConvergenceError`` like any other, since it is one.
    """

    outcome = "diverged after"


@dataclass
class NonFiniteError(ConvergenceError):
    """Raised when a coupled group produces a NaN or an infinity.

    More sweeps cannot fix it, and the convergence test cannot judge it:
    a non-finite value compares false against everything, so leaving it to
    the iteration would report the group converged or not depending on the
    order its keys happen to be visited in.  Caught by
    ``except ConvergenceError`` like any other, since it is one.
    """

    outcome = "produced a non-finite value after"


# ---------------------------------------------------------------------------
# CoupledGroup
# ---------------------------------------------------------------------------


@dataclass
class CoupledGroup:
    """A group of mutually-dependent components that must be iterated.

    The components are stored in an internal Gauss-Seidel execution order.
    ``feedback_keys`` are the context keys on the back-edges of the cycle
    that require initial guesses.

    Attributes:
        components: Components in internal execution order.
        feedback_keys: Keys on back-edges requiring initial guesses.
    """

    components: list[Component]
    feedback_keys: set[str]

    @property
    def names(self) -> list[str]:
        """Component names, in the group's internal execution order.

        Returns:
            The names, ordered as the Gauss-Seidel sweep will run them.
        """
        return [c.name for c in self.components]

    @property
    def internal_keys(self) -> set[str]:
        """Every key the group both provides and consumes.

        A superset of :attr:`feedback_keys`, and what convergence is tested
        on.  The back edges alone are not enough under either sweep:

        Under Jacobi every read is one sweep behind, so a back-edge key can
        sit perfectly still while the group is still moving.

        Under Gauss-Seidel a component does read what the one before it
        just wrote -- but only *through the coupling*.  Where that coupling
        is weak, a back-edge key converges while another exchanged key is
        still far from its own fixed point, and watching only the back
        edges calls that converged.  Measured on a cycle of a fast
        large-scale key and a slow small-scale one joined by coefficients
        of 1e-9: the back edge settles after 17 sweeps with the other key
        84% wrong, where watching both takes 1376 and lands at 1e-6.

        Returns:
            The keys exchanged inside the group.
        """
        provided = {key for c in self.components for key in c.provides}
        required = {key for c in self.components for key in c.requires}
        return (provided & required) | set(self.feedback_keys)

    def __repr__(self) -> str:
        return (
            f"CoupledGroup(names={self.names!r}, "
            f"feedback_keys={self.feedback_keys!r})"
        )


# ---------------------------------------------------------------------------
# Type alias for the execution plan
# ---------------------------------------------------------------------------

ExecutionStep: TypeAlias = Union["Component", "CoupledGroup"]


# ---------------------------------------------------------------------------
# DependencyResolver
# ---------------------------------------------------------------------------


@dataclass
class DependencyResolver:
    """Resolves component execution order based on requires/provides.

    The resolver uses Tarjan's algorithm to detect strongly connected
    components (cycles).  A single-node SCC is a regular component unless
    it has a self-edge (a component requiring a key it also provides),
    which is a one-node cycle; that and every multi-node SCC becomes a
    ``CoupledGroup``.  The condensed DAG is then topologically sorted via
    Kahn's algorithm.

    Feedback keys and initial guesses:
        For a coupled group, the resolver breaks the cycle at whichever
        back-edge its depth-first traversal reaches last, and the keys on
        that edge become the group's ``feedback_keys`` -- the keys needing
        an initial guess in the context.  Which edge that is depends on the
        alphabetical order of component names, not on the order components
        were added, so it is stable and reproducible but *not* generally
        predictable from the model alone.  Seeding a different key of the
        same cycle will not satisfy the check; ``MissingInitialGuessError``
        names the key to seed and lists every key the group exchanges.

    Attributes:
        initial_keys: Keys available in the context before any component runs.

    Example:
        >>> resolver = DependencyResolver(initial_keys={"input"})
        >>> order = resolver.resolve([comp_a, comp_b, comp_c])
        >>> for step in order:
        ...     if isinstance(step, CoupledGroup):
        ...         ...  # iterate until convergence
        ...     else:
        ...         step.execute(ctx)
    """

    initial_keys: set[str] = field(default_factory=set)

    def resolve(
        self, components: list[Component]
    ) -> list[ExecutionStep]:
        """Resolve the execution order of components.

        Returns a list of ``Component`` or ``CoupledGroup`` steps.
        Coupled groups must be iterated by the runner.

        Args:
            components: List of components to order.

        Returns:
            Execution plan (list of Component | CoupledGroup).

        Raises:
            ResolutionError: If two components share a name.
            CollisionError: If multiple components provide the same key.
            MissingKeysError: If required keys are not provided.
            MissingFinalizeKeysError: If a key in finalizes_from is never
                produced during the step nor supplied as an initial value.
            MissingInitialGuessError: If feedback keys lack initial values.
        """
        if not components:
            return []

        self._check_names(components)

        # Build name -> component mapping
        comp_by_name: dict[str, Component] = {c.name: c for c in components}

        # Check for collisions: multiple components providing same key
        self._check_collisions(components)

        # Build key -> provider mapping
        key_provider: dict[str, str] = {}
        for comp in components:
            for key in comp.provides:
                key_provider[key] = comp.name

        # Check for missing keys
        self._check_missing_keys(components, key_provider)

        # Check finalize-time reads.  These deliberately create no edges
        # below, so this is the only place they are validated.
        self._check_finalize_keys(components, key_provider)

        # Build dependency graph: comp_name -> set of comp_names it depends on
        dependencies: dict[str, set[str]] = {}
        for comp in components:
            deps = set()
            for key in comp.requires:
                if key in key_provider:
                    # An edge is added whenever the key has a provider, even if
                    # the key is also in initial_keys.  This is deliberate: it
                    # is what closes the loop for coupled components, letting
                    # _find_sccs detect the cycle.  An initial value is an
                    # *initial guess* for such a key, not a substitute for the
                    # dependency.  Do not "simplify" this by skipping keys in
                    # initial_keys -- that would defeat all cycle detection.
                    deps.add(key_provider[key])
            # comp.finalizes_from is deliberately absent here: those keys are
            # read after the plan has run, so they cannot constrain order.
            dependencies[comp.name] = deps

        # Detect SCCs via Tarjan's algorithm
        sccs = self._find_sccs(dependencies)

        # Build execution steps: single-node SCCs → Component,
        # multi-node SCCs → CoupledGroup
        scc_steps: list[ExecutionStep] = []
        scc_id: dict[str, int] = {}  # comp_name → index into scc_steps

        for scc in sccs:
            idx = len(scc_steps)
            for name in scc:
                scc_id[name] = idx

            # A single-node SCC is a plain component *unless* it has a
            # self-edge -- a component that requires a key it also provides is
            # a genuine one-node cycle and must be iterated to convergence.
            self_coupled = len(scc) == 1 and scc[0] in dependencies[scc[0]]

            if len(scc) == 1 and not self_coupled:
                scc_steps.append(comp_by_name[scc[0]])
            else:
                group = self._build_coupled_group(
                    scc, comp_by_name, dependencies
                )
                scc_steps.append(group)

        # Build condensed DAG between steps and topological-sort it
        condensed_deps: dict[int, set[int]] = {
            i: set() for i in range(len(scc_steps))
        }
        for name, deps in dependencies.items():
            for dep in deps:
                src = scc_id[dep]
                dst = scc_id[name]
                if src != dst:
                    condensed_deps[dst].add(src)

        order = self._topological_sort_indices(condensed_deps)
        result = [scc_steps[i] for i in order]

        # Validate feedback keys have initial guesses
        self._check_initial_guesses(result)

        return result

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _check_names(self, components: list[Component]) -> None:
        """Check that no two components share a name.

        Everything below is keyed by name, so a duplicate would drop a
        component from the plan while its keys still had a provider.

        Args:
            components: List of components to check.

        Raises:
            ResolutionError: If any name is used twice.
        """
        seen: set[str] = set()
        duplicates: set[str] = set()
        for comp in components:
            if comp.name in seen:
                duplicates.add(comp.name)
            seen.add(comp.name)

        if duplicates:
            names = ", ".join(f"'{name}'" for name in sorted(duplicates))
            raise ResolutionError(
                f"Duplicate component names: {names}. Names identify "
                "components here, so two of them answering to one name "
                "would leave the first out of the plan with its keys still "
                "appearing to have a provider."
            )

    def _check_collisions(self, components: list[Component]) -> None:
        """Check for keys provided by multiple components.

        Args:
            components: List of components to check.

        Raises:
            CollisionError: If collisions are detected.
        """
        key_providers: dict[str, list[str]] = {}
        for comp in components:
            for key in comp.provides:
                if key not in key_providers:
                    key_providers[key] = []
                key_providers[key].append(comp.name)

        collisions = {k: v for k, v in key_providers.items() if len(v) > 1}
        if collisions:
            raise CollisionError(collisions=collisions)

    def _check_missing_keys(
        self, components: list[Component], key_provider: dict[str, str]
    ) -> None:
        """Check for required keys not provided by any component.

        Args:
            components: List of components to check.
            key_provider: Mapping from key to provider component name.

        Raises:
            MissingKeysError: If missing keys are detected.
        """
        all_provided = set(key_provider.keys()) | self.initial_keys
        missing: dict[str, list[str]] = {}

        for comp in components:
            for key in comp.requires:
                if key not in all_provided:
                    if key not in missing:
                        missing[key] = []
                    missing[key].append(comp.name)

        if missing:
            raise MissingKeysError(missing=missing)

    def _check_finalize_keys(
        self, components: list[Component], key_provider: dict[str, str]
    ) -> None:
        """Check that every finalize_step read is satisfiable.

        ``finalizes_from`` creates no ordering constraint, so the only
        failure mode is a key that never exists at all.  Catching it here
        turns a silently stale read into a resolve-time error.

        Args:
            components: List of components to check.
            key_provider: Mapping from key to provider component name.

        Raises:
            MissingFinalizeKeysError: If any declared key is never produced.
        """
        available = set(key_provider.keys()) | self.initial_keys
        missing: dict[str, list[str]] = {}

        for comp in components:
            for key in comp.finalizes_from:
                if key not in available:
                    missing.setdefault(key, []).append(comp.name)

        if missing:
            raise MissingFinalizeKeysError(missing=missing)

    def _check_initial_guesses(
        self, steps: list[ExecutionStep]
    ) -> None:
        """Verify that every feedback key has an initial guess."""
        # Collect keys that will be available before each step executes.
        # A feedback key is satisfied if it is in initial_keys *or* was
        # provided by a preceding step.
        available = set(self.initial_keys)
        missing: dict[str, list[str]] = {}
        group_keys: dict[str, set[str]] = {}

        for step in steps:
            if isinstance(step, CoupledGroup):
                # Every key the group exchanges internally, for the error message
                exchanged: set[str] = set()
                for comp in step.components:
                    exchanged |= comp.provides
                for key in sorted(step.feedback_keys):
                    if key not in available:
                        missing[key] = [c.name for c in step.components]
                        group_keys[key] = exchanged
                # After the group runs, it provides all its component keys
                available |= exchanged
            else:
                available |= step.provides

        if missing:
            raise MissingInitialGuessError(missing=missing, group_keys=group_keys)

    # ------------------------------------------------------------------
    # SCC detection — Tarjan's algorithm
    # ------------------------------------------------------------------

    def _find_sccs(
        self, dependencies: dict[str, set[str]]
    ) -> list[list[str]]:
        """Find strongly connected components using Tarjan's algorithm.

        Returns SCCs in *reverse* topological order (dependencies before
        dependents) — each SCC is a list of component names.
        """
        index_counter = 0
        stack: list[str] = []
        on_stack: set[str] = set()
        index: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        sccs: list[list[str]] = []

        # Iterative rather than recursive: a deep dependency chain would
        # otherwise exhaust the interpreter stack (RecursionError at ~1.5k
        # components).  Each frame holds the node plus an iterator over its
        # not-yet-descended dependencies, so a frame can be resumed exactly
        # where the recursive call would have returned.
        for root in sorted(dependencies):
            if root in index:
                continue

            index[root] = lowlink[root] = index_counter
            index_counter += 1
            stack.append(root)
            on_stack.add(root)
            work: list[tuple[str, Iterator[str]]] = [
                (root, iter(sorted(dependencies.get(root, set()))))
            ]

            while work:
                node, children = work[-1]

                # Descend into the first unvisited dependency, if any.
                descended = False
                for dep in children:
                    if dep not in index:
                        index[dep] = lowlink[dep] = index_counter
                        index_counter += 1
                        stack.append(dep)
                        on_stack.add(dep)
                        work.append(
                            (dep, iter(sorted(dependencies.get(dep, set()))))
                        )
                        descended = True
                        break
                    if dep in on_stack:
                        lowlink[node] = min(lowlink[node], index[dep])
                if descended:
                    continue

                # Dependencies exhausted -- this is where the recursive call
                # would return.
                work.pop()

                if lowlink[node] == index[node]:
                    scc: list[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        scc.append(w)
                        if w == node:
                            break
                    sccs.append(sorted(scc))  # sort for determinism

                if work:
                    parent = work[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])

        return sccs

    # ------------------------------------------------------------------
    # Coupled-group construction
    # ------------------------------------------------------------------

    def _build_coupled_group(
        self,
        scc: list[str],
        comp_by_name: dict[str, Component],
        dependencies: dict[str, set[str]],
    ) -> CoupledGroup:
        """Build a CoupledGroup from a multi-node SCC.

        Determines internal Gauss-Seidel execution order by breaking
        back-edges and sorting the remainder, then identifies feedback
        keys (the keys on the broken edges).
        """
        scc_set = set(scc)

        # Internal dependency sub-graph (only edges within the SCC)
        internal_deps: dict[str, set[str]] = {
            name: dependencies[name] & scc_set for name in scc
        }

        # Break cycles: use DFS to find a valid ordering and identify
        # back-edges.  The feedback keys are those provided on back-edges.
        order, back_edges = self._break_cycles(internal_deps)

        # Feedback keys: for each back-edge (src→dst), the keys that
        # dst provides and src requires.
        feedback_keys: set[str] = set()
        for src, dst in back_edges:
            src_requires = comp_by_name[src].requires
            dst_provides = comp_by_name[dst].provides
            feedback_keys |= src_requires & dst_provides

        components = [comp_by_name[name] for name in order]
        return CoupledGroup(components=components, feedback_keys=feedback_keys)

    def _break_cycles(
        self, deps: dict[str, set[str]]
    ) -> tuple[list[str], set[tuple[str, str]]]:
        """Break cycles in a sub-graph via DFS ordering.

        Returns:
            order: A linear ordering of the nodes.
            back_edges: Set of (dependent, dependency) edges that were
                        broken to make the sub-graph acyclic.
        """
        visited: set[str] = set()
        order: list[str] = []

        # Iterative post-order DFS -- see _find_sccs for why this is not
        # recursive.  Produces the same ordering as the recursive form.
        for root in sorted(deps):
            if root in visited:
                continue
            visited.add(root)
            work: list[tuple[str, Iterator[str]]] = [
                (root, iter(sorted(deps.get(root, set()))))
            ]

            while work:
                node, children = work[-1]

                descended = False
                for dep in children:
                    if dep not in visited:
                        visited.add(dep)
                        work.append((dep, iter(sorted(deps.get(dep, set())))))
                        descended = True
                        break
                if descended:
                    continue

                work.pop()
                order.append(node)

        # order is reverse-post-order of DFS → a valid topological order
        # for the acyclic edges.
        position = {name: i for i, name in enumerate(order)}

        back_edges: set[tuple[str, str]] = set()
        for node, node_deps in deps.items():
            for dep in node_deps:
                if position[dep] >= position[node]:
                    # dep appears after node → this is a back-edge
                    back_edges.add((node, dep))

        return order, back_edges

    # ------------------------------------------------------------------
    # Topological sort of condensed DAG (by integer index)
    # ------------------------------------------------------------------

    def _topological_sort_indices(
        self, deps: dict[int, set[int]]
    ) -> list[int]:
        """Kahn's algorithm on integer-indexed nodes.

        Returns indices in topological order.
        """
        in_degree: dict[int, int] = {n: len(d) for n, d in deps.items()}
        dependents: dict[int, set[int]] = {n: set() for n in deps}
        for n, d in deps.items():
            for dep in d:
                dependents[dep].add(n)

        ready = sorted(n for n, deg in in_degree.items() if deg == 0)
        result: list[int] = []

        while ready:
            # Pop the first (alphabetically) ready component
            current = ready.pop(0)
            result.append(current)
            for dependent in sorted(dependents[current]):
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    ready.append(dependent)
            ready.sort()

        if len(result) != len(deps):
            # Unreachable: the condensed graph is a DAG by construction, since
            # every cycle has already been collapsed into a single SCC node.
            # Raise rather than return a partial plan -- silently dropping
            # components would corrupt results instead of failing.
            unprocessed = sorted(set(deps) - set(result))
            raise ResolutionError(
                "Internal error: condensed dependency graph is cyclic; "
                f"{len(unprocessed)} step(s) could not be ordered "
                f"(indices: {unprocessed})"
            )

        return result
