"""DependencyResolver: resolves component execution order from dependencies.

The resolver performs topological sorting of components based on their
requires/provides declarations. It detects and reports:
- Missing keys: keys required but not provided by any component
- Collisions: keys provided by multiple components
- Cycles: circular dependencies between components
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dt_tools.core.component import Component


class ResolutionError(Exception):
    """Base exception for dependency resolution errors."""

    pass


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
class CycleError(ResolutionError):
    """Raised when a circular dependency is detected.

    Attributes:
        cycle: List of component names involved in the cycle.
    """

    cycle: list[str]

    def __str__(self) -> str:
        if self.cycle:
            cycle_str = " -> ".join(self.cycle + [self.cycle[0]])
            return f"Circular dependency detected: {cycle_str}"
        return "Circular dependency detected among components"


@dataclass
class DependencyResolver:
    """Resolves component execution order based on requires/provides.

    The resolver uses topological sorting (Kahn's algorithm) to determine
    a deterministic execution order. Components with no dependencies are
    sorted by name for determinism.

    Attributes:
        initial_keys: Keys available in the context before any component runs.

    Example:
        >>> resolver = DependencyResolver(initial_keys={"input"})
        >>> order = resolver.resolve([comp_a, comp_b, comp_c])
        >>> for comp in order:
        ...     comp.execute(ctx)
    """

    initial_keys: set[str] = field(default_factory=set)

    def resolve(self, components: list[Component]) -> list[Component]:
        """Resolve the execution order of components.

        Args:
            components: List of components to order.

        Returns:
            List of components in valid execution order.

        Raises:
            CollisionError: If multiple components provide the same key.
            MissingKeysError: If required keys are not provided.
            CycleError: If circular dependencies exist.
        """
        if not components:
            return []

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

        # Build dependency graph: comp_name -> set of comp_names it depends on
        dependencies: dict[str, set[str]] = {}
        for comp in components:
            deps = set()
            for key in comp.requires:
                if key in key_provider:
                    deps.add(key_provider[key])
                # Keys in initial_keys don't create dependencies
            dependencies[comp.name] = deps

        # Topological sort using Kahn's algorithm
        return self._topological_sort(comp_by_name, dependencies)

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

    def _topological_sort(
        self,
        comp_by_name: dict[str, Component],
        dependencies: dict[str, set[str]],
    ) -> list[Component]:
        """Perform topological sort using Kahn's algorithm.

        Args:
            comp_by_name: Mapping from name to component.
            dependencies: Mapping from component name to its dependencies.

        Returns:
            List of components in topological order.

        Raises:
            CycleError: If a cycle is detected.
        """
        # Calculate in-degrees
        in_degree: dict[str, int] = {name: 0 for name in comp_by_name}
        for name, deps in dependencies.items():
            in_degree[name] = len(deps)

        # Build reverse graph for detecting cycles
        dependents: dict[str, set[str]] = {name: set() for name in comp_by_name}
        for name, deps in dependencies.items():
            for dep in deps:
                if dep in dependents:
                    dependents[dep].add(name)

        # Start with nodes that have no dependencies
        # Sort by name for deterministic order
        ready: list[str] = sorted(
            [name for name, deg in in_degree.items() if deg == 0]
        )

        result: list[Component] = []
        processed: set[str] = set()

        while ready:
            # Pop the first (alphabetically) ready component
            current = ready.pop(0)
            result.append(comp_by_name[current])
            processed.add(current)

            # Update in-degrees of dependents
            newly_ready: list[str] = []
            for dependent in dependents[current]:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    newly_ready.append(dependent)

            # Sort newly ready components by name for determinism
            ready.extend(sorted(newly_ready))
            ready.sort()

        # Check for cycles
        if len(result) < len(comp_by_name):
            cycle = self._find_cycle(dependencies, processed)
            raise CycleError(cycle=cycle)

        return result

    def _find_cycle(
        self, dependencies: dict[str, set[str]], processed: set[str]
    ) -> list[str]:
        """Find a cycle in the dependency graph.

        Args:
            dependencies: The dependency graph.
            processed: Set of already processed components.

        Returns:
            List of component names in the cycle, or empty list if not found.
        """
        # Find unprocessed nodes (those involved in cycles)
        unprocessed = set(dependencies.keys()) - processed

        if not unprocessed:
            return []

        # DFS to find a cycle
        visiting: set[str] = set()
        path: list[str] = []

        def dfs(node: str) -> list[str] | None:
            if node in visiting:
                # Found cycle, extract it
                cycle_start = path.index(node)
                return path[cycle_start:]

            if node not in unprocessed:
                return None

            visiting.add(node)
            path.append(node)

            for dep in sorted(dependencies.get(node, set())):
                if dep in unprocessed:
                    result = dfs(dep)
                    if result is not None:
                        return result

            path.pop()
            visiting.remove(node)
            return None

        # Try to find a cycle starting from each unprocessed node
        for start in sorted(unprocessed):
            visiting.clear()
            path.clear()
            cycle = dfs(start)
            if cycle:
                return cycle

        # Fallback: return sorted list of unprocessed nodes
        return sorted(unprocessed)
