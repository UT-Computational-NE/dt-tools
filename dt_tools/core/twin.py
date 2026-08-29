"""Twin: the digital twin runner that orchestrates component execution.

The Twin class manages a collection of components, resolves their execution
order based on dependencies, and runs them in sequence.  When the dependency
graph contains cycles (coupled components), the runner iterates the coupled
group using a Gauss-Seidel scheme until convergence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import (
    ConvergenceError,
    CoupledGroup,
    DependencyResolver,
    ExecutionStep,
)


def _compute_residual(old: dict[str, Any], new: dict[str, Any]) -> float:
    """Compute the L2 norm of the change in feedback keys.

    For numeric values the residual is ``sqrt(sum((new - old)**2))``.
    Non-numeric values use 0 if equal, 1 otherwise.
    """
    total = 0.0
    for key in old:
        o, n = old[key], new[key]
        try:
            diff = float(n) - float(o)
            total += diff * diff
        except (TypeError, ValueError):
            total += 0.0 if o == n else 1.0
    return math.sqrt(total)


@dataclass
class Twin:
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
        tolerance: Convergence tolerance for coupled groups.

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
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        """Validate the convergence settings.

        Raises:
            ValueError: If *max_iterations* < 1 or *tolerance* <= 0.
        """
        if self.max_iterations < 1:
            raise ValueError(
                f"max_iterations must be >= 1, got {self.max_iterations}"
            )
        if self.tolerance <= 0:
            raise ValueError(f"tolerance must be > 0, got {self.tolerance}")

    def add(self, component: Component) -> "Twin":
        """Add a component to the twin.

        Args:
            component: The component to add.

        Returns:
            Self for method chaining.
        """
        self.components.append(component)
        return self

    def add_all(self, components: list[Component]) -> "Twin":
        """Add multiple components to the twin.

        Args:
            components: List of components to add.

        Returns:
            Self for method chaining.
        """
        self.components.extend(components)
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
        ctx = Context()
        ctx.update(self.initial_data)
        if inputs:
            ctx.update(inputs)

        # Resolve execution order
        resolver = DependencyResolver(initial_keys=ctx.keys())
        execution_order = resolver.resolve(self.components)

        # Execute components in order
        for step in execution_order:
            if isinstance(step, CoupledGroup):
                self._iterate_coupled_group(step, ctx)
            else:
                step.execute(ctx)

        return ctx

    def _iterate_coupled_group(
        self, group: CoupledGroup, ctx: Context
    ) -> None:
        """Iterate a coupled group until convergence (Gauss-Seidel).

        Each iteration executes every component in the group sequentially,
        using the latest context values (Gauss-Seidel).  After each full
        sweep the residual of the feedback keys is checked.

        Raises:
            ConvergenceError: If convergence is not achieved within
                *max_iterations*.
        """
        residual = math.inf  # guard: __post_init__ keeps the loop non-empty
        for _iteration in range(1, self.max_iterations + 1):
            # Snapshot feedback-key values before the sweep
            old_values = {key: ctx[key] for key in group.feedback_keys}

            # Execute every component in internal order
            for component in group.components:
                component.execute(ctx)

            # Snapshot feedback-key values after the sweep
            new_values = {key: ctx[key] for key in group.feedback_keys}

            residual = _compute_residual(old_values, new_values)
            if residual < self.tolerance:
                return

        raise ConvergenceError(
            group_names=group.names,
            iterations=self.max_iterations,
            residual=residual,
        )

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
        initial_keys = set(self.initial_data.keys())
        if inputs:
            initial_keys |= set(inputs.keys())

        resolver = DependencyResolver(initial_keys=initial_keys)
        return resolver.resolve(self.components)

    def clear(self) -> "Twin":
        """Remove all components and initial data.

        Returns:
            Self for method chaining.
        """
        self.components.clear()
        self.initial_data.clear()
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
