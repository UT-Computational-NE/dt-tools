"""Twin: the digital twin runner that orchestrates component execution.

The Twin class manages a collection of components, resolves their execution
order based on dependencies, and runs them in sequence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import DependencyResolver


@dataclass
class Twin:
    """Digital twin runner that orchestrates component execution.

    The Twin manages components, resolves execution order, and runs
    components in sequence while passing data through a shared context.

    Attributes:
        components: List of components to execute.
        initial_data: Initial data to populate the context before execution.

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
        3. Executes each component in order
        4. Returns the final context

        Args:
            inputs: Optional additional inputs to merge with initial_data.
                   These take precedence over initial_data for duplicate keys.

        Returns:
            The context after all components have executed.

        Raises:
            ResolutionError: If dependency resolution fails (missing keys,
                           collisions, or cycles).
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
        for component in execution_order:
            component.execute(ctx)

        return ctx

    def validate(self, inputs: dict[str, Any] | None = None) -> list[Component]:
        """Validate the component graph without executing.

        Args:
            inputs: Optional inputs to consider as initial keys.

        Returns:
            The resolved execution order.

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

    def __len__(self) -> int:
        """Return the number of components."""
        return len(self.components)

    def __repr__(self) -> str:
        """Return a string representation of the twin."""
        comp_names = [c.name for c in self.components]
        return f"Twin(components={comp_names!r}, initial_keys={set(self.initial_data.keys())!r})"
