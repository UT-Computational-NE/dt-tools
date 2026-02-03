"""Component: the base contract for plug-and-play components.

Components declare what keys they require from the context and what keys
they provide to the context. The dependency resolver uses this information
to determine execution order.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dt_tools.core.context import Context


class Component(ABC):
    """Abstract base class for all digital twin components.

    Subclasses must implement:
        - requires: class attribute or property returning set of required keys
        - provides: class attribute or property returning set of provided keys
        - name: class attribute or property returning the component name
        - execute: method that runs the component logic

    Example:
        >>> class Adder(Component):
        ...     name = "adder"
        ...     requires = {"a", "b"}
        ...     provides = {"sum"}
        ...
        ...     def execute(self, ctx: Context) -> None:
        ...         ctx["sum"] = ctx["a"] + ctx["b"]
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique name of this component.

        Returns:
            A string identifier for this component.
        """
        ...

    @property
    @abstractmethod
    def requires(self) -> set[str]:
        """Return the set of context keys required by this component.

        Returns:
            A set of string keys that must be present in the context
            before this component can execute.
        """
        ...

    @property
    @abstractmethod
    def provides(self) -> set[str]:
        """Return the set of context keys provided by this component.

        Returns:
            A set of string keys that this component will add to the
            context after execution.
        """
        ...

    @abstractmethod
    def execute(self, ctx: Context) -> None:
        """Execute the component logic.

        This method should read required keys from the context,
        perform its computation, and write provided keys to the context.

        Args:
            ctx: The shared context for reading inputs and writing outputs.
        """
        ...

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, "
            f"requires={self.requires!r}, "
            f"provides={self.provides!r})"
        )
