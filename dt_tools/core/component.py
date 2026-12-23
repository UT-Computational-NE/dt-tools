"""Component: the base contract for plug-and-play components.

Components declare what keys they require from the context and what keys
they provide to the context. The dependency resolver uses this information
to determine execution order.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from dt_tools.core.checkpoint import Checkpointable

if TYPE_CHECKING:
    from dt_tools.core.context import Context


class Component(Checkpointable, ABC):
    """Abstract base class for all digital twin components.

    Subclasses must implement:
        - requires: class attribute or property returning set of required keys
        - provides: class attribute or property returning set of provided keys
        - name: class attribute or property returning the component name
        - execute: method that runs the component logic

    Subclasses that carry state between time steps may also supply:
        - finalizes_from: keys read by finalize_step
        - finalize_step: advances that state once per step
        - state_attrs: the attributes finalize_step advances, so a
          checkpoint saves them (see :mod:`dt_tools.core.checkpoint`)

    ``execute`` is called repeatedly while a coupled group iterates, so it
    must be free of side effects: reading the context and writing its
    provided keys, nothing more.  Anything that advances in time belongs in
    ``finalize_step``, which runs exactly once per step.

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

    @property
    def finalizes_from(self) -> set[str]:
        """Return the context keys read by :meth:`finalize_step`.

        These keys create *no* dependency edge.  ``finalize_step`` runs
        after the whole plan has converged, so the values are already
        available and cannot constrain the execution order -- which is
        exactly how a component consumes a quantity it also, indirectly,
        helps produce without forming a cycle.

        The resolver still checks that every key here is produced during
        the step or supplied as an initial value, so an unsatisfiable
        finalize read fails loudly rather than silently reading a stale
        value.

        Returns:
            A set of string keys.  Empty unless overridden.
        """
        return set()

    @abstractmethod
    def execute(self, ctx: Context) -> None:
        """Execute the component logic.

        This method should read required keys from the context,
        perform its computation, and write provided keys to the context.

        It may be called many times within a single step while a coupled
        group iterates, so it must be repeatable: it must not mutate the
        component's own state.  Use :meth:`finalize_step` for that.

        Args:
            ctx: The shared context for reading inputs and writing outputs.
        """
        ...

    # ctx is unused in the default no-op, but names the interface subclasses
    # override against.
    def finalize_step(self, ctx: Mapping[str, Any]) -> None:  # pylint: disable=unused-argument
        """Advance internal state at the end of a converged step.

        Called once per :meth:`~dt_tools.core.twin.Twin.step`, after the
        entire plan has run and every coupled group has converged.  This is
        the only place a component may change its own state.

        Components are finalized in an unspecified order.  That is safe
        because *ctx* is read-only here: with no writes, no component can
        observe another's finalization, so the order cannot matter.

        Keeping state here rather than in the context means a component can
        retain as much history as its own scheme needs -- a multi-step
        integrator's past values, or its order and step-size record --
        without any of it becoming a public key.

        Args:
            ctx: Read-only view of the converged context.  Writing to it
                raises TypeError.

        Returns:
            None.  The default implementation does nothing.
        """
        return None

    def state_dict(self) -> dict[str, Any]:
        """The state: what the component evolves as the twin steps, copied.

        Warns if the component advances itself in ``finalize_step`` but
        declares nothing to save: a restart would then begin it from the
        state it was built in, without saying so.

        Returns:
            One entry per :attr:`state_attrs`.
        """
        if (
            not self.state_attrs
            and type(self).finalize_step is not Component.finalize_step
        ):
            warnings.warn(
                f"{self.name}: {type(self).__name__} overrides finalize_step "
                "but declares no state_attrs, so a checkpoint saves none of "
                "its state and a restart begins it as constructed",
                stacklevel=2,
            )
        return super().state_dict()

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, "
            f"requires={self.requires!r}, "
            f"provides={self.provides!r})"
        )
