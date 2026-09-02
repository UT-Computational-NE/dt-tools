"""Context: a shared state container for component data exchange.

The Context acts as a key-value store where components can read required
data and write provided data during execution.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Context:
    """Shared state container for component data exchange.

    Components read their required inputs from the context and write
    their provided outputs to the context during execution.

    Attributes:
        data: Internal dictionary storing all key-value pairs.

    Example:
        >>> ctx = Context()
        >>> ctx["temperature"] = 300.0
        >>> ctx["temperature"]
        300.0
    """

    data: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Get a value from the context.

        Args:
            key: The key to retrieve.

        Returns:
            The value associated with the key.

        Raises:
            KeyError: If the key is not found.
        """
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Set a value in the context.

        Args:
            key: The key to set.
            value: The value to store.
        """
        self.data[key] = value

    def __contains__(self, key: str) -> bool:
        """Check if a key exists in the context.

        Args:
            key: The key to check.

        Returns:
            True if the key exists, False otherwise.
        """
        return key in self.data

    def __delitem__(self, key: str) -> None:
        """Delete a key from the context.

        Args:
            key: The key to delete.

        Raises:
            KeyError: If the key is not found.
        """
        del self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value with an optional default.

        Args:
            key: The key to retrieve.
            default: The default value if key is not found.

        Returns:
            The value associated with the key, or the default.
        """
        return self.data.get(key, default)

    def keys(self) -> set[str]:
        """Return all keys in the context.

        Returns:
            A set of all keys currently in the context.
        """
        return set(self.data.keys())

    def update(self, other: dict[str, Any]) -> None:
        """Update the context with multiple key-value pairs.

        Args:
            other: A dictionary of key-value pairs to add.
        """
        self.data.update(other)

    def clear(self) -> None:
        """Clear all data from the context."""
        self.data.clear()

    def __repr__(self) -> str:
        """Return a string representation of the context."""
        return f"Context({self.data!r})"

    def __iter__(self) -> Iterator[str]:
        """Iterate the keys, as a mapping does.

        Without this, ``set(ctx)`` and ``dict(ctx)`` fall through to the old
        sequence protocol and index the context with 0, 1, 2..., failing with
        a bewildering ``KeyError: 0``.

        Yields:
            Each key currently in the context.
        """
        return iter(self.data)

    def __len__(self) -> int:
        """Return the number of items in the context."""
        return len(self.data)
