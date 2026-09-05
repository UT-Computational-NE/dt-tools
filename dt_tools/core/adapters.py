"""Components that move values around, without a class for each.

Every twin accumulates small components that compute no physics: a unit
conversion, a key a trained model wants under another name, one knob driving
four model inputs.  Each is three lines of arithmetic wrapped in fifteen of
class, and the wiring is what is worth reading.

    twin.add(Derived("thermal_power", lambda ctx: 1.1e6 * ctx["power_fraction"],
                     requires={"power_fraction"}))
    twin.add(Rename({"bank_position": ("rod_TR", "rod_RR", "rod_S1")}))

Dependencies are declared rather than inferred.  A callable's reads cannot be
recovered from the outside, and understating them is the one way to defeat
the resolver: a key would be read at run time without ever having been
checked.  :class:`Rename` needs no declaration because its sources *are* its
mapping.

Standard library only, so these live in the core rather than beside the
physics.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from dt_tools.core.component import Component

__all__ = ["Derived", "Rename"]


def _names(value: Any, what: str) -> tuple[str, ...]:
    """Coerce a name or an iterable of names to an ordered tuple.

    Args:
        value: A single name, or names.
        what: For the error message.

    Returns:
        The names, in the order given.

    Raises:
        TypeError: If *value* is not a name or an iterable of them.
        ValueError: If it is empty, or repeats a name.
    """
    if isinstance(value, str):
        names: tuple[str, ...] = (value,)
    else:
        try:
            names = tuple(value)
        except TypeError:
            raise TypeError(
                f"{what} must be a key or an iterable of keys, got "
                f"{type(value).__name__}"
            ) from None
        if not all(isinstance(name, str) for name in names):
            raise TypeError(f"{what} must be strings, got {list(names)!r}")
    if not names:
        raise ValueError(f"{what} is empty")
    if len(set(names)) != len(names):
        raise ValueError(f"{what} repeats a key: {list(names)!r}")
    return names


class Derived(Component):
    """A component from a callable.

    Two forms.  One key from one function::

        Derived("flux", lambda ctx: ctx["group_flux"][1],
                requires={"group_flux"})

    or a function per key, which keeps the names in one place::

        Derived({
            "Xe-135 ND": lambda ctx: ctx["n_xe135"] * 1e-24,
            "power": lambda ctx: 100.0 * ctx["power_fraction"],
        }, requires={"n_xe135", "power_fraction"})

    A function may also provide several keys at once by returning a mapping,
    which is worth it only when they share the work::

        Derived(("mean", "peak"), summarise, requires={"profile"})

    Stateless by construction, so it satisfies the repeatability contract
    that Gauss-Seidel iteration needs: give it a pure function of the
    context and there is nothing to advance.

    Args:
        provides: The key or keys written, or a mapping of key to function.
        func: Called with the context.  Returns the value when one key is
            provided, and a mapping when several are.  Must be omitted when
            *provides* is a mapping.
        requires: Context keys the functions read.  Declared, not inferred.
        name: Component name.  Defaults to the provided keys joined by
            ``+``, which is what a plan is easiest to read as.

    Raises:
        TypeError: If *func* is missing, given twice, or not callable.
        ValueError: If a required key is also provided, which would make the
            component depend on itself.
    """

    def __init__(
        self,
        provides: str | Iterable[str] | Mapping[str, Callable[[Any], Any]],
        func: Callable[[Any], Any] | None = None,
        requires: Iterable[str] = (),
        *,
        name: str | None = None,
    ) -> None:
        #: One function per key, or one for all of them when several keys
        #: come out of the same work.
        self._functions: dict[str, Callable[[Any], Any]] = {}
        self._many: Callable[[Any], Any] | None = None

        if isinstance(provides, Mapping):
            if func is not None:
                raise TypeError(
                    "give either a mapping of key to function or a single "
                    "function, not both"
                )
            keys = _names(tuple(provides), "provides")
            self._functions = dict(provides)
        else:
            keys = _names(provides, "provides")
            if func is None:
                raise TypeError(f"{keys[0]!r}: no function to compute it with")
            if len(keys) == 1:
                self._functions = {keys[0]: func}
            else:
                self._many = func

        for key, function in {**self._functions, "": self._many}.items():
            if function is not None and not callable(function):
                where = f"{key!r}: " if key else ""
                raise TypeError(
                    f"{where}expected a callable, got "
                    f"{type(function).__name__}"
                )

        self._provides = set(keys)
        self._requires = set(requires)
        overlap = self._provides & self._requires
        if overlap:
            raise ValueError(
                f"{sorted(overlap)} is both required and provided; a "
                "component cannot depend on its own output"
            )
        self._name = name if name is not None else "+".join(keys)

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """The declared reads."""
        return set(self._requires)

    @property
    def provides(self) -> set[str]:
        """The keys written."""
        return set(self._provides)

    def execute(self, ctx: Any) -> None:
        """Compute and publish.

        Raises:
            KeyError: If a function returning several keys omits one, which
                would leave a provided key unset and fail somewhere later.
        """
        if self._many is not None:
            values = self._many(ctx)
            for key in self._provides:
                if key not in values:
                    raise KeyError(
                        f"{self._name}: provides {key!r} but the function "
                        f"returned {sorted(values)}"
                    )
                ctx[key] = values[key]
            return
        for key, function in self._functions.items():
            ctx[key] = function(ctx)

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"Derived(name={self._name!r}, "
            f"requires={sorted(self._requires)!r}, "
            f"provides={sorted(self._provides)!r})"
        )


class Rename(Component):
    """Republish keys under other names.

    A trained model's feature names are context keys, and they rarely match
    the names a twin already uses.  Renaming one or the other is the fix,
    and this is the one that does not touch the model::

        Rename({"n_xe135": "Xe-135 ND", "n_sm149": "Sm-149 ND"})

    A key may go to several names at once, which is how one knob drives
    several inputs of the same model::

        Rename({"bank_position": ("rod_TR", "rod_RR", "rod_S1", "rod_S2")})

    Values are republished unchanged, and *not copied*: every target holds
    the same object as the source, so a component that mutates one of them
    in place mutates all of them.  A conversion is not a rename; use
    :class:`Derived` for that, which is also where a copy belongs.

    Args:
        renames: Source key to the name or names it is republished under.
        name: Component name.  Defaults to ``rename:`` and the targets,
            which keeps two of them in one twin apart -- a component name
            has to be unique, and two keys cannot be provided twice, so
            naming it after what it writes is unique by construction.

    Raises:
        ValueError: If *renames* is empty, if two sources write the same
            name, or if a name is both a source and a target -- which would
            make the result depend on the order the pairs happened to be in.
    """

    def __init__(
        self,
        renames: Mapping[str, str | Iterable[str]],
        *,
        name: str | None = None,
    ) -> None:
        if not renames:
            raise ValueError("no keys to rename")
        self._renames = {
            source: _names(targets, f"the targets of {source!r}")
            for source, targets in renames.items()
        }

        seen: set[str] = set()
        for source, targets in self._renames.items():
            for target in targets:
                if target in seen:
                    raise ValueError(
                        f"two sources are renamed to {target!r}; the winner "
                        "would depend on the order of the mapping"
                    )
                seen.add(target)
        both = seen & set(self._renames)
        if both:
            raise ValueError(
                f"{sorted(both)} is both renamed and renamed to; chain two "
                "Rename components if that is really what you mean"
            )

        self._name = (
            "rename:" + "+".join(sorted(seen)) if name is None else str(name)
        )

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """The sources."""
        return set(self._renames)

    @property
    def provides(self) -> set[str]:
        """The targets."""
        return {target for names in self._renames.values() for target in names}

    def execute(self, ctx: Any) -> None:
        """Copy each source to its targets."""
        for source, targets in self._renames.items():
            value = ctx[source]
            for target in targets:
                ctx[target] = value

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"Rename(name={self._name!r}, "
            f"requires={sorted(self.requires)!r}, "
            f"provides={sorted(self.provides)!r})"
        )
