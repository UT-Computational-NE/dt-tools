"""Components that move values around, without a class for each.

Every twin accumulates small components that compute no physics: a unit
conversion, a key a trained model wants under another name, one knob driving
four model inputs.  Each is three lines of arithmetic wrapped in fifteen of
class, and the wiring is what is worth reading.

::

    twin.add(Derived("thermal_power", lambda ctx: 1.1e6 * ctx["power_fraction"],
                     requires={"power_fraction"}))
    twin.add(Rename({"bank_position": ("rod_TR", "rod_RR", "rod_S1")}))
    twin.add(Mapped(lambda i: FuelTemperature(pin), 114,
                    scatter={"power": "pin_power"}, prefix="pin_"))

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

from dt_tools.core.checkpoint import Checkpointable
from dt_tools.core.component import Component

__all__ = ["Derived", "Mapped", "Rename"]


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


class _Members(Checkpointable):  # pylint: disable=too-few-public-methods
    """A factory that hands back members already built, by index.

    What a :class:`Mapped` is rebuilt with from a checkpoint.
    """

    def __init__(self, members: Iterable[Component]) -> None:
        self.members = tuple(members)

    def __call__(self, index: int) -> Component:
        """The member at *index*."""
        return self.members[index]


class _MemberView(Mapping):
    """One member's view of the shared context.

    Shared keys pass straight through; a scattered key yields that member's
    element of the distribution.  Writes are captured rather than published,
    so a member cannot reach the outer context and two members cannot see
    each other -- which is what makes the fan-out independent by
    construction.

    A member may read a key it has just written, because some components
    publish an inventory and then derive from it in the same ``execute``.

    Args:
        outer: The shared context.
        scatter: Member key to the distribution key it is taken from.
            Resolved lazily, so a key the members read only at finalize is
            not touched while ``execute`` runs -- it has no dependency
            edge, so it need not be in the context yet.
        index: Which member this is.
        writable: False for the finalize view, which is read-only exactly
            as the twin's own is.
    """

    def __init__(
        self,
        outer: Any,
        scatter: Mapping[str, str],
        index: int,
        *,
        writable: bool = True,
    ) -> None:
        self._outer = outer
        self._scatter = scatter
        self._index = index
        self._writable = writable
        #: What the member published, in the order it published it.
        self.writes: dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        """Read a written, scattered or shared key, in that order."""
        if key in self.writes:
            return self.writes[key]
        if key in self._scatter:
            return self._outer[self._scatter[key]][self._index]
        return self._outer[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Capture a write.

        Raises:
            TypeError: On the read-only finalize view.
        """
        if not self._writable:
            raise TypeError(
                f"{key!r}: finalize_step gets a read-only view of the context"
            )
        self.writes[key] = value

    def __iter__(self) -> Any:
        """Iterate the keys visible to this member."""
        return iter({*self._outer, *self._scatter, *self.writes})

    def __len__(self) -> int:
        """How many keys are visible to this member."""
        return len({*self._outer, *self._scatter, *self.writes})


class Mapped(Component):
    """One component, run once per element of a distribution.

    A physics component usually solves one thing: a fuel pin at a power, a
    nuclide chain at a flux.  The same physics over a distribution -- 114
    pins at their own powers, one chain per core region -- is that component
    many times, and writing it out is a copy per element that then has to be
    kept in step::

        Mapped(lambda index: FuelTemperature(element(pin_count=1)), 114,
               scatter={"power": "pin_power"}, prefix="pin_")

    The members share nothing.  Each is built by its own call to *factory*
    and carries its own state, so the fan-out is independent by
    construction, and the two-phase contract composes: if a member's
    ``execute`` is repeatable then so is this one's, and ``finalize_step``
    advances each member exactly once per step.

    **Only the scattered keys vary.**  Everything else a member requires is
    read straight from the shared context, which is the right default -- a
    step size and a coolant temperature are shared, and it is the power that
    differs.  A scattered key must be a sequence of *count* values; a scalar
    is refused rather than broadcast, because a scalar where a distribution
    was meant is the mistake that cannot be seen in the output.

    The same transformation applies to ``finalizes_from``, so a component
    that reads its driver at finalize -- a
    :class:`~dt_tools.components.bateman.BatemanComponent` and its flux --
    can be scattered on that key just as well.

    **The prefix is what lets two fidelities coexist.**  A core-average pin
    inside the feedback loop and a per-pin ensemble beside it both publish
    ``fuel_temp``; without a prefix the second registration raises
    :class:`~dt_tools.core.resolve.CollisionError`.

    Outputs are gathered into tuples, in member order, under the prefixed
    keys.  Tuples rather than arrays because the core carries no third-party
    dependency; numpy takes them unchanged wherever one is wanted.

    Reductions are deliberately absent.  A mean here would immediately need
    a weighted mean, then a weight key, then a class for it -- and
    :class:`Derived` already reduces a gathered key in the one place the
    weighting is worth reading::

        Derived("fuel_temp",
                lambda ctx: np.average(ctx["pin_fuel_temp"],
                                       weights=ctx["pin_power"]),
                requires={"pin_fuel_temp", "pin_power"})

    Args:
        factory: Called with each index, returning that member.  The index
            is passed so members may differ -- a burnup, a gap conductance
            -- even when they do not.
        count: How many members.
        scatter: Member key to the distribution key it is taken from.  Any
            key not named here is shared.
        prefix: Prepended to every gathered key.
        name: Component name.  Defaults to the prefix and the members'
            name, which keeps two ensembles apart -- their prefixes must
            already differ for their outputs not to collide.  With no
            prefix it falls back to ``mapped:`` and the members' name, so
            an ensemble is still distinguishable from the lone component it
            was built from.

    Raises:
        TypeError: If *factory* is not callable, if *count* is not an
            integer, or if the factory does not return components.
        ValueError: If *count* is less than one, if the members provide
            nothing or disagree about what they provide, if a scattered key
            is not one the members read, or if scattering would leave the
            ensemble depending on its own output.
    """

    def __init__(
        self,
        factory: Callable[[int], Component],
        count: int,
        *,
        scatter: Mapping[str, str] | None = None,
        prefix: str = "",
        name: str | None = None,
    ) -> None:
        if not callable(factory):
            raise TypeError(
                f"factory must be callable, got {type(factory).__name__}"
            )
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(
                f"count must be an integer, got {type(count).__name__}"
            )
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")

        self._members = tuple(factory(index) for index in range(count))
        for index, member in enumerate(self._members):
            if not isinstance(member, Component):
                raise TypeError(
                    f"factory({index}) returned "
                    f"{type(member).__name__}, not a Component"
                )

        first = self._members[0]
        self._member_provides = tuple(sorted(first.provides))
        if not self._member_provides:
            raise ValueError(
                f"{first.name!r} provides nothing, so there is nothing to "
                "gather"
            )
        for index, member in enumerate(self._members):
            if set(member.provides) != set(self._member_provides):
                raise ValueError(
                    f"member [{index}] provides "
                    f"{sorted(member.provides)!r} but member [0] provides "
                    f"{list(self._member_provides)!r}; a gathered key has to "
                    "come from every member"
                )

        self._reads = set().union(*(m.requires for m in self._members))
        self._finalize_reads = set().union(
            *(m.finalizes_from for m in self._members)
        )
        self._scatter = dict(scatter or {})
        unknown = set(self._scatter) - (self._reads | self._finalize_reads)
        if unknown:
            raise ValueError(
                f"cannot scatter {sorted(unknown)}: the members do not read "
                f"it. They read {sorted(self._reads | self._finalize_reads)}"
            )

        self._prefix = str(prefix)
        default = (
            f"{self._prefix}{first.name}" if self._prefix
            else f"mapped:{first.name}"
        )
        self._name = default if name is None else str(name)

        overlap = self.requires & self.provides
        if overlap:
            raise ValueError(
                f"{sorted(overlap)} is both required and provided; a "
                "component cannot depend on its own output"
            )

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """The members' shared reads, with the scattered ones replaced."""
        return self._translate(self._reads)

    @property
    def provides(self) -> set[str]:
        """Every member key, prefixed."""
        return {self._prefix + key for key in self._member_provides}

    @property
    def finalizes_from(self) -> set[str]:
        """The members' finalize reads, with the scattered ones replaced."""
        return self._translate(self._finalize_reads)

    @property
    def members(self) -> tuple[Component, ...]:
        """The members, in order, so each can be initialised on its own."""
        return self._members

    def _translate(self, keys: set[str]) -> set[str]:
        """Swap each scattered member key for the distribution it comes from."""
        return {self._scatter.get(key, key) for key in keys}

    def _check(self, ctx: Any, member_keys: set[str]) -> None:
        """Check the distributions this phase scatters from.

        Only the keys read in this phase are looked at.  A key the members
        read at finalize carries no dependency edge, so it need not be in
        the context yet while ``execute`` runs, and touching it there would
        break the very case ``finalizes_from`` exists for.

        Args:
            ctx: The shared context.
            member_keys: The member keys read in this phase.

        Raises:
            ValueError: If a distribution is not a positional sequence of
                *count* values -- which covers the scalar somebody meant to
                be a distribution, and the mapping or string that would be
                indexed by key or by character rather than by position.
        """
        for member_key, distribution_key in self._scatter.items():
            if member_key not in member_keys:
                continue
            values = ctx[distribution_key]
            if isinstance(values, (str, bytes, Mapping)):
                raise ValueError(
                    f"{self._name}: {distribution_key!r} is "
                    f"{type(values).__name__}; a distribution is indexed by "
                    "position, so a mapping or a string is refused"
                )
            try:
                length = len(values)
            except TypeError:
                raise ValueError(
                    f"{self._name}: {distribution_key!r} is "
                    f"{type(values).__name__}, not a sequence of "
                    f"{len(self._members)} values"
                ) from None
            if length != len(self._members):
                raise ValueError(
                    f"{self._name}: {distribution_key!r} holds {length} "
                    f"values but there are {len(self._members)} members"
                )

    def execute(self, ctx: Any) -> None:
        """Run every member, and gather what they publish.

        Raises:
            KeyError: If a member leaves one of its provided keys unset,
                which would make the gathered key ragged.
        """
        self._check(ctx, self._reads)
        columns: dict[str, list[Any]] = {
            key: [] for key in self._member_provides
        }
        for index, member in enumerate(self._members):
            view = _MemberView(ctx, self._scatter, index)
            try:
                member.execute(view)
            except Exception as exc:
                exc.add_note(f"{self._name}: raised by member [{index}]")
                raise
            for key in self._member_provides:
                if key not in view.writes:
                    raise KeyError(
                        f"{self._name}: member [{index}] provides {key!r} "
                        "but did not write it"
                    )
                columns[key].append(view.writes[key])
        for key, values in columns.items():
            ctx[self._prefix + key] = tuple(values)

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Advance every member once."""
        self._check(ctx, self._finalize_reads)
        for index, member in enumerate(self._members):
            view = _MemberView(ctx, self._scatter, index, writable=False)
            try:
                member.finalize_step(view)
            except Exception as exc:
                exc.add_note(f"{self._name}: raised by member [{index}]")
                raise

    def checkpoint_args(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Rebuild from the members themselves rather than from *factory*.

        A factory is usually a lambda, which cannot be stored, and the
        members it built are exactly what it would build again.
        """
        args, kwargs = super().checkpoint_args()
        return (_Members(self._members), len(self._members), *args[2:]), {
            key: value for key, value in kwargs.items()
            if key not in ("factory", "count")
        }

    def state_dict(self) -> dict[str, Any]:
        """Each member's state, in member order."""
        return {"members": [member.state_dict() for member in self._members]}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Put back each member's state.

        Raises:
            ValueError: If the saved state has a different member count.
        """
        members = list(state["members"])
        if len(members) != len(self._members):
            raise ValueError(
                f"{self._name}: the saved state has {len(members)} members "
                f"but this ensemble has {len(self._members)}"
            )
        for member, saved in zip(self._members, members):
            member.load_state_dict(saved)

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"Mapped(name={self._name!r}, count={len(self._members)}, "
            f"scatter={self._scatter!r}, "
            f"provides={sorted(self.provides)!r})"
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
