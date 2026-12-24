"""What an object needs to be saved and rebuilt: its constructor call and its state.

A checkpoint is two records, kept apart because they change at different
rates:

* **The constructor call.**  Every :class:`Checkpointable` remembers the
  arguments it was built with, so the object can be built again.  Nothing
  has to be written per class: a subclass is covered the moment it exists.
  The call carries the object's configuration -- what a person chose for
  it -- and a person may edit that after construction too, as
  ``constant.value = 0.0072``.  A class that allows it names the edited
  attributes in :attr:`~Checkpointable.configuration_attrs`, and the call is
  written with them as they are now.
* **The state.**  What the twin evolves as it steps -- a precursor
  inventory, a temperature profile, a filter's variance.  A class lists the
  attributes in :attr:`~Checkpointable.state_attrs`, or overrides
  :meth:`~Checkpointable.state_dict` and
  :meth:`~Checkpointable.load_state_dict` when its state lives in children.

Rebuilding is the constructor call followed by loading the state, so an
object is only ever built the way its author built it.

This module is standard library only.  Writing either record to a file is
:mod:`dt_tools.io.checkpoint`.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, ClassVar

__all__ = ["Checkpointable", "check_state_keys", "public_name"]


def public_name(attribute: str) -> str:
    """The key a state attribute is saved under: its name, unprefixed.

    Args:
        attribute: The attribute, e.g. ``"_state"``.

    Returns:
        The key, e.g. ``"state"``.
    """
    return attribute.lstrip("_")


class Checkpointable:
    """Remembers its constructor arguments, and saves and loads its state.

    Attributes:
        state_attrs: The attributes the object evolves as the twin steps.
            Saved under their names with any leading underscore dropped.
            Empty for an object that never changes.
        configuration_attrs: Constructor parameters a person may edit after
            construction, each held in the attribute of the same name.  The
            constructor call is written with them as they are now.  It may
            also name an argument the constructor normalizes, so that the
            normalized form is written.  ``Function`` names ``depends_on``
            for this reason: it may be given a one-pass iterator, which is
            spent by the time a checkpoint is written.  A name that is not
            one constructor parameter, or that is ``*args`` or ``**kwargs``,
            is refused when the class is written.  Only a
            class that shares the constructor of the class declaring them
            uses them: a subclass with its own constructor is rebuilt from
            its own arguments unless it declares its own.
    """

    state_attrs: ClassVar[tuple[str, ...]] = ()
    configuration_attrs: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Refuse a configuration name that is not one constructor parameter.

        Checked when the class is written: an edit to such a name could not
        be put back into the constructor call, so a checkpoint would drop it.

        Raises:
            TypeError: Naming the class and the entry.
        """
        super().__init_subclass__(**kwargs)
        if "configuration_attrs" not in vars(cls):
            return
        parameters = inspect.signature(cls.__init__).parameters
        # These collect many arguments, so one attribute cannot stand in.
        collecting = (inspect.Parameter.VAR_POSITIONAL,
                      inspect.Parameter.VAR_KEYWORD)
        for name in cls.configuration_attrs:
            if name not in parameters or parameters[name].kind in collecting:
                raise TypeError(
                    f"{cls.__name__}.configuration_attrs names {name!r}, which "
                    "is not a single parameter of its constructor, so an edit "
                    "to it could not be put back into the call. Name only the "
                    "constructor's own parameters, not *args or **kwargs, "
                    "each held in the attribute of the same name."
                )

    def __new__(cls, *args: Any, **kwargs: Any) -> "Checkpointable":
        """Record the arguments the object is about to be built with.

        Captured here rather than in ``__init__`` so that no subclass has to
        call anything for it, and so the arguments are the outermost call's
        -- the one that rebuilds this class -- not whatever a subclass passed
        up to its parent.
        """
        instance = super().__new__(cls)
        instance._init_args = (args, dict(kwargs))  # pylint: disable=protected-access
        return instance

    def checkpoint_args(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The arguments that rebuild this object, before its state is loaded.

        The arguments the object was built with, each one named in
        :attr:`configuration_attrs` replaced by its attribute as it is now.
        Overridden by a class whose constructor takes something that cannot
        be stored, when it can say the same thing another way.

        Returns:
            ``(args, kwargs)`` for ``type(self)(*args, **kwargs)``.
        """
        args, kwargs = self._init_args  # type: ignore[attr-defined]  # pylint: disable=no-member
        # What the names mean is the declaring class's constructor's.
        declarer = next(
            cls for cls in type(self).__mro__ if "configuration_attrs" in vars(cls)
        )
        if not self.configuration_attrs or type(self).__init__ is not declarer.__init__:
            return args, kwargs
        bound = inspect.signature(type(self)).bind(*args, **kwargs)
        for name in self.configuration_attrs:
            bound.arguments[name] = getattr(self, name)
        return bound.args, bound.kwargs

    def state_dict(self) -> dict[str, Any]:
        """The state: what the object evolves as the twin steps, copied.

        Returns:
            One entry per :attr:`state_attrs`, under its public name.
        """
        return {
            public_name(attribute): deepcopy(getattr(self, attribute))
            for attribute in self.state_attrs
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Put back what :meth:`state_dict` saved.

        Args:
            state: As :meth:`state_dict` returned it.

        Raises:
            KeyError: If an entry is missing or unexpected, which means the
                state was saved from a different class or version.
        """
        attributes = {public_name(a): a for a in self.state_attrs}
        check_state_keys(self, state, attributes)
        for key, attribute in attributes.items():
            setattr(self, attribute, deepcopy(state[key]))


class _Fixed:
    """An attribute set when its object is built, and refused after.

    For a setting the object builds something from once, in ``__init__``:
    a key table, a mesh, a feature list.  Reassigning it would leave what
    was built from it behind, so it is read-only, and the refusal says to
    build a new object instead.  A checkpoint rebuilds the object from its
    constructor call, which a fixed attribute can't drift from.

    The value lives in the private attribute of the same name, with a
    leading underscore, which ``__init__`` sets.

    Example:
        A pin whose length is fixed::

            class Pin(Checkpointable):
                length = _Fixed("Active length, m.")

                def __init__(self, length: float) -> None:
                    self._length = float(length)

        ``Pin(1.0).length = 2.0`` then raises :class:`AttributeError`:
        "Pin.length is fixed when the object is built, so it can't be
        reassigned. Build a new Pin with the length you want."

    Args:
        doc: The attribute's docstring.
        argument: The constructor argument that sets it, when that is not
            the attribute's own name.
        build: What to build a new one of, when the user doesn't build the
            owner's class directly.  As for :func:`_fixed_error`.
        then: Added to the advice, as for :func:`_fixed_error`.
    """

    def __init__(
        self,
        doc: str,
        *,
        argument: str | None = None,
        build: str | None = None,
        then: str = "",
    ) -> None:
        self.__doc__ = doc
        self._advice = {"argument": argument, "build": build, "then": then}
        self._name = ""
        self._private = ""

    def __set_name__(self, owner: type, name: str) -> None:
        """Take the attribute's name from the class body."""
        self._name = name
        self._private = f"_{name}"

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        """The value set in ``__init__``, or this descriptor on the class."""
        if instance is None:
            return self
        return getattr(instance, self._private)

    def __set__(self, instance: Any, value: Any) -> None:
        """Refuse, saying to build a new object.

        Raises:
            AttributeError: Always.
        """
        raise _fixed_error(instance, self._name, **self._advice)

    def __delete__(self, instance: Any) -> None:
        """Refuse, as for a reassignment.

        Raises:
            AttributeError: Always.
        """
        raise _fixed_error(instance, self._name, **self._advice)


def _fixed_error(
    owner: Any,
    attribute: str,
    *,
    argument: str | None = None,
    build: str | None = None,
    then: str = "",
) -> AttributeError:
    """The refusal to reassign an attribute fixed when *owner* was built.

    :class:`_Fixed` raises it, and so does a class that can't use a
    descriptor, such as a dataclass that fixes its fields.

    Args:
        owner: The object refusing.
        attribute: The attribute's name.
        argument: The constructor argument that sets it, when that is not
            *attribute*.
        build: The class to build a new one of, when that is not *owner*'s:
            for a private helper, the public class the user builds it
            through.
        then: Added to the advice, for what else has to be rebuilt, such
            as ", and a new pin from it".

    Returns:
        The error, naming the attribute and the class, and ending with
        what to build instead.
    """
    cls = type(owner).__name__
    return AttributeError(
        f"{cls}.{attribute} is fixed when the object is built, so it can't "
        f"be reassigned. Build a new {build or cls} with the "
        f"{argument or attribute} you want{then}."
    )


def check_state_keys(owner: Any, state: Mapping[str, Any], expected: Any) -> None:
    """Refuse a state whose entries are not the ones *owner* saves.

    Args:
        owner: The object being loaded, for the message.
        state: The saved state.
        expected: The keys it should have.

    Raises:
        KeyError: Naming what is missing and what is unexpected.
    """
    missing = set(expected) - set(state)
    unexpected = set(state) - set(expected)
    if missing or unexpected:
        raise KeyError(
            f"{type(owner).__name__}: the saved state does not fit -- "
            f"missing {sorted(missing)}, unexpected {sorted(unexpected)}. "
            "Was it saved from a different class or version?"
        )
