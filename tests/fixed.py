"""Checks for an attribute fixed when its object is built (#147)."""

import re
from typing import Any

import pytest

ADVICE = re.compile(
    r"(?P<cls>\w+)\.(?P<attribute>\w+) is fixed when the object is built, "
    r"so it can't be reassigned\. "
    r"Build a new (?P<build>\w+) with the (?P<argument>\w+) you want"
    r"(?P<then>, [^.]+)?\."
)


def refused(
    owner: Any, attribute: str, value: Any, build: str | None = None
) -> str:
    """Reassign *attribute* on *owner*, check the refusal, return its advice.

    The message must name the attribute and *owner*'s class, say the value
    is fixed when the object is built, and end with what to do (rule 3):
    build a new *build*, by default another of *owner*'s class.

    Returns:
        The constructor argument the message advises building with, for a
        test to follow (rule 2).
    """
    with pytest.raises(AttributeError) as caught:
        setattr(owner, attribute, value)
    return _advice(owner, attribute, str(caught.value), build)


def refused_deletion(owner: Any, attribute: str) -> None:
    """Delete *attribute* on *owner*, and check it is refused as above."""
    with pytest.raises(AttributeError) as caught:
        delattr(owner, attribute)
    _advice(owner, attribute, str(caught.value))


def _advice(
    owner: Any, attribute: str, message: str, build: str | None = None
) -> str:
    """Check *message* refuses *attribute* on *owner*; return its argument."""
    match = ADVICE.fullmatch(message)
    assert match is not None, message
    cls = type(owner).__name__
    assert match["cls"] == cls, message
    assert match["attribute"] == attribute, message
    assert match["build"] == (build or cls), message
    return match["argument"]
