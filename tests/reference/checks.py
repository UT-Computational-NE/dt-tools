"""The record of one verified quantity.

A check carries its own reference, what the code produced and the bound
that was asserted, so a test records the comparison it made rather than
merely passing.  The verification report is built from these records and
can therefore only show what a test actually recorded.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Check:
    """One comparison between a closed form and a computed value.

    Attributes:
        key: Stable identifier, ``chapter/test/quantity``.
        quantity: LaTeX label for the report table.
        reference: The analytic value, or None when there is none.
        computed: What the code produced.
        tolerance: The bound asserted.  None means informational: the
            number is recorded and shown but nothing is asserted.
        absolute: Compare absolutely rather than relatively.
        note: Anything the number alone does not say.
    """

    key: str
    quantity: str
    reference: float | None = None
    computed: float | None = None
    tolerance: float | None = None
    absolute: bool = False
    note: str = ""

    @property
    def error(self) -> float | None:
        """Relative error, or absolute when *absolute* or the reference is 0."""
        if self.reference is None or self.computed is None:
            return None
        if self.absolute or self.reference == 0.0:
            return abs(self.computed - self.reference)
        return abs(self.computed / self.reference - 1.0)

    @property
    def asserted(self) -> bool:
        """Whether this check carries a bound at all."""
        return self.tolerance is not None

    @property
    def passed(self) -> bool | None:
        """Whether the error is inside the tolerance, or None if informational.

        A bound with no reference or no computed value fails: something was
        promised, and there is nothing to keep the promise with.
        """
        if self.tolerance is None:
            return None
        error = self.error
        if error is None:
            return False
        return error <= self.tolerance

    @property
    def qualitative(self) -> bool:
        """Whether this is a one-or-zero check, as :meth:`holds` builds.

        Such a check has no meaningful magnitude, only a verdict, and a
        table shows it as one.
        """
        return (self.reference == 1.0 and self.absolute
                and self.tolerance == 0.0 and self.computed in (0.0, 1.0))

    @property
    def summary(self) -> str:
        """One line naming the key, the numbers and the bound."""
        return (
            f"{self.key}: reference={self.reference!r} "
            f"computed={self.computed!r} error={self.error!r} "
            f"tolerance={self.tolerance!r}"
            f"{' (absolute)' if self.absolute else ''}"
        )

    @classmethod
    def holds(cls, key: str, quantity: str, condition: bool,
              note: str = "") -> Check:
        """A qualitative check -- monotone, bounded, exactly equal.

        Recorded as one against zero so that it has the same pass/fail
        arithmetic as every other row.

        Args:
            key: Stable identifier.
            quantity: LaTeX label.
            condition: Whether the statement holds.
            note: Anything the flag alone does not say.

        Returns:
            The check.
        """
        return cls(key=key, quantity=quantity, reference=1.0,
                   computed=float(bool(condition)), tolerance=0.0,
                   absolute=True, note=note)

    @classmethod
    def reported(cls, key: str, quantity: str, computed: float,
                 reference: float | None = None, note: str = "") -> Check:
        """A measurement with no bound: recorded and shown, never asserted."""
        return cls(key=key, quantity=quantity, reference=reference,
                   computed=float(computed), tolerance=None, note=note)

    def as_dict(self) -> dict:
        """The check as plain data, for the JSON store."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Check:
        """Rebuild a check from :meth:`as_dict`."""
        return cls(**data)


def write_checks(checks, path) -> Path:
    """Write a list of checks to *path* as JSON.

    Args:
        checks: The checks, in the order they were recorded.
        path: Destination file; its parent is created if need be.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([check.as_dict() for check in checks], indent=1),
        encoding="utf-8",
    )
    return path


def read_checks(path) -> list[Check]:
    """Read checks written by :func:`write_checks`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Check.from_dict(item) for item in data]
