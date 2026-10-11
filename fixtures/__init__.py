"""Concrete reactor data for this repository's tests and examples.

Not part of the library.  ``pyproject.toml`` ships only ``dt_tools*``, so
nothing here reaches an installed wheel -- it exists because a solver test
needs real materials to solve and an example needs a real reactor to
demonstrate, and neither is a reason for the library to carry a particular
facility's hardware.

The UT TRIGA element that used to sit in
``dt_tools.components.thermal.triga`` lives here now.  Its home as *data*
is the facility package that owns that reactor
(``netl_triga_dt.facility.element``); this is the copy the framework's own
tests are written against.
"""

from fixtures.triga import (
    triga_clad,
    triga_fuel,
    triga_pin,
    triga_surface_htc,
    triga_zirconium,
)

__all__ = [
    "triga_clad",
    "triga_fuel",
    "triga_pin",
    "triga_surface_htc",
    "triga_zirconium",
]
