"""Reusable components built on the dt_tools core contract.

These are optional: they carry dependencies core ``dt_tools`` does not, so
they live behind their own import path and are not re-exported from the
top-level package.  ``import dt_tools`` stays dependency-free.

    pip install dt_tools[physics]
"""

from dt_tools.components.bateman import (
    BatemanComponent,
    ChainBatemanComponent,
    DecayChain,
    Nuclide,
    Transition,
)
from dt_tools.components.chains import (
    NUCLEAR_DATA,
    samarium_chain,
    xenon_chain,
    xenon_samarium_chain,
)
from dt_tools.components.xs import (
    Constant,
    CrossSection,
    Function,
    Interpolated,
    as_cross_section,
)

__all__ = [
    "BatemanComponent",
    "ChainBatemanComponent",
    "Constant",
    "CrossSection",
    "DecayChain",
    "Function",
    "Interpolated",
    "NUCLEAR_DATA",
    "Nuclide",
    "Transition",
    "as_cross_section",
    "samarium_chain",
    "xenon_chain",
    "xenon_samarium_chain",
]
