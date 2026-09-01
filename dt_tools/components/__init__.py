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

__all__ = [
    "BatemanComponent",
    "ChainBatemanComponent",
    "DecayChain",
    "Nuclide",
    "Transition",
]
