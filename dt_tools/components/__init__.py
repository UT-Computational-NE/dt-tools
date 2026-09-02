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
from dt_tools.components.thermal import (
    FuelPin,
    FuelTemperature,
    Gap,
    Layer,
    Material,
    ThermalConvergenceError,
    triga_clad,
    triga_fuel,
    triga_pin,
    triga_surface_htc,
    triga_zirconium,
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
    "FuelPin",
    "FuelTemperature",
    "Function",
    "Gap",
    "Interpolated",
    "Layer",
    "Material",
    "NUCLEAR_DATA",
    "Nuclide",
    "ThermalConvergenceError",
    "Transition",
    "as_cross_section",
    "samarium_chain",
    "triga_clad",
    "triga_fuel",
    "triga_pin",
    "triga_surface_htc",
    "triga_zirconium",
    "xenon_chain",
    "xenon_samarium_chain",
]

# Note: dt_tools.components.ml is deliberately absent from the imports above.
# Importing it is cheap, but predicting with an ml_tools strategy pulls in
# tensorflow -- about 2.5 s and 4,800 modules -- and nothing that only wanted
# a decay chain should pay for that. Reach it by its full path:
#
#     from dt_tools.components.ml import PredictionComponent
#
# Note: thermal.Polynomial / Tabulated / Function and xs.Constant / Function
# share names, so the property classes stay behind
# ``dt_tools.components.thermal``. Material accepts numbers, polynomial
# coefficient sequences and plain callables, so most models never need them.
