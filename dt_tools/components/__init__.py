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
from dt_tools.components.control import (
    ControlSearch,
    SearchDidNotConvergeError,
    TargetUnreachableError,
    solve_scalar,
)
from dt_tools.components.kinetics import (
    U235_THERMAL_6GROUP,
    DelayedNeutronData,
    KineticsParameters,
    PointKinetics,
    PromptCriticalError,
)
from dt_tools.components.multigroup import (
    MultigroupBalance,
    MultigroupCrossSections,
    MultigroupKinetics,
    StepTooLargeError,
    SubcriticalRequiredError,
)
from dt_tools.components.parameters import (
    FromKey,
    Parameter,
    Polynomial,
    as_parameter,
)
from dt_tools.components.reactivity import (
    ControlRod,
    ReactivityFeedback,
    ReactivitySum,
    RodBank,
    in_dollars,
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
    SurfaceHTC,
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
    "ControlRod",
    "ControlSearch",
    "CrossSection",
    "DecayChain",
    "DelayedNeutronData",
    "FromKey",
    "FuelPin",
    "FuelTemperature",
    "SurfaceHTC",
    "Function",
    "Gap",
    "Interpolated",
    "KineticsParameters",
    "Layer",
    "Material",
    "MultigroupBalance",
    "MultigroupCrossSections",
    "MultigroupKinetics",
    "NUCLEAR_DATA",
    "Nuclide",
    "Parameter",
    "PointKinetics",
    "Polynomial",
    "PromptCriticalError",
    "ReactivityFeedback",
    "ReactivitySum",
    "RodBank",
    "SearchDidNotConvergeError",
    "StepTooLargeError",
    "SubcriticalRequiredError",
    "TargetUnreachableError",
    "ThermalConvergenceError",
    "Transition",
    "U235_THERMAL_6GROUP",
    "as_cross_section",
    "as_parameter",
    "in_dollars",
    "samarium_chain",
    "solve_scalar",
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
# Note: three modules define value-that-depends-on-something classes, and
# their concrete names collide -- xs.Constant / Function / Interpolated,
# parameters.Constant / Function / Interpolated, and thermal.Polynomial /
# Tabulated / Function. Only the xs ones are re-exported here, since they came
# first; the others stay behind ``dt_tools.components.parameters`` and
# ``dt_tools.components.thermal``. Most models never name them, because
# Material, DecayChain and KineticsParameters all accept plain numbers,
# sequences and callables and coerce them.
