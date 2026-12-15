"""dt_tools - Digital Twin Tools for plug-and-play component-based simulation."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _installed_version

from dt_tools.core.checkpoint import Checkpointable
from dt_tools.core.context import Context
from dt_tools.core.component import Component
from dt_tools.core.adapters import Derived, Mapped, Rename
from dt_tools.core.filters import (
    Estimator,
    Filter,
    FilterCollisionError,
    FilterError,
    FilterKeyError,
    FilterReuseError,
    GapError,
    HoldLastGood,
    ScalarKalman,
)
from dt_tools.core.resolve import (
    CollisionError,
    ConvergenceError,
    CoupledGroup,
    DependencyResolver,
    DivergenceError,
    MissingFinalizeKeysError,
    MissingInitialGuessError,
    MissingKeysError,
    NonFiniteError,
    ResolutionError,
)
from dt_tools.core.twin import Twin
from dt_tools.core.visualize import plot_graph, print_graph

# setuptools-scm derives the version from git tags at build time (ADR 0002),
# so no file holds it. A bare source tree has no installed metadata.
try:
    __version__ = _installed_version("dt_tools")
except _PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "Checkpointable",
    "CollisionError",
    "Component",
    "Context",
    "ConvergenceError",
    "CoupledGroup",
    "DependencyResolver",
    "Derived",
    "DivergenceError",
    "Estimator",
    "Filter",
    "FilterCollisionError",
    "FilterError",
    "FilterKeyError",
    "FilterReuseError",
    "GapError",
    "HoldLastGood",
    "Mapped",
    "MissingFinalizeKeysError",
    "MissingInitialGuessError",
    "MissingKeysError",
    "NonFiniteError",
    "Rename",
    "ResolutionError",
    "ScalarKalman",
    "Twin",
    "plot_graph",
    "print_graph",
]
