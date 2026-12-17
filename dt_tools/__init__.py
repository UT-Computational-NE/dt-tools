"""dt_tools - Digital Twin Tools for plug-and-play component-based simulation."""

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


def __getattr__(name: str) -> str:
    """``__version__``, read from the installed metadata on first use.

    The package is installed as reactor-dt-tools (ADR 0003), so that is the
    distribution whose metadata is read. setuptools-scm derives the version
    from git tags at build time (ADR 0002), so no file holds it, and a bare
    source tree has no installed metadata. Importing importlib.metadata
    doubles the time ``import dt_tools`` takes, so it waits until the version
    is read.
    """
    if name != "__version__":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib.metadata import PackageNotFoundError, version

    try:
        value = version("reactor-dt-tools")
    except PackageNotFoundError:
        value = "0+unknown"
    globals()["__version__"] = value
    return value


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
