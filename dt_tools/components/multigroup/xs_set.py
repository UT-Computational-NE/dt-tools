"""Cross sections from a predicted ``XSSet``.

``xs_tools`` trains a prediction strategy whose output is an ``XSSet``: a
few-group cross-section set, keyed by the MPACT edit names, at the current
rod positions, burnup and poison inventory.  This is the adapter between
that set and :class:`~dt_tools.components.multigroup.MultigroupCrossSections`.

Two objects, because the predicted set is a context value like any other::

    from dt_tools.components.multigroup import MultigroupBalance
    from dt_tools.components.multigroup.xs_set import (
        XsSetComponent,
        XsSetCrossSections,
    )

    twin.add(XsSetComponent(strategy))                     # provides "xsset"
    twin.add(MultigroupBalance(XsSetCrossSections(2, volume=core_volume)))

The component predicts, the balance reads.  Splitting them is what keeps the
model to one prediction per sweep; a set that predicted from inside the
parameters would run the strategy once per group constant.

xs_tools is optional
--------------------

Nothing here imports it.  An ``XSSet`` is used through ``in``, ``[]`` and
``keys()``, so any mapping of name to array works and the adapter has
nothing to install.  Predicting needs ``ml_tools``, which
:func:`~dt_tools.components.ml.mltools_predict` imports on first use.
xs_tools depends on ml_tools, so installing it brings both.  Neither is on
PyPI, so install xs_tools by hand::

    pip install "xs_tools @ git+https://github.com/veracity-nuclear/xs_tools"

veracity-nuclear/xs_tools is not public: without read access to it, pip's
git clone fails and the install stops.

Names
-----

A set holds whatever it was trained to hold, under whatever names, so
:class:`XsSetNames` says which key is which.  The defaults are the MPACT
edit names (``xs_tools.utils.CORE_XS_KEYS``):

======  ===================================================================
XSTR    Transport cross section.  ``D = 1 / (3 XSTR)``.
XSRM    Removal: absorption plus out-scatter, in-group scattering excluded.
XSS     Scattering, ``XSS[from][into]`` -- the transpose of what
        :class:`MultigroupCrossSections` takes, and accepted either as a
        ``(G, G)`` matrix or flat.
NXSF    Neutron production, ``nu Sigma_f``.
CHI     Fission spectrum.
KXSF    Energy release, ``kappa Sigma_f`` in J/cm.
BB      Buckling.  Not an MPACT edit; the ``xs_tools`` readers derive it.
======  ===================================================================

Two of those are conversions rather than readings, and a set that carries
the quantity itself says so instead -- the ``xs_tools`` readers put ``D``
next to ``XSTR`` for exactly that reason::

    XsSetNames(diffusion="D", transport=None)
    XsSetNames(total="XST", removal=None)

Given a removal cross section, the total is rebuilt as removal plus the
in-group scatter.  That is the same operator either way: the loss matrix
subtracts a scattering diagonal that ``XSRM`` had already left out.

Neutron speeds are read from the set when ``XsSetNames(velocities=...)``
names them, and given at the constructor when the set does not carry them.
The core volume is not a group constant and stays a constructor argument.

Anything else the set carries
-----------------------------

A set is not limited to what the balance takes -- delayed neutron data is
the case in hand -- and :func:`xs_set_entry` reads one entry as a parameter,
so anything ``ParameterLike`` can be fed from the same predicted set::

    MultigroupKinetics(
        sections, data,
        beta_eff=xs_set_entry("BETA_EFF"),
        decay_constants=xs_set_entry("LAMBDA"),
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dt_tools.components.ml import PredictionComponent
from dt_tools.components.multigroup.cross_sections import (
    MultigroupCrossSections,
)
from dt_tools.components.parameters import (
    Function,
    Parameter,
    ParameterLike,
    as_parameter,
)
from dt_tools.core.checkpoint import _Fixed

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = [
    "XS_SET_KEY",
    "XsSetComponent",
    "XsSetCrossSections",
    "XsSetNames",
    "xs_set_entry",
    "xs_set_parameters",
]

#: Default context key holding the set, and the feature name ``xs_tools``
#: models are trained to predict.
XS_SET_KEY = "xsset"


@dataclass(frozen=True)
class XsSetNames:
    """The key each group constant is stored under in the set.

    Defaults are MPACT's.  Two quantities can be read either way round, and
    exactly one name of each pair must be given: ``diffusion`` or
    ``transport``, and ``total`` or ``removal``.  A set that carries the
    quantity itself is read directly; otherwise it is converted.

    ``kappa_fission``, ``buckling`` and ``velocities`` may be ``None`` for a
    set that does not carry them -- no energy release means the balance can
    still give *k* and the spectrum but cannot normalise to a power, no
    buckling means no leakage, and speeds may instead be given at the
    constructor.

    Raises:
        ValueError: If both or neither of a pair are named.
    """

    transport: str | None = "XSTR"
    diffusion: str | None = None
    removal: str | None = "XSRM"
    total: str | None = None
    scatter: str = "XSS"
    nu_fission: str = "NXSF"
    chi: str = "CHI"
    kappa_fission: str | None = "KXSF"
    buckling: str | None = "BB"
    velocities: str | None = None

    def __post_init__(self) -> None:
        """Check that each either-or pair has exactly one name."""
        for first, second in (
            ("diffusion", "transport"), ("total", "removal")
        ):
            named = [
                name for name in (first, second) if getattr(self, name)
            ]
            if len(named) != 1:
                raise ValueError(
                    f"name exactly one of {first} and {second}, not "
                    f"{named or 'neither'}: a set either carries the "
                    f"{first} or it is converted from the {second}"
                )


def _entry(xs_set: Any, key: str, quantity: str) -> np.ndarray:
    """Read one named array out of a predicted set.

    Args:
        xs_set: The predicted set, or any mapping of name to array.
        key: The name to read.
        quantity: What it is being read as, for the error message.

    Returns:
        The values, as floats.

    Raises:
        TypeError: If *xs_set* is not set-shaped, which usually means the
            strategy predicted a number where a set was expected.
        KeyError: If the set does not carry *key*.
    """
    if not _is_set(xs_set):
        raise TypeError(
            f"expected a cross-section set to read {quantity} from, got "
            f"{type(xs_set).__name__}. An xs_tools XSSet, or any mapping of "
            "cross-section name to array, will do"
        )
    if key not in xs_set:
        raise KeyError(
            f"the cross-section set has no {key!r} to use as {quantity}; it "
            f"holds {sorted(xs_set.keys())}. Rename it with XsSetNames("
            f"{quantity}=...)"
        )
    return np.asarray(xs_set[key], dtype=float)


def _is_set(value: Any) -> bool:
    """Whether *value* can be read as a cross-section set."""
    return hasattr(value, "keys") and hasattr(value, "__getitem__")


def _scatter(xs_set: Any, names: XsSetNames) -> np.ndarray:
    """The scattering matrix, transposed into the library's convention.

    ``xs_tools`` stores ``XSS[from][into]`` and may store it flat;
    :class:`MultigroupCrossSections` takes ``scatter[into][from]``.

    Raises:
        ValueError: If a flat matrix is not a perfect square.
    """
    values = _entry(xs_set, names.scatter, "scatter")
    if values.ndim == 1:
        groups = int(round(float(np.sqrt(values.size))))
        if groups * groups != values.size:
            raise ValueError(
                f"{names.scatter} has {values.size} values, which is not a "
                "square matrix, so the group count cannot be recovered"
            )
        values = values.reshape(groups, groups)
    return values.T


def _total(xs_set: Any, names: XsSetNames) -> np.ndarray:
    """Total cross section, read or rebuilt from the removal."""
    if names.total:
        return _entry(xs_set, names.total, "total")
    removal = _entry(xs_set, names.removal, "removal")
    return removal + np.diagonal(_scatter(xs_set, names))


def _diffusion(xs_set: Any, names: XsSetNames) -> np.ndarray:
    """Diffusion coefficient, read or converted from the transport.

    Raises:
        ValueError: If a transport cross section is not positive, which
            would put a pole in ``D``.
    """
    if names.diffusion:
        return _entry(xs_set, names.diffusion, "diffusion")
    transport = _entry(xs_set, names.transport, "transport")
    if np.any(transport <= 0.0):
        raise ValueError(
            f"every {names.transport} must be > 0 to give a diffusion "
            f"coefficient, got {transport.tolist()}"
        )
    return 1.0 / (3.0 * transport)


def xs_set_entry(name: str, key: str = XS_SET_KEY) -> Parameter:
    """One named entry of the set, as a parameter.

    For everything the balance does not take.  A set carries whatever it was
    trained to carry -- delayed neutron data next to the group constants, for
    instance -- and this reads any of it wherever a
    :class:`~dt_tools.components.parameters.Parameter` is accepted::

        MultigroupKinetics(sections, data,
                           beta_eff=xs_set_entry("BETA_EFF"))

    Args:
        name: The entry's name inside the set.
        key: Context key the set is published under.

    Returns:
        A parameter reading that entry, declaring the set as its dependency.
    """
    return Function(lambda ctx: _entry(ctx[key], name, name), {key})


def xs_set_parameters(
    key: str = XS_SET_KEY,
    names: XsSetNames = XsSetNames(),
    *,
    extra_absorption: ParameterLike | None = None,
) -> dict[str, Parameter | None]:
    """Group constants that read a predicted set out of the context.

    The pieces, so that a set can be built with any of them overridden::

        parameters = xs_set_parameters()
        parameters["buckling"] = Interpolated("rod_position", ...)
        MultigroupCrossSections(2, **parameters, volume=core_volume)

    :class:`XsSetCrossSections` is the same thing without the overriding.

    Args:
        key: Context key the set is published under.
        names: What each group constant is called inside the set.
        extra_absorption: Added to the total cross section, per group or as
            one number.  For a model trained *without* a poison whose
            inventory the twin tracks separately -- the ``xs_tools`` readers
            subtract Xe-135 and Sm-149 out of ``XSRM`` for exactly that
            reason, leaving them to be added back at run time.

    Returns:
        Keyword arguments for :class:`MultigroupCrossSections`:  ``total``,
        ``scatter``, ``nu_fission``, ``chi``, ``diffusion``, ``buckling``,
        ``kappa_fission`` and ``velocities``.  The last two are ``None``
        when *names* says the set does not carry them.
    """
    depends = {key}
    if extra_absorption is None:
        total: Parameter = Function(
            lambda ctx: _total(ctx[key], names), depends
        )
    else:
        extra = as_parameter(extra_absorption)
        total = Function(
            lambda ctx: _total(ctx[key], names) + np.asarray(
                extra(ctx), dtype=float
            ),
            depends | set(extra.depends_on),
        )

    return {
        "total": total,
        "scatter": Function(lambda ctx: _scatter(ctx[key], names), depends),
        "nu_fission": Function(
            lambda ctx: _entry(ctx[key], names.nu_fission, "nu_fission"),
            depends,
        ),
        "chi": Function(
            lambda ctx: _entry(ctx[key], names.chi, "chi"), depends
        ),
        "diffusion": Function(lambda ctx: _diffusion(ctx[key], names), depends),
        "buckling": (
            as_parameter(0.0)
            if names.buckling is None
            else Function(
                lambda ctx: _entry(ctx[key], names.buckling, "buckling"),
                depends,
            )
        ),
        "kappa_fission": (
            None
            if names.kappa_fission is None
            else Function(
                lambda ctx: _entry(
                    ctx[key], names.kappa_fission, "kappa_fission"
                ),
                depends,
            )
        ),
        "velocities": (
            None
            if names.velocities is None
            else Function(
                lambda ctx: _entry(ctx[key], names.velocities, "velocities"),
                depends,
            )
        ),
    }


class XsSetCrossSections(MultigroupCrossSections):
    """Group constants taken from a set in the context.

    Every constant is read at evaluation time, so a model that predicts a
    new set each sweep gets new cross sections each sweep, and the resolver
    sees the one dependency: the key the set arrives under.

    Args:
        groups: Number of energy groups.  Given rather than read off the
            set, because the set does not exist until the model has run.
        key: Context key the set is published under, which is
            :class:`XsSetComponent`'s ``key``.
        names: What each group constant is called inside the set.
        velocities: Neutron speed per group, cm/s, for a set that does not
            carry them.  Needed only by
            :class:`~dt_tools.components.multigroup.MultigroupKinetics`.
            A set that does carry them names them in *names* instead.
        volume: Volume the flux fills, cm^3.  Left at one, powers are
            densities.
        extra_absorption: Added to the total cross section -- see
            :func:`xs_set_parameters`.
        name: For error messages and ``repr``.

    Raises:
        ValueError: If speeds are given both here and in *names*.
    """

    key = _Fixed("Context key the set is published under.")
    names = _Fixed("What each group constant is called inside the set.")

    def __init__(  # pylint: disable=too-many-arguments
        self,
        groups: int,
        *,
        key: str = XS_SET_KEY,
        names: XsSetNames = XsSetNames(),
        velocities: ParameterLike | None = None,
        volume: ParameterLike = 1.0,
        extra_absorption: ParameterLike | None = None,
        name: str = "xs_set",
    ) -> None:
        parameters = xs_set_parameters(
            key, names, extra_absorption=extra_absorption
        )
        if velocities is not None:
            if parameters["velocities"] is not None:
                raise ValueError(
                    f"names.velocities is {names.velocities!r}, so the set "
                    "carries the neutron speeds; do not also pass "
                    "velocities="
                )
            parameters["velocities"] = as_parameter(velocities)
        super().__init__(groups, volume=volume, name=name, **parameters)
        self._key = key
        self._names = names

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"XsSetCrossSections(groups={self.groups}, key={self.key!r}, "
            f"name={self.name!r}, depends_on={sorted(self.depends_on)!r})"
        )


class XsSetComponent(PredictionComponent):
    """A trained strategy that predicts a cross-section set.

    :class:`~dt_tools.components.ml.PredictionComponent` unwraps a size-one
    prediction to a float, which is right for a reactivity worth and wrong
    for a set.  This publishes the set itself, unconverted, and checks that
    what came back can be read as one -- otherwise the failure surfaces
    later, inside the balance, as a missing cross section.

    Args:
        strategy: A trained prediction strategy.
        name: Component name.
        key: Which predicted feature is the set.  Inferred when the
            strategy predicts only one thing.
        predict: The prediction seam -- see
            :class:`~dt_tools.components.ml.PredictionComponent`.

    Raises:
        ValueError: If *key* is not one of the predicted features, or if it
            was left out and the strategy predicts more than one.
    """

    configuration_attrs = ("key", "predict")

    def __init__(
        self,
        strategy: Any,
        *,
        name: str = "cross_sections",
        key: str | None = None,
        predict: Any = None,
    ) -> None:
        super().__init__(strategy, name=name, predict=predict)
        if key is None:
            if len(self.output_names) != 1:
                raise ValueError(
                    f"{name}: the strategy predicts "
                    f"{list(self.output_names)}; say which of them is the "
                    "cross-section set with key="
                )
            key = self.output_names[0]
        elif key not in self.output_names:
            raise ValueError(
                f"{name}: the strategy does not predict {key!r}, only "
                f"{list(self.output_names)}"
            )
        self.key = key

    def _write(self, ctx: Any, name: str, value: Any) -> None:
        """Publish the set as it came back, and anything else as a number.

        Raises:
            TypeError: If the strategy returned something that cannot be
                read as a cross-section set.
        """
        if name != self.key:
            super()._write(ctx, name, value)
            return
        if not _is_set(value):
            raise TypeError(
                f"{self.name}: the strategy predicted "
                f"{type(value).__name__} for {name!r}, which cannot be read "
                "as a cross-section set. An xs_tools XSSet, or any mapping "
                "of cross-section name to array, will do"
            )
        ctx[name] = value

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"XsSetComponent(name={self.name!r}, "
            f"strategy={type(self.strategy).__name__}, "
            f"requires={sorted(self.requires)!r}, key={self.key!r})"
        )
