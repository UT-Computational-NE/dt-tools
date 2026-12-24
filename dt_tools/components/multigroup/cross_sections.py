"""The group constants, any of which may depend on the model state."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dt_tools.components.multigroup.operators import _Operators
from dt_tools.components.multigroup.shapes import (
    _broadcast,
    _matrix,
    _vector,
)
from dt_tools.components.parameters import ParameterLike, as_parameter
from dt_tools.core.checkpoint import Checkpointable

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


# Eleven attributes, each one physical quantity of the group structure.
# There is no grouping of them that is not arbitrary.
class MultigroupCrossSections(Checkpointable):  # pylint: disable=too-many-instance-attributes
    """The group constants, any of which may depend on the state.

    Scattering is given as a full matrix with ``scatter[g][g_from]`` the cross
    section for scattering **from** ``g_from`` **into** ``g``.  In-group
    scattering belongs on the diagonal: it cancels against the total cross
    section there, so including it is harmless and leaving it out is also
    consistent, as long as the total is treated the same way.

    Buckling is a plain :class:`~dt_tools.components.parameters.Parameter`
    rather than a
    :class:`~dt_tools.components.xs.CrossSection`, deliberately: it is
    sign-agnostic, because a reflector-dominated configuration can carry a
    negative :math:`B^2` and a non-negativity check would reject it.  The
    balance is still validated -- absorption plus leakage must be positive in
    every group, or the loss operator is not invertible.

    Example:
        A two-group set whose buckling follows a rod position::

            MultigroupCrossSections(
                groups=2,
                total=[0.53, 1.20],
                scatter=[[0.50, 0.00], [0.02, 1.10]],
                nu_fission=[0.005, 0.15],
                chi=[1.0, 0.0],
                diffusion=[1.4, 0.4],
                buckling=Interpolated("rod_position", [0.0, 1.0],
                                      [2.6e-3, 3.4e-3]),
                velocities=[1.0e7, 2.2e5],
            )

    Args:
        groups: Number of energy groups, *G*.  Given rather than inferred,
            because a state-dependent parameter has no width until it is
            evaluated.
        total: Total cross section per group, 1/cm.
        scatter: ``(G, G)`` scattering matrix, into-from.
        nu_fission: Neutron production per unit flux, 1/cm.
        chi: Prompt fission spectrum.  Renormalised to sum to one on every
            evaluation, so relative values are fine.
        diffusion: Diffusion coefficient, cm.  Scalar or per group.
        buckling: Geometric buckling, 1/cm^2.  Scalar or per group.
        velocities: Neutron speed per group, cm/s.  Needed only by
            :class:`MultigroupKinetics`; the steady balance ignores it.
        kappa_fission: Energy release per unit flux, per group -- the
            product of the fission cross section and the energy per fission.
            This is the only thing that converts a flux into a power, so it
            is needed by anything that constrains or reports one, and may be
            left out of a set used purely for *k* and the spectrum.
        volume: Volume the flux is taken to fill.  Left at one, powers are
            power *densities*, which is the honest reading rather than a
            hidden assumption about geometry.
        name: For error messages and ``repr``.

    Raises:
        ValueError: If *groups* is less than one.
        TypeError: If a parameter is not a number, sequence, callable or
            :class:`~dt_tools.components.parameters.Parameter`.
    """

    configuration_attrs = (
        "groups", "total", "scatter", "nu_fission", "chi", "diffusion",
        "buckling", "velocities", "kappa_fission", "volume", "name",
    )

    def __init__(  # pylint: disable=too-many-arguments
        self,
        groups: int,
        *,
        total: ParameterLike,
        scatter: ParameterLike,
        nu_fission: ParameterLike,
        chi: ParameterLike,
        diffusion: ParameterLike = 0.0,
        buckling: ParameterLike = 0.0,
        velocities: ParameterLike | None = None,
        kappa_fission: ParameterLike | None = None,
        volume: ParameterLike = 1.0,
        name: str = "",
    ) -> None:
        if int(groups) < 1:
            raise ValueError(f"needs at least one group, got {groups}")
        self.groups = int(groups)
        self.name = name
        self.total = as_parameter(total)
        self.scatter = as_parameter(scatter)
        self.nu_fission = as_parameter(nu_fission)
        self.chi = as_parameter(chi)
        self.diffusion = as_parameter(diffusion)
        self.buckling = as_parameter(buckling)
        self.velocities = (
            None if velocities is None else as_parameter(velocities)
        )
        self.kappa_fission = (
            None if kappa_fission is None else as_parameter(kappa_fission)
        )
        self.volume = as_parameter(volume)

    @property
    def _label(self) -> str:
        """A name for error messages, even when none was given."""
        return self.name or "cross sections"

    @property
    def depends_on(self) -> frozenset[str]:
        """Context keys any of the parameters read.

        The union, empty when everything is constant.  Whatever is here is
        folded into the owning component's ``requires``, so the resolver
        checks it rather than trusting it.
        """
        keys: frozenset[str] = frozenset()
        for parameter in (
            self.total,
            self.scatter,
            self.nu_fission,
            self.chi,
            self.diffusion,
            self.buckling,
            self.volume,
        ):
            keys = keys | parameter.depends_on
        if self.velocities is not None:
            keys = keys | self.velocities.depends_on
        if self.kappa_fission is not None:
            keys = keys | self.kappa_fission.depends_on
        return keys

    def evaluate(self, ctx: Mapping[str, Any]) -> "_Operators":
        """Evaluate every parameter and assemble the operators.

        Args:
            ctx: The model state.

        Returns:
            The loss and production operators, validated.

        Raises:
            KeyError: If *ctx* omits a key the parameters declared.  Caught
                here so the message names the cross section set rather than
                surfacing from inside one of them.
            ValueError: If a value is unphysical or the wrong shape.
        """
        # Membership rather than set(ctx): a Context is mapping-shaped but
        # this must also accept a plain dict and the read-only view handed
        # to finalize_step.
        missing = sorted(key for key in self.depends_on if key not in ctx)
        if missing:
            raise KeyError(
                f"{self._label} need {missing}, which the given state does "
                "not provide"
            )

        groups = self.groups
        total = _vector("total", self.total(ctx), groups)
        scatter = _matrix("scatter", self.scatter(ctx), groups)
        nu_fission = _vector("nu_fission", self.nu_fission(ctx), groups)
        chi = _vector("chi", self.chi(ctx), groups)
        diffusion = _broadcast("diffusion", self.diffusion(ctx), groups)
        buckling = _broadcast("buckling", self.buckling(ctx), groups)
        velocities = (
            None
            if self.velocities is None
            else _vector("velocities", self.velocities(ctx), groups)
        )
        kappa_fission = (
            None
            if self.kappa_fission is None
            else _vector("kappa_fission", self.kappa_fission(ctx), groups)
        )
        volume = float(self.volume(ctx))

        non_negative = [
            ("total", total),
            ("scatter", scatter),
            ("nu_fission", nu_fission),
            ("chi", chi),
            ("diffusion", diffusion),
        ]
        if kappa_fission is not None:
            non_negative.append(("kappa_fission", kappa_fission))
        for label, values in non_negative:
            if np.any(values < 0.0):
                raise ValueError(
                    f"{self._label}: every entry of {label} must be >= 0, "
                    f"got {values.tolist()}"
                )
        if velocities is not None and np.any(velocities <= 0.0):
            raise ValueError(
                f"{self._label}: every neutron speed must be > 0, got "
                f"{velocities.tolist()}"
            )
        if volume <= 0.0:
            raise ValueError(
                f"{self._label}: volume must be > 0, got {volume}"
            )
        if chi.sum() <= 0.0:
            raise ValueError(
                f"{self._label}: chi sums to {chi.sum():.6g}; the fission "
                "spectrum has to put neutrons somewhere"
            )

        # Column sums are the total scattering out of a group, so this is
        # the absorption that the total cross section implies.
        absorption = total - scatter.sum(axis=0)
        leakage = diffusion * buckling
        removal = absorption + leakage
        if np.any(removal <= 0.0):
            bad = [int(g) for g in np.flatnonzero(removal <= 0.0)]
            raise ValueError(
                f"{self._label}: absorption + leakage must be > 0 in every "
                f"group or the balance has no solution, but group(s) {bad} "
                f"give {removal.tolist()} (absorption {absorption.tolist()}, "
                f"leakage {leakage.tolist()}). Either out-scatter exceeds the "
                "total cross section, or a negative buckling has cancelled "
                "the absorption."
            )

        return _Operators(
            loss=np.diag(total + leakage) - scatter,
            production=np.outer(chi / chi.sum(), nu_fission),
            chi=chi / chi.sum(),
            nu_fission=nu_fission,
            absorption=absorption,
            leakage=leakage,
            velocities=velocities,
            kappa_fission=kappa_fission,
            volume=volume,
        )

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"MultigroupCrossSections(groups={self.groups}, "
            f"name={self.name!r}, depends_on={sorted(self.depends_on)!r})"
        )
