"""Generalised Bateman solver for nuclide inventory components.

A nuclide inventory obeys

.. math::

    \\frac{dN}{dt} = A(\\text{ctx})\\,N + S(\\text{ctx})

where *A* collects removal (decay plus neutron absorption) on the diagonal
and production from parents off it, and *S* is an external source such as a
fission yield.  Xenon/samarium poisoning and target/product activation are
both this equation; they differ only in how *A* and *S* are assembled.

This module provides that structure once:

* :class:`DecayChain` -- a declarative chain (nuclides plus transitions)
  that builds *A* and *S* for a given flux.  Pure data and arithmetic, with
  no dependency on the component framework, so it can be tested and used on
  its own.
* :class:`BatemanComponent` -- the abstract component.  It owns the
  inventory vector, advances it once per step in :meth:`finalize_step`, and
  publishes the concentrations in :meth:`execute`.  Subclasses supply *A*
  and *S* through hooks, so a model whose matrix is not a simple chain
  (temperature-dependent cross sections, say) is still supported.
* :class:`ChainBatemanComponent` -- the common case, wiring a
  :class:`DecayChain` to a flux key from the context.

**Why the inventory is component state, not context state.**  The solve
reads the flux *at the end of the step*, after the coupled group has
converged, and writes the result into the component.  That keeps ``execute``
repeatable, which the Gauss-Seidel iteration requires: a component that
advanced its inventory inside ``execute`` would take one burnup step per
sweep, so the answer would depend on the iteration count.

**Positivity.**  With a physical chain, *A* is a Metzler matrix -- removal
is negative on the diagonal, production is non-negative off it -- so
``I - dt*A`` is an M-matrix for any ``dt > 0`` and its inverse is
non-negative.  A non-negative inventory therefore stays non-negative at any
step size, with no clipping.  :class:`DecayChain` enforces the sign
conventions that make this hold; a subclass that overrides
:meth:`BatemanComponent.transition_matrix` directly takes on that
responsibility itself.

Requires numpy, which core ``dt_tools`` does not::

    pip install "reactor-dt-tools[physics]"
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dt_tools.components.xs import CrossSection, as_cross_section
from dt_tools.core.checkpoint import Checkpointable, _Fixed
from dt_tools.core.component import Component

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = [
    "BatemanComponent",
    "ChainBatemanComponent",
    "DecayChain",
    "Nuclide",
    "Transition",
]


# ======================================================================
# Chain specification
# ======================================================================


@dataclass(frozen=True)
class Nuclide:
    """One species in a chain.

    Attributes:
        name: Identifier, unique within a chain.  Also names the context
            key the inventory is published under.
        decay_constant: Radioactive decay constant, 1/s.
        absorption_xs: Neutron absorption cross section, as a number or a
            :class:`~dt_tools.components.xs.CrossSection` that depends on
            the model state.  Multiplied by the flux to give a removal rate
            in 1/s, so its units are whatever makes that true -- cm^2 for a
            microscopic cross section against a flux in n/cm^2/s.
        fission_yield: Atoms produced per fission.  Contributes to the
            source term as ``fission_yield * fission_xs * flux``, using the
            chain's ``fission_xs``.
    """

    name: str
    decay_constant: float = 0.0
    absorption_xs: float | CrossSection = 0.0
    fission_yield: float = 0.0


@dataclass(frozen=True)
class Transition:
    """Production of one nuclide from another.

    Attributes:
        parent: Name of the nuclide being removed.
        daughter: Name of the nuclide being produced.
        branching: Fraction of the parent's removals through this mode that
            yield the daughter.  In [0, 1].
        mode: ``"decay"`` to drive the transition at the parent's decay
            constant, ``"capture"`` to drive it at the parent's absorption
            rate.  The distinction matters because only the capture channel
            scales with flux.
    """

    parent: str
    daughter: str
    branching: float = 1.0
    mode: str = "decay"

    MODES = ("decay", "capture")


class DecayChain(Checkpointable):
    """A nuclide chain that assembles Bateman matrices.

    Validates the specification up front so that a typo surfaces at
    construction rather than as a quietly wrong inventory: names must be
    unique, transitions must reference known nuclides, branching ratios must
    lie in [0, 1], and the branchings out of a parent through one mode must
    not exceed 1.

    Cross sections may be numbers or
    :class:`~dt_tools.components.xs.CrossSection` objects that read the
    model state.  Whatever those read is collected into :attr:`depends_on`
    and reaches the resolver through the owning component, so a chain whose
    cross sections need a fuel temperature says so without anyone wiring it
    up by hand.

    Example:
        The iodine/xenon pair, with iodine fed by fission and xenon fed both
        by fission directly and by iodine decay::

            chain = DecayChain(
                [Nuclide("iodine", decay_constant=2.925e-5, fission_yield=0.061),
                 Nuclide("xenon", decay_constant=2.1067e-5,
                         absorption_xs=2.5e-18, fission_yield=0.003)],
                [Transition("iodine", "xenon")],
                fission_xs=0.13,
            )

    Args:
        nuclides: Species in the chain.  Order fixes the vector order.
        transitions: Parent-to-daughter links.
        fission_xs: Macroscopic fission cross section multiplying every
            ``fission_yield`` in the source term.  May itself depend on the
            state -- it tracks fuel composition.

    Raises:
        ValueError: If the specification is inconsistent.
        TypeError: If a cross section is neither a number nor a
            :class:`~dt_tools.components.xs.CrossSection`.
    """

    configuration_attrs = ("transitions", "fission_xs")

    nuclides = _Fixed("Species in the chain, in vector order.")

    def __init__(
        self,
        nuclides: Sequence[Nuclide],
        transitions: Iterable[Transition] = (),
        *,
        fission_xs: float | CrossSection = 0.0,
    ) -> None:
        self._nuclides = tuple(nuclides)
        self.transitions = tuple(transitions)
        self.fission_xs = self._coerce_xs(fission_xs, "fission_xs")
        self._absorption = tuple(
            self._coerce_xs(n.absorption_xs, f"{n.name!r}: absorption_xs")
            for n in self.nuclides
        )
        self._index = {n.name: i for i, n in enumerate(self.nuclides)}
        self._validate()

    @staticmethod
    def _coerce_xs(value: float | CrossSection, what: str) -> CrossSection:
        """Coerce a cross section, naming *what* failed if it is invalid.

        The underlying error knows the value but not which nuclide carried
        it, and in a chain of six that is the part worth reporting.
        """
        try:
            return as_cross_section(value)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"{what} is invalid: {exc}") from None

    def _validate(self) -> None:
        """Reject chains that could not produce a meaningful inventory."""
        if not self.nuclides:
            raise ValueError("DecayChain needs at least one nuclide")

        seen: set[str] = set()
        for n in self.nuclides:
            if n.name in seen:
                raise ValueError(f"duplicate nuclide name: {n.name!r}")
            seen.add(n.name)
            if n.decay_constant < 0:
                raise ValueError(
                    f"{n.name!r}: decay_constant must be >= 0, "
                    f"got {n.decay_constant}"
                )

        # Branching out of a parent through one mode cannot exceed unity.
        # Accumulated per (parent, mode) because the decay and capture
        # channels are independent removal paths.
        outflow: dict[tuple[str, str], float] = {}
        for t in self.transitions:
            if t.mode not in Transition.MODES:
                raise ValueError(
                    f"unknown transition mode {t.mode!r}; "
                    f"expected one of {Transition.MODES}"
                )
            for role, nuclide in (("parent", t.parent), ("daughter", t.daughter)):
                if nuclide not in self._index:
                    raise ValueError(
                        f"transition {t.parent!r} -> {t.daughter!r} names an "
                        f"unknown {role} {nuclide!r}; "
                        f"known nuclides are {sorted(self._index)}"
                    )
            if not 0.0 <= t.branching <= 1.0:
                raise ValueError(
                    f"transition {t.parent!r} -> {t.daughter!r}: branching "
                    f"must be in [0, 1], got {t.branching}"
                )
            key = (t.parent, t.mode)
            outflow[key] = outflow.get(key, 0.0) + t.branching

        for (parent, mode), total in sorted(outflow.items()):
            if total > 1.0 + 1e-12:
                raise ValueError(
                    f"{parent!r}: {mode} branchings sum to {total}, which "
                    "exceeds 1 -- more of the parent leaves than is removed"
                )

    @property
    def names(self) -> tuple[str, ...]:
        """Nuclide names, in vector order."""
        return tuple(n.name for n in self.nuclides)

    @property
    def depends_on(self) -> frozenset[str]:
        """Context keys the cross sections read.

        The union over every absorption cross section and the fission cross
        section.  Empty for a chain of constants.
        """
        keys: frozenset[str] = self.fission_xs.depends_on
        for xs in self._absorption:
            keys = keys | xs.depends_on
        return keys

    def __len__(self) -> int:
        """Number of nuclides in the chain."""
        return len(self.nuclides)

    def _state(self, ctx: Mapping[str, Any] | None) -> Mapping[str, Any]:
        """Check *ctx* supplies every key the cross sections declared.

        Raises:
            KeyError: If a declared key is absent.  Catching it here names
                the chain's requirement, rather than surfacing as a bare
                KeyError from inside a cross section.
        """
        state = {} if ctx is None else ctx
        missing = self.depends_on - set(state)
        if missing:
            raise KeyError(
                f"cross sections in this chain need {sorted(missing)}, "
                f"which the given state does not provide"
            )
        return state

    def absorption_rate(
        self, index: int, flux: float, ctx: Mapping[str, Any] | None = None
    ) -> float:
        """Absorption rate of one nuclide, 1/s.

        Args:
            index: Position in the chain.
            flux: Neutron flux.
            ctx: State for any state-dependent cross section.

        Returns:
            ``sigma_a * flux``.

        Raises:
            KeyError: If *ctx* omits a key the cross sections declared.
        """
        return self._absorption[index](self._state(ctx)) * flux

    def removal_rate(
        self, index: int, flux: float, ctx: Mapping[str, Any] | None = None
    ) -> float:
        """Total removal rate of one nuclide, 1/s: decay plus absorption.

        Args:
            index: Position in the chain.
            flux: Neutron flux.
            ctx: State for any state-dependent cross section.

        Returns:
            ``decay_constant + sigma_a * flux``.

        Raises:
            KeyError: If *ctx* omits a key the cross sections declared.
        """
        return self.nuclides[index].decay_constant + self.absorption_rate(
            index, flux, ctx
        )

    def matrix(
        self, flux: float = 0.0, ctx: Mapping[str, Any] | None = None
    ) -> np.ndarray:
        """Transition matrix *A* at *flux*.

        Removal appears on the diagonal as ``-(decay + absorption * flux)``;
        production appears off it, at row *daughter*, column *parent*.

        Args:
            flux: Neutron flux driving the capture channels.
            ctx: State for any state-dependent cross section.  Required
                only if :attr:`depends_on` is non-empty.

        Returns:
            An ``(n, n)`` array.

        Raises:
            KeyError: If *ctx* omits a key the cross sections declared.
        """
        state = self._state(ctx)
        n = len(self.nuclides)
        A = np.zeros((n, n), dtype=float)
        absorption = [xs(state) * flux for xs in self._absorption]
        for i, nuc in enumerate(self.nuclides):
            A[i, i] = -(nuc.decay_constant + absorption[i])
        for t in self.transitions:
            parent_i = self._index[t.parent]
            driver = (
                self.nuclides[parent_i].decay_constant
                if t.mode == "decay"
                else absorption[parent_i]
            )
            A[self._index[t.daughter], parent_i] += t.branching * driver
        return A

    def source(
        self, flux: float = 0.0, ctx: Mapping[str, Any] | None = None
    ) -> np.ndarray:
        """External source vector *S* at *flux*.

        Args:
            flux: Neutron flux driving fission.
            ctx: State for a state-dependent fission cross section.

        Returns:
            An ``(n,)`` array of ``fission_yield * fission_xs * flux``.

        Raises:
            KeyError: If *ctx* omits a key the cross sections declared.
        """
        sigma_f = self.fission_xs(self._state(ctx))
        return np.array(
            [n.fission_yield * sigma_f * flux for n in self.nuclides],
            dtype=float,
        )

    def macroscopic_absorption(
        self,
        inventory: Sequence[float],
        ctx: Mapping[str, Any] | None = None,
    ) -> float:
        """Total absorption of the chain, ``sum(sigma_a_i * N_i)``.

        The quantity a poison worth is built from.  Provided so a model does
        not restate the cross sections it already declared -- two copies of
        a number are two things to keep in step, and the copy is the one
        that goes stale.

        Args:
            inventory: Atom densities in nuclide order.
            ctx: State for any state-dependent cross section.

        Returns:
            The summed macroscopic absorption, in the units implied by the
            cross sections and the inventory.

        Raises:
            ValueError: If *inventory* is the wrong length.
            KeyError: If *ctx* omits a key the cross sections declared.
        """
        if len(inventory) != len(self.nuclides):
            raise ValueError(
                f"inventory has {len(inventory)} entries but the chain has "
                f"{len(self.nuclides)} nuclides {list(self.names)!r}"
            )
        state = self._state(ctx)
        return float(
            sum(xs(state) * n for xs, n in zip(self._absorption, inventory))
        )

    def equilibrium(
        self, flux: float, ctx: Mapping[str, Any] | None = None
    ) -> np.ndarray:
        """Steady-state inventory at a constant *flux*.

        Solves ``A N + S = 0``.  Useful for starting a model already at
        equilibrium, so a transient shows the response to the change under
        study rather than the approach to steady state on top of it.

        Args:
            flux: The constant flux to equilibrate against.
            ctx: State for any state-dependent cross section.

        Returns:
            An ``(n,)`` array, the inventory at which the chain is stationary.

        Raises:
            ValueError: If any nuclide has no removal path at this flux, so
                that no finite equilibrium exists.  A stable nuclide whose
                only removal is absorption has none at zero flux, and one
                that is genuinely stable never has one.
            KeyError: If *ctx* omits a key the cross sections declared.
        """
        state = self._state(ctx)
        stuck = [
            n.name
            for i, n in enumerate(self.nuclides)
            if n.decay_constant + self._absorption[i](state) * flux <= 0.0
        ]
        if stuck:
            raise ValueError(
                f"no equilibrium at flux={flux}: {stuck} have no removal "
                "path, so they accumulate without bound"
            )
        return np.linalg.solve(-self.matrix(flux, state), self.source(flux, state))

    def __repr__(self) -> str:
        """Return a string representation of the chain."""
        return (
            f"DecayChain(nuclides={list(self.names)!r}, "
            f"transitions={len(self.transitions)})"
        )


# ======================================================================
# Components
# ======================================================================


class BatemanComponent(Component):
    """Abstract component holding a nuclide inventory.

    Advances ``dN/dt = A*N + S`` by implicit Euler once per step and
    publishes the inventory to the context each sweep.  Subclasses supply
    the matrix through :meth:`transition_matrix`, and a source through
    :meth:`source_vector` if there is one.

    Implicit Euler is used rather than an explicit scheme because a decay
    chain is stiff whenever its constants span orders of magnitude -- as
    iodine and xenon do -- and an explicit step would be limited to the
    fastest of them.  Being unconditionally stable *and* positivity
    preserving here, it puts no stability limit on the step size.

    Subclasses must still define ``name``.  To publish derived quantities
    (a reactivity worth, an activity), list them in ``derived_provides`` and
    write them in :meth:`write_derived`.

    Example:
        >>> class Xenon(ChainBatemanComponent):
        ...     name = "xenon"
        ...     derived_provides = {"rho_xenon"}
        ...
        ...     def write_derived(self, ctx):
        ...         ctx["rho_xenon"] = -1.0e-18 * self.inventory_of("xenon")

    Args:
        nuclide_names: Names in vector order.  Each is published as
            ``f"{key_prefix}{name}"``.
        initial: Starting inventory.  A mapping from name to value, a
            sequence in vector order, or None for all zeros.
        key_prefix: Prefix for the published concentration keys.
        dt_key: Context key holding the step size in seconds.

    Raises:
        ValueError: If *initial* does not match *nuclide_names*.
    """

    state_attrs = ("_N",)
    configuration_attrs = ("dt_key",)

    nuclide_names = _Fixed("Nuclide names, in vector order.")
    key_prefix = _Fixed("Prefix of the published concentration keys.")

    #: Keys written by :meth:`write_derived`.  Override in a subclass.
    derived_provides: set[str] = frozenset()

    def __init__(
        self,
        nuclide_names: Sequence[str],
        initial: Mapping[str, float] | Sequence[float] | None = None,
        *,
        key_prefix: str = "n_",
        dt_key: str = "dt",
    ) -> None:
        self._nuclide_names = tuple(nuclide_names)
        if not self.nuclide_names:
            raise ValueError("a Bateman component needs at least one nuclide")
        if len(set(self.nuclide_names)) != len(self.nuclide_names):
            raise ValueError(
                f"duplicate nuclide names: {list(self.nuclide_names)!r}"
            )
        self._key_prefix = key_prefix
        self.dt_key = dt_key
        self._keys = tuple(f"{key_prefix}{n}" for n in self.nuclide_names)
        self._index = {n: i for i, n in enumerate(self.nuclide_names)}
        self._N = self._coerce_initial(initial)

    def _coerce_initial(
        self, initial: Mapping[str, float] | Sequence[float] | None
    ) -> np.ndarray:
        """Normalise *initial* to a vector in nuclide order."""
        n = len(self.nuclide_names)
        if initial is None:
            return np.zeros(n, dtype=float)
        if isinstance(initial, Mapping):
            unknown = set(initial) - set(self.nuclide_names)
            if unknown:
                raise ValueError(
                    f"initial inventory names unknown nuclides "
                    f"{sorted(unknown)}; expected among "
                    f"{list(self.nuclide_names)!r}"
                )
            return np.array(
                [float(initial.get(name, 0.0)) for name in self.nuclide_names],
                dtype=float,
            )
        vec = np.asarray(initial, dtype=float).ravel()
        if vec.size != n:
            raise ValueError(
                f"initial inventory has {vec.size} entries but the chain has "
                f"{n} nuclides {list(self.nuclide_names)!r}"
            )
        return vec.copy()

    # -- Component contract ------------------------------------------

    @property
    def requires(self) -> set[str]:
        """No sweep-time inputs: the flux is read at finalize time."""
        return set()

    @property
    def provides(self) -> set[str]:
        """Concentration keys, plus whatever the subclass derives."""
        return set(self._keys) | set(self.derived_provides)

    @property
    def driver_keys(self) -> set[str]:
        """Extra context keys read by :meth:`finalize_step`.

        Override to declare whatever the matrix and source depend on --
        typically a flux, and a power or temperature if the cross sections
        respond to them.
        """
        return set()

    @property
    def finalizes_from(self) -> set[str]:
        """The step size plus the subclass's drivers."""
        return {self.dt_key} | set(self.driver_keys)

    def execute(self, ctx: Any) -> None:
        """Publish the current inventory, then any derived quantities.

        Pure by construction: it reports the inventory the last
        :meth:`finalize_step` produced and does not advance it, so it is
        safe to call once per Gauss-Seidel sweep.
        """
        for key, value in zip(self._keys, self._N):
            ctx[key] = float(value)
        self.write_derived(ctx)

    # ctx is unused in the default no-op, but names the interface
    # subclasses override against.
    def write_derived(self, ctx: Any) -> None:  # pylint: disable=unused-argument
        """Write the keys named in ``derived_provides``.

        Called at the end of :meth:`execute`, so the concentrations are
        already in the context.  Must be as pure as ``execute``.

        Args:
            ctx: The shared context.
        """
        return None

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Advance the inventory by one implicit-Euler step.

        Solves ``(I - dt*A) N_new = N_old + dt*S``.

        Args:
            ctx: Read-only view of the converged context.

        Raises:
            ValueError: If the step size is not positive, or a hook returns
                the wrong shape.
            numpy.linalg.LinAlgError: If the system is singular.
        """
        dt = float(ctx[self.dt_key])
        if dt <= 0.0:
            raise ValueError(
                f"{self.name}: {self.dt_key} must be > 0 to advance the "
                f"inventory, got {dt}"
            )

        n = len(self.nuclide_names)
        A = np.asarray(self.transition_matrix(ctx), dtype=float)
        if A.shape != (n, n):
            raise ValueError(
                f"{self.name}: transition_matrix returned shape {A.shape}, "
                f"expected {(n, n)} for nuclides {list(self.nuclide_names)!r}"
            )
        S = np.asarray(self.source_vector(ctx), dtype=float).ravel()
        if S.shape != (n,):
            raise ValueError(
                f"{self.name}: source_vector returned shape {S.shape}, "
                f"expected {(n,)} for nuclides {list(self.nuclide_names)!r}"
            )

        self._N = np.linalg.solve(np.eye(n) - dt * A, self._N + dt * S)

    # -- Hooks --------------------------------------------------------

    @abstractmethod
    def transition_matrix(self, ctx: Mapping[str, Any]) -> np.ndarray:
        """Return the ``(n, n)`` transition matrix *A* for this step.

        Args:
            ctx: Read-only view of the converged context.

        Returns:
            Removal negative on the diagonal, production non-negative off
            it.  Keeping to that sign convention is what guarantees the
            inventory stays non-negative.
        """
        ...

    # ctx is unused by the zero default; overrides read it.
    def source_vector(self, ctx: Mapping[str, Any]) -> np.ndarray:  # pylint: disable=unused-argument
        """Return the ``(n,)`` external source *S* for this step.

        Args:
            ctx: Read-only view of the converged context.

        Returns:
            Zeros unless overridden.
        """
        return np.zeros(len(self.nuclide_names), dtype=float)

    # -- Inspection ---------------------------------------------------

    @property
    def inventory(self) -> np.ndarray:
        """A copy of the inventory vector, in nuclide order."""
        return self._N.copy()

    def inventory_of(self, nuclide: str) -> float:
        """Return the current inventory of one nuclide.

        Args:
            nuclide: Name, as given to the constructor.

        Returns:
            Its current value.

        Raises:
            KeyError: If the name is not in the chain.
        """
        try:
            return float(self._N[self._index[nuclide]])
        except KeyError:
            raise KeyError(
                f"{nuclide!r} is not in this chain; "
                f"expected among {list(self.nuclide_names)!r}"
            ) from None

    def set_inventory(
        self, values: Mapping[str, float] | Sequence[float]
    ) -> "BatemanComponent":
        """Replace the inventory, for initialisation or restart.

        Args:
            values: A mapping from name to value, or a sequence in nuclide
                order.

        Returns:
            Self, for chaining.
        """
        self._N = self._coerce_initial(values)
        return self


class ChainBatemanComponent(BatemanComponent, ABC):
    """A :class:`BatemanComponent` driven by a :class:`DecayChain`.

    The usual case: the matrix and source come from a declared chain,
    evaluated at a flux read from the context.

    Args:
        chain: The chain to solve.
        initial: Starting inventory, as for :class:`BatemanComponent`.
        flux_key: Context key holding the flux, read at finalize time.
        key_prefix: Prefix for the published concentration keys.
        dt_key: Context key holding the step size.
    """

    configuration_attrs = ("flux_key", "dt_key")

    nuclide_names = _Fixed("Nuclide names, in vector order.", argument="chain")
    chain = _Fixed("The chain to solve.")

    def __init__(
        self,
        chain: DecayChain,
        initial: Mapping[str, float] | Sequence[float] | None = None,
        *,
        flux_key: str = "flux",
        key_prefix: str = "n_",
        dt_key: str = "dt",
    ) -> None:
        super().__init__(
            chain.names, initial, key_prefix=key_prefix, dt_key=dt_key
        )
        self._chain = chain
        self.flux_key = flux_key

    @property
    def driver_keys(self) -> set[str]:
        """The flux, plus whatever the chain's cross sections read.

        Folding in ``chain.depends_on`` is what makes a state-dependent
        cross section self-declaring: it lands in ``finalizes_from``, so the
        resolver checks the key is produced without the model author
        restating it here.
        """
        return {self.flux_key} | set(self.chain.depends_on)

    def transition_matrix(self, ctx: Mapping[str, Any]) -> np.ndarray:
        """Build *A* from the chain at the context's flux and state."""
        return self.chain.matrix(float(ctx[self.flux_key]), ctx)

    def source_vector(self, ctx: Mapping[str, Any]) -> np.ndarray:
        """Build *S* from the chain at the context's flux and state."""
        return self.chain.source(float(ctx[self.flux_key]), ctx)
