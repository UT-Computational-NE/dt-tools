"""The assembled loss and production operators, and what is solved on them."""

from __future__ import annotations

from dt_tools.components.multigroup.errors import SubcriticalRequiredError

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


class _Operators:
    """One evaluation of the cross sections, and the operators built from it.

    Attributes:
        loss: ``A``, the ``(G, G)`` loss operator.  A nonsingular M-matrix.
        production: ``F``, the ``(G, G)`` production operator, rank one.
        chi: The fission spectrum, normalised.
        nu_fission: Neutron production per unit flux, per group.
        absorption: Total minus out-scatter, per group.
        leakage: ``D * B^2``, per group.
        velocities: Neutron speeds, or None if none were supplied.
        kappa_fission: Energy release per unit flux, or None if none was
            supplied.
        volume: Volume the flux fills.
    """

    __slots__ = (
        "absorption",
        "chi",
        "kappa_fission",
        "leakage",
        "loss",
        "nu_fission",
        "production",
        "velocities",
        "volume",
    )

    def __init__(  # pylint: disable=too-many-arguments
        self,
        *,
        loss: np.ndarray,
        production: np.ndarray,
        chi: np.ndarray,
        nu_fission: np.ndarray,
        absorption: np.ndarray,
        leakage: np.ndarray,
        velocities: np.ndarray | None,
        kappa_fission: np.ndarray | None = None,
        volume: float = 1.0,
    ) -> None:
        self.loss = loss
        self.production = production
        self.chi = chi
        self.nu_fission = nu_fission
        self.absorption = absorption
        self.leakage = leakage
        self.velocities = velocities
        self.kappa_fission = kappa_fission
        self.volume = volume

    @property
    def groups(self) -> int:
        """Number of energy groups."""
        return int(self.chi.size)

    def solve(self) -> tuple[float, np.ndarray]:
        """The multiplication factor and the flux spectrum.

        Exact, by the rank-one closed form ``k = nu_sig_f^T A^-1 chi``.  One
        solve gives both: ``A^-1 chi`` is the flux shape, and contracting it
        with ``nu_sig_f`` is the eigenvalue.

        Returns:
            ``(k_eff, flux)`` with the flux normalised to unit sum.
        """
        shape = np.linalg.solve(self.loss, self.chi)
        k_eff = float(self.nu_fission @ shape)
        return k_eff, shape / shape.sum()

    def fixed_source(self, source: np.ndarray) -> np.ndarray:
        """The source-driven equilibrium flux for *source*.

        Solves ``(A - F) phi = S``, which is how a subcritical assembly with
        an external source actually sits -- no eigenvalue involved.

        Args:
            source: Per-group source, in the flux units divided by time.

        Returns:
            The equilibrium flux.

        Raises:
            SubcriticalRequiredError: If the system is at or above critical,
                where no source-driven equilibrium exists.
        """
        k_eff, _ = self.solve()
        if k_eff >= 1.0:
            raise SubcriticalRequiredError(k_eff)
        return np.linalg.solve(self.loss - self.production, source)

    def fission_source(self, flux: np.ndarray) -> float:
        """``nu_sig_f^T phi``, the neutron production rate."""
        return float(self.nu_fission @ flux)

    def power(self, flux: np.ndarray) -> float:
        """``kappa_sig_f^T phi * V``, the thermal power.

        Args:
            flux: The flux to integrate.

        Returns:
            The power, or the power density if no volume was given.

        Raises:
            ValueError: If the set carries no energy per fission, since
                there is then nothing to convert neutrons into joules.
        """
        if self.kappa_fission is None:
            raise ValueError(
                "converting a flux to a power needs an energy release; pass "
                "kappa_fission= to MultigroupCrossSections"
            )
        return float(self.kappa_fission @ flux) * self.volume

    def scale_to_power(self, shape: np.ndarray, power: float) -> np.ndarray:
        """Scale a flux *shape* so that it releases *power*.

        Args:
            shape: The spectrum, of any amplitude.
            power: The power to impose.

        Returns:
            The scaled flux.

        Raises:
            ValueError: If the set carries no energy per fission, or if the
                medium releases none, leaving the power unreachable.
        """
        per_unit = self.power(shape)
        if per_unit <= 0.0:
            raise ValueError(
                f"this medium releases no energy (kappa_sig_f^T phi = "
                f"{per_unit:.6g}), so a power of {power:.6g} cannot be "
                "normalised to; check kappa_fission"
            )
        return shape * (power / per_unit)

    def prompt_multiplication(self, beta_eff: float) -> float:
        """``k (1 - beta)``, the multiplication on prompt neutrons alone.

        Reaching one is prompt criticality.  It is the same condition as
        ``rho = beta`` in point kinetics -- ``(k-1)/k = beta`` rearranges to
        ``k (1 - beta) = 1`` -- but it falls straight out of the eigenvalue
        solve here, so this is the natural form to test.

        Args:
            beta_eff: Total delayed neutron fraction.

        Returns:
            The prompt multiplication factor.
        """
        k_eff, _ = self.solve()
        return k_eff * (1.0 - beta_eff)

    def generator(
        self,
        *,
        beta_eff: float,
        fractions: np.ndarray,
        decay_constants: np.ndarray,
        delayed_spectrum: np.ndarray,
    ) -> np.ndarray:
        """The ``(G + N, G + N)`` generator of the coupled system.

        Ordered flux first, then precursors.  Every off-diagonal entry is
        non-negative -- in-scatter, prompt fission, delayed emission and
        precursor production -- which makes this a Metzler matrix and is
        what gives implicit Euler its positivity.

        Args:
            beta_eff: Total delayed neutron fraction.
            fractions: Relative per-group fractions, summing to one.
            decay_constants: Per-group decay constants, 1/s.
            delayed_spectrum: ``(N, G)`` emission spectrum per precursor
                group, each row normalised.

        Returns:
            The generator.

        Raises:
            ValueError: If no neutron speeds were supplied, since a
                time-dependent flux cannot be formed without them.
        """
        if self.velocities is None:
            raise ValueError(
                "a time-dependent solve needs neutron speeds; pass "
                "velocities= to MultigroupCrossSections"
            )
        groups = self.groups
        precursors = int(fractions.size)
        size = groups + precursors
        matrix = np.zeros((size, size))

        prompt = -self.loss + (1.0 - beta_eff) * self.production
        matrix[:groups, :groups] = self.velocities[:, None] * prompt
        # Delayed emission: group i pours lambda_i C_i into the spectrum.
        matrix[:groups, groups:] = self.velocities[:, None] * (
            delayed_spectrum * decay_constants[:, None]
        ).T
        # Precursor production from the fission source.
        matrix[groups:, :groups] = np.outer(
            fractions * beta_eff, self.nu_fission
        )
        matrix[groups:, groups:] = -np.diag(decay_constants)
        return matrix

    def source_vector(
        self, source: np.ndarray, precursors: int
    ) -> np.ndarray:
        """The ``(G + N,)`` driving term; only the flux is driven directly."""
        if self.velocities is None:  # pragma: no cover - generator checks first
            raise ValueError("a source term needs neutron speeds")
        vector = np.zeros(self.groups + precursors)
        vector[: self.groups] = self.velocities * source
        return vector

    def equilibrium_precursors(
        self,
        flux: np.ndarray,
        *,
        beta_eff: float,
        fractions: np.ndarray,
        decay_constants: np.ndarray,
    ) -> np.ndarray:
        """Precursor inventory in balance with *flux*.

        From ``dC_i/dt = 0``, so ``C_i = beta_i nu_sig_f^T phi / lambda_i``.

        Args:
            flux: The flux to balance against.
            beta_eff: Total delayed neutron fraction.
            fractions: Relative per-group fractions.
            decay_constants: Per-group decay constants, 1/s.

        Returns:
            The inventory, one entry per precursor group.
        """
        return (
            fractions
            * beta_eff
            * self.fission_source(flux)
            / decay_constants
        )


def _growth_rate(generator: np.ndarray) -> float:
    """The dominant growth rate of a generator, 1/s.

    Args:
        generator: The system generator.

    Returns:
        The largest real part among its eigenvalues, negative for a decaying
        system.
    """
    return float(np.max(np.linalg.eigvals(generator).real))
