"""Failures specific to the multigroup solve."""

from __future__ import annotations

__all__ = ["StepTooLargeError", "SubcriticalRequiredError"]


class StepTooLargeError(RuntimeError):
    """Raised when a time step would take implicit Euler past its singularity.

    The step operator ``I - dt * J`` is singular at ``dt = 1 / omega``, where
    *omega* is the fastest growth rate in the system.  Beyond that the solve
    still returns numbers, but they alternate sign with the step count and can
    be wrong by tens of orders of magnitude -- so this is checked in advance
    rather than inferred from a result that looks reasonable.

    Attributes:
        step: The offending step size, s.
        growth_rate: The dominant growth rate omega, 1/s.
        substeps_needed: Substeps that would bring the step within range.
    """

    def __init__(
        self, step: float, growth_rate: float, substeps_needed: int
    ) -> None:
        self.step = step
        self.growth_rate = growth_rate
        self.substeps_needed = substeps_needed
        super().__init__(
            f"step {step:.6g} s times the growth rate {growth_rate:.6g} /s is "
            f"{step * growth_rate:.4g}, at or past the implicit-Euler "
            f"singularity at 1. The solve would return a plausible-looking "
            f"but meaningless flux. Use substeps>={substeps_needed}, or a "
            f"smaller dt. Accuracy wants this product far below 1, not just "
            f"under it."
        )


class SubcriticalRequiredError(RuntimeError):
    """Raised when a fixed-source solve is asked for at or above critical.

    ``(A - F) phi = S`` has a non-negative solution only below critical.  At
    ``k = 1`` the operator is singular, and above it the solution goes
    negative -- a source-driven steady state simply does not exist there.

    Attributes:
        k_eff: The multiplication factor that was found.
    """

    def __init__(self, k_eff: float) -> None:
        self.k_eff = k_eff
        super().__init__(
            f"a fixed-source steady state exists only below critical, but "
            f"k_eff={k_eff:.8g}. Above critical the flux grows without bound "
            f"and there is no steady state to find; use MultigroupKinetics "
            f"to follow the transient instead."
        )
