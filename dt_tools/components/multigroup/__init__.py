"""Multigroup neutron balance with buckling leakage, steady and transient.

The zero-dimensional multigroup balance.  Spatial leakage is collapsed into a
geometric buckling :math:`B^2`, so what is left is pure algebra in the group
index -- a ``G x G`` problem, not a mesh problem:

.. math::

    (D_g B^2 + \\Sigma_{t,g}) \\phi_g
        - \\sum_{g'} \\Sigma_{s,g' \\to g} \\phi_{g'}
        = \\frac{1}{k} \\chi_g \\sum_{g'} \\nu\\Sigma_{f,g'} \\phi_{g'}

Buckling enters as just another cross section.  It is a
:class:`~dt_tools.components.parameters.Parameter` like everything else here,
so it may be a constant, a table, or a function of the state -- which is the
point, because :math:`B^2` moves with rod position, core height and voiding.

Nothing fixes *G*.  One group, two, eight or seventy work identically, because
the group count comes from the data rather than from the solver.

Why there is no eigenvalue iteration
------------------------------------

Collecting the left-hand side into a loss operator and the right into a
production operator,

.. math::

    A = \\mathrm{diag}(\\Sigma_t + D B^2) - S, \\qquad
    F = \\chi \\otimes \\nu\\Sigma_f

the in-group scattering term cancels against :math:`\\Sigma_t` on the
diagonal, leaving absorption + out-scatter + leakage.  So *A* has a positive
diagonal and non-positive off-diagonals, and is column-dominant exactly when
absorption + leakage is positive in every group: **A is a nonsingular
M-matrix**, hence :math:`A^{-1} \\ge 0`.  That is the same structural fact that
gives :class:`~dt_tools.components.bateman.BatemanComponent` its
unconditional positivity.

With a single fission spectrum *F* is **rank one**, and the generalised
eigenproblem collapses to a closed form.  Writing :math:`s = \\nu\\Sigma_f^T
\\phi`, the balance gives :math:`\\phi = (s/k) A^{-1} \\chi`; substituting back
and cancelling *s*:

.. math::

    k = \\nu\\Sigma_f^T A^{-1} \\chi, \\qquad \\phi \\propto A^{-1} \\chi

**One linear solve and a dot product give the eigenvalue exactly** -- no power
iteration, no convergence tolerance, and no ambiguity about which eigenvalue
is the physical one.  Perron-Frobenius covers the last part: :math:`A^{-1}F
\\ge 0`, so the dominant eigenvalue is real and positive with a strictly
positive flux.

This holds only while *F* is rank one, which means one fission spectrum.
Several fissioning isotopes with distinct spectra would need the general
eigenproblem back, and that is not implemented here.

Transient
---------

Adding neutron velocities and delayed precursors:

.. math::

    \\frac{1}{v_g} \\frac{d\\phi_g}{dt}
        &= -A\\phi + (1 - \\beta) F \\phi
           + \\sum_i \\lambda_i \\chi_{d,i,g} C_i + S_g \\\\
    \\frac{dC_i}{dt}
        &= \\beta_i \\nu\\Sigma_f^T \\phi - \\lambda_i C_i

which is one ``(G + N)`` linear system per step under implicit Euler.  The
generator has non-negative off-diagonals throughout -- in-scatter, delayed
emission, precursor production and prompt fission are all non-negative -- so
it is a Metzler matrix and the solve preserves positivity at any step size,
for as long as the system stays at or below prompt critical.

At ``G = 1`` this *is* point kinetics, with :math:`\\Lambda = 1/(v \\,
\\nu\\Sigma_f)` and :math:`\\rho = (k-1)/k`, which is how it is validated
against :class:`~dt_tools.components.kinetics.PointKinetics`.

Above prompt critical, implicit Euler fails in a way worth knowing about: the
step matrix goes singular at ``dt = 1/omega``, and past that it returns
sign-alternating garbage whose magnitude can be wrong by tens of orders of
magnitude while still looking positive and plausible.  A check on the sign of
the answer does not catch it, so :class:`MultigroupKinetics` tests
``dt * omega < 1`` *before* solving and raises :class:`StepTooLargeError`.

Power
-----

Power enters the two components differently, because it plays a different
role in each.

For the **steady** balance it is a *constraint*.  The eigenvalue problem
fixes only the spectrum, so an amplitude has to be imposed from outside, and
a power is the usual thing to impose -- hence ``power_key`` lands in
``requires``.  It is optional: a balance used for *k* and the spectrum alone
constrains nothing and needs no power.

For the **transient** it is *part of the solution*.  The amplitude is what
the time-dependent equations solve for, so ``power_key`` lands in
``provides`` and is on by default.

Both directions need ``kappa_fission`` -- the energy release per unit flux --
because ``nu_sig_f`` counts neutrons and nothing else here converts those to
joules.  ``volume`` then turns a power density into a power; left at one, the
figures *are* densities.  Without ``kappa_fission`` a set still solves
perfectly well for *k*, the spectrum and the fission rate.

Layout
------

=================================  ===========================================
:class:`MultigroupCrossSections`   The group constants, any of them stateful.
:class:`MultigroupBalance`         Steady k-eigenvalue and spectrum.
:class:`MultigroupKinetics`        The time-dependent solve, with precursors.
=================================  ===========================================

Requires numpy::

    pip install dt_tools[physics]
"""

from dt_tools.components.multigroup.components import (
    MultigroupBalance,
    MultigroupKinetics,
)
from dt_tools.components.multigroup.cross_sections import (
    MultigroupCrossSections,
)
from dt_tools.components.multigroup.errors import (
    StepTooLargeError,
    SubcriticalRequiredError,
)
from dt_tools.components.multigroup.operators import _growth_rate

__all__ = [
    "MultigroupBalance",
    "MultigroupCrossSections",
    "MultigroupKinetics",
    "StepTooLargeError",
    "SubcriticalRequiredError",
]

# Note: dt_tools.components.multigroup.xs_set is deliberately absent above.
# It builds on dt_tools.components.ml, which is kept off the import path for
# the reason given there. Reach it by its full path:
#
#     from dt_tools.components.multigroup.xs_set import (
#         XsSetComponent, XsSetCrossSections,
#     )
