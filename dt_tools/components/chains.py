"""Standard fission-product chains.

Xenon and samarium are written into every reactor model, always with the
same handful of constants.  Restating them per model invites two kinds of
error: a mistyped decay constant, and two models that were meant to agree
quietly drifting apart.

The builders here take the cross sections that genuinely vary with the model
-- the macroscopic fission cross section, and optionally the absorption
cross sections -- and supply the nuclear data.  Each returns an ordinary
:class:`~dt_tools.components.bateman.DecayChain`, so anything can be
overridden afterwards by building one directly instead.

.. warning::

   The data below are textbook values for U-235 thermal fission at
   2200 m/s, adequate for a demonstration or a scoping model.  They are
   *not* a consistent evaluated library and carry no spectrum weighting.
   :data:`NUCLEAR_DATA` says where each one comes from.
   For quantitative work, pass cross sections from your own evaluation --
   which is what the ``*_xs`` arguments are for, and what
   :mod:`dt_tools.components.xs` exists to make state-dependent.

Example:
    A chain whose xenon absorption is Doppler-broadened by the fuel
    temperature the twin is already computing::

        from dt_tools.components.xs import Function

        chain = xenon_samarium_chain(
            fission_xs=0.13,
            xe135_xs=Function(
                lambda ctx: 2.65e-18 * (293.0 / (ctx["fuel_temp"] + 273.15)) ** 0.5,
                depends_on={"fuel_temp"},
            ),
        )
        chain.depends_on          # frozenset({'fuel_temp'})
"""

from __future__ import annotations

from dt_tools.components.bateman import DecayChain, Nuclide, Transition
from dt_tools.components.xs import CrossSection

__all__ = [
    "NUCLEAR_DATA",
    "samarium_chain",
    "xenon_chain",
    "xenon_samarium_chain",
]


#: Half-lives (s), 2200 m/s absorption cross sections (cm^2) and U-235
#: thermal fission yields (atoms per fission) for the chains below.
#: Exposed so a model can read the values it is relying on, or build a
#: variant chain from them.
#:
#: Sources:
#:
#: - Yields: J. R. Lamarsh and A. J. Baratta, *Introduction to Nuclear
#:   Engineering*, 3rd ed. (Prentice Hall, 2001), Table 7.5, from M. E. Meek
#:   and B. F. Rider, GE report NEDO-12154 (1972).  The table lists the
#:   chain yield carried here on Nd-149 as the yield of Pm-149.
#: - Xe-135 cross section: Lamarsh and Baratta, p. 377.
#: - Sm-149 cross section: S. F. Mughabghab, *Neutron Cross Sections*,
#:   Vol. 1, Part B (Academic Press, 1984).
#: - Half-lives: ENSDF, via NNDC NuDat.  Xe-135 and Pm-149 match the
#:   current evaluations.  I-135 (6.57 h) and Nd-149 (1.728 h) sit inside
#:   the uncertainty of the current 6.58(3) h and 1.726(5) h.
NUCLEAR_DATA = {
    # Xenon chain.  I-135 carries the cumulative chain yield; Xe-135 has a
    # small independent yield on top of what iodine decay feeds it.
    "i135": {"half_life": 6.57 * 3600, "absorption_xs": 0.0, "yield": 0.0639},
    "xe135": {
        "half_life": 9.14 * 3600,
        "absorption_xs": 2.65e-18,
        "yield": 0.00237,
    },
    # Samarium chain.  Nd-149 carries the chain yield; Sm-149 is stable and
    # is removed only by absorption, which is why it has no equilibrium at
    # zero flux.
    "nd149": {"half_life": 1.728 * 3600, "absorption_xs": 0.0, "yield": 0.01071},
    "pm149": {"half_life": 53.08 * 3600, "absorption_xs": 0.0, "yield": 0.0},
    "sm149": {"half_life": None, "absorption_xs": 4.014e-20, "yield": 0.0},
}

_LN2 = 0.6931471805599453


def _decay_constant(nuclide: str) -> float:
    """Decay constant, 1/s, or 0.0 for a stable nuclide."""
    half_life = NUCLEAR_DATA[nuclide]["half_life"]
    return 0.0 if half_life is None else _LN2 / half_life


def _nuclide(
    key: str, absorption_xs: float | CrossSection | None = None
) -> Nuclide:
    """Build a Nuclide from the table, with an optional cross section."""
    data = NUCLEAR_DATA[key]
    return Nuclide(
        name=key,
        decay_constant=_decay_constant(key),
        absorption_xs=(
            data["absorption_xs"] if absorption_xs is None else absorption_xs
        ),
        fission_yield=data["yield"],
    )


def xenon_chain(
    fission_xs: float | CrossSection,
    *,
    xe135_xs: float | CrossSection | None = None,
) -> DecayChain:
    """The I-135 / Xe-135 chain.

    Iodine is fed by fission and decays to xenon; xenon is fed both by that
    decay and by a small direct fission yield, and is removed by decay and
    by its very large absorption cross section.

    Args:
        fission_xs: Macroscopic fission cross section, 1/cm.
        xe135_xs: Xe-135 absorption cross section, cm^2.  Defaults to the
            2200 m/s value; pass a
            :class:`~dt_tools.components.xs.CrossSection` to make it depend
            on the model state.

    Returns:
        A two-nuclide chain, ordered ``("i135", "xe135")``.
    """
    return DecayChain(
        [_nuclide("i135"), _nuclide("xe135", xe135_xs)],
        [Transition("i135", "xe135")],
        fission_xs=fission_xs,
    )


def samarium_chain(
    fission_xs: float | CrossSection,
    *,
    sm149_xs: float | CrossSection | None = None,
    include_neodymium: bool = False,
) -> DecayChain:
    """The Pm-149 / Sm-149 chain.

    Samarium is stable, so it is removed only by absorption.  A chain
    containing it therefore has no equilibrium at zero flux --
    :meth:`~dt_tools.components.bateman.DecayChain.equilibrium` says so
    rather than returning an infinity.

    Args:
        fission_xs: Macroscopic fission cross section, 1/cm.
        sm149_xs: Sm-149 absorption cross section, cm^2.
        include_neodymium: Model the Nd-149 precursor explicitly.  Its
            1.7 h half-life is short against Pm-149's 53 h, so collapsing it
            -- the default, which puts the chain yield straight onto Pm-149
            -- costs little except during the first hours after startup.

    Returns:
        A chain ordered ``("nd149", "pm149", "sm149")`` if the precursor is
        included, otherwise ``("pm149", "sm149")``.
    """
    if include_neodymium:
        nuclides = [_nuclide("nd149"), _nuclide("pm149"), _nuclide("sm149", sm149_xs)]
        transitions = [Transition("nd149", "pm149"), Transition("pm149", "sm149")]
    else:
        # Collapsed: Pm-149 inherits the chain yield Nd-149 would have carried.
        promethium = Nuclide(
            name="pm149",
            decay_constant=_decay_constant("pm149"),
            fission_yield=NUCLEAR_DATA["nd149"]["yield"],
        )
        nuclides = [promethium, _nuclide("sm149", sm149_xs)]
        transitions = [Transition("pm149", "sm149")]
    return DecayChain(nuclides, transitions, fission_xs=fission_xs)


def xenon_samarium_chain(
    fission_xs: float | CrossSection,
    *,
    xe135_xs: float | CrossSection | None = None,
    sm149_xs: float | CrossSection | None = None,
    include_neodymium: bool = False,
) -> DecayChain:
    """Both poison chains in one component.

    They are independent -- no transition links them -- but they share a
    flux and a fission cross section, and a model almost always wants both
    worths together.  Solving them as one chain is a single 4x4 rather than
    two components with duplicated wiring.

    Args:
        fission_xs: Macroscopic fission cross section, 1/cm.
        xe135_xs: Xe-135 absorption cross section, cm^2.
        sm149_xs: Sm-149 absorption cross section, cm^2.
        include_neodymium: Model the Nd-149 precursor explicitly.

    Returns:
        A chain with the xenon nuclides first, then the samarium ones.
    """
    xenon = xenon_chain(fission_xs, xe135_xs=xe135_xs)
    samarium = samarium_chain(
        fission_xs, sm149_xs=sm149_xs, include_neodymium=include_neodymium
    )
    return DecayChain(
        list(xenon.nuclides) + list(samarium.nuclides),
        list(xenon.transitions) + list(samarium.transitions),
        fission_xs=fission_xs,
    )
