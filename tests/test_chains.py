"""Tests for the standard fission-product chains."""

import math

import pytest

from dt_tools.components import (
    NUCLEAR_DATA,
    ChainBatemanComponent,
    Function,
    samarium_chain,
    xenon_chain,
    xenon_samarium_chain,
)


class Poison(ChainBatemanComponent):
    name = "poison"


class TestXenonChain:
    def test_shape_and_order(self) -> None:
        """The chain is iodine then xenon, linked by one transition."""
        chain = xenon_chain(0.13)
        assert chain.names == ("i135", "xe135")
        assert len(chain.transitions) == 1

    def test_decay_constants_match_half_lives(self) -> None:
        """Each decay constant is ln(2) over the tabulated half-life."""
        chain = xenon_chain(0.13)
        for nuclide in chain.nuclides:
            expected = math.log(2) / NUCLEAR_DATA[nuclide.name]["half_life"]
            assert nuclide.decay_constant == pytest.approx(expected)

    def test_iodine_decays_to_xenon(self) -> None:
        """Production sits at row daughter, column parent, and nowhere else."""
        A = xenon_chain(0.13).matrix(0.0)
        assert A[1, 0] == pytest.approx(math.log(2) / (6.57 * 3600))
        assert A[0, 1] == 0.0

    def test_only_xenon_absorbs(self) -> None:
        """Iodine's absorption is negligible and is tabulated as zero."""
        chain = xenon_chain(0.13)
        assert chain.absorption_rate(0, 1e13) == 0.0
        assert chain.absorption_rate(1, 1e13) > 0.0

    def test_equilibrium_matches_the_standard_formula(self) -> None:
        """N_xe = (y_I + y_Xe) Sf phi / (lambda_xe + sigma_a phi)."""
        flux, sigma_f = 1e13, 0.13
        chain = xenon_chain(sigma_f)
        eq = chain.equilibrium(flux)

        y_i = NUCLEAR_DATA["i135"]["yield"]
        y_xe = NUCLEAR_DATA["xe135"]["yield"]
        lam_xe = math.log(2) / NUCLEAR_DATA["xe135"]["half_life"]
        sigma_a = NUCLEAR_DATA["xe135"]["absorption_xs"]

        expected = (y_i + y_xe) * sigma_f * flux / (lam_xe + sigma_a * flux)
        assert eq[1] == pytest.approx(expected, rel=1e-12)

    def test_iodine_equilibrium_matches_its_own_formula(self) -> None:
        """N_I = y_I * Sf * phi / lambda_I."""
        flux, sigma_f = 1e13, 0.13
        eq = xenon_chain(sigma_f).equilibrium(flux)
        lam_i = math.log(2) / NUCLEAR_DATA["i135"]["half_life"]
        expected = NUCLEAR_DATA["i135"]["yield"] * sigma_f * flux / lam_i
        assert eq[0] == pytest.approx(expected, rel=1e-12)

    def test_xenon_saturates_with_flux(self) -> None:
        """Above about 1e14 the absorption term dominates the decay term."""
        chain = xenon_chain(0.13)
        low = chain.equilibrium(1e12)[1] / 1e12
        high = chain.equilibrium(1e16)[1] / 1e16
        assert high < low


class TestSamariumChain:
    def test_collapsed_by_default(self) -> None:
        """The Nd-149 precursor is collapsed unless asked for."""
        chain = samarium_chain(0.13)
        assert chain.names == ("pm149", "sm149")

    def test_promethium_inherits_the_chain_yield_when_collapsed(self) -> None:
        """Collapsing moves Nd-149's chain yield onto promethium."""
        chain = samarium_chain(0.13)
        pm = chain.nuclides[0]
        assert pm.fission_yield == pytest.approx(NUCLEAR_DATA["nd149"]["yield"])

    def test_neodymium_can_be_modelled_explicitly(self) -> None:
        """With the precursor present, promethium is fed by decay rather than fission."""
        chain = samarium_chain(0.13, include_neodymium=True)
        assert chain.names == ("nd149", "pm149", "sm149")
        # With the precursor present, promethium is fed by decay, not fission.
        assert chain.nuclides[1].fission_yield == 0.0

    def test_both_forms_reach_the_same_equilibrium(self) -> None:
        """Collapsing the precursor must not change the steady state."""
        flux = 1e13
        collapsed = samarium_chain(0.13).equilibrium(flux)
        explicit = samarium_chain(0.13, include_neodymium=True).equilibrium(flux)
        assert collapsed[-1] == pytest.approx(explicit[-1], rel=1e-12)

    def test_samarium_equilibrium_is_flux_independent(self) -> None:
        """N_sm = y_pm * Sf / sigma_a -- the flux cancels."""
        chain = samarium_chain(0.13)
        expected = (
            NUCLEAR_DATA["nd149"]["yield"] * 0.13
            / NUCLEAR_DATA["sm149"]["absorption_xs"]
        )
        for flux in (1e12, 1e14, 1e16):
            assert chain.equilibrium(flux)[1] == pytest.approx(expected, rel=1e-9)

    def test_no_equilibrium_at_zero_flux(self) -> None:
        """Samarium is stable: with no flux it only accumulates."""
        with pytest.raises(ValueError, match="no removal path"):
            samarium_chain(0.13).equilibrium(0.0)


class TestCombinedChain:
    def test_contains_both(self) -> None:
        """Xenon nuclides first, then the samarium ones."""
        chain = xenon_samarium_chain(0.13)
        assert chain.names == ("i135", "xe135", "pm149", "sm149")

    def test_the_two_chains_stay_independent(self) -> None:
        """No transition may link xenon to samarium."""
        A = xenon_samarium_chain(0.13).matrix(1e13)
        assert A[2, 1] == 0.0 and A[3, 1] == 0.0
        assert A[0, 2] == 0.0 and A[1, 3] == 0.0

    def test_equilibrium_matches_the_separate_chains(self) -> None:
        """Combining the two must not perturb either steady state."""
        flux = 1e13
        combined = xenon_samarium_chain(0.13).equilibrium(flux)
        xenon = xenon_chain(0.13).equilibrium(flux)
        samarium = samarium_chain(0.13).equilibrium(flux)
        assert combined[:2] == pytest.approx(xenon, rel=1e-12)
        assert combined[2:] == pytest.approx(samarium, rel=1e-12)

    def test_macroscopic_absorption_uses_the_declared_cross_sections(self) -> None:
        """The sum is over the chain's own cross sections, not restated ones."""
        chain = xenon_samarium_chain(0.13)
        eq = chain.equilibrium(1e13)
        expected = (
            NUCLEAR_DATA["xe135"]["absorption_xs"] * eq[1]
            + NUCLEAR_DATA["sm149"]["absorption_xs"] * eq[3]
        )
        assert chain.macroscopic_absorption(eq) == pytest.approx(expected)

    def test_wrong_length_inventory_rejected(self) -> None:
        """A mismatched inventory is a caller error, not a silently short zip."""
        with pytest.raises(ValueError, match="has 2 entries"):
            xenon_samarium_chain(0.13).macroscopic_absorption([1.0, 2.0])

    def test_integrates_to_its_own_equilibrium(self) -> None:
        """The builders and the integrator must agree."""
        # Samarium is the slow one: removed only by absorption, so its time
        # constant is 1/(sigma_a phi) ~ 2.5e6 s. Integrate well past it.
        flux = 1e13
        chain = xenon_samarium_chain(0.13)
        comp = Poison(chain)
        for _ in range(20000):
            comp.finalize_step({"dt": 10000.0, "flux": flux})
        assert comp.inventory == pytest.approx(chain.equilibrium(flux), rel=1e-6)


class TestOverrides:
    def test_cross_sections_can_be_replaced(self) -> None:
        """A supplied cross section replaces the tabulated default."""
        chain = xenon_chain(0.13, xe135_xs=1e-20)
        assert chain.absorption_rate(1, 1e13) == pytest.approx(1e-20 * 1e13)

    def test_state_dependent_override_propagates(self) -> None:
        """An overridden cross section's keys reach the component."""
        chain = xenon_samarium_chain(
            0.13,
            xe135_xs=Function(
                lambda ctx: 2.65e-18 * (293.0 / ctx["fuel_temp"]) ** 0.5,
                depends_on={"fuel_temp"},
            ),
        )
        assert chain.depends_on == frozenset({"fuel_temp"})
        assert Poison(chain).finalizes_from == {"dt", "flux", "fuel_temp"}

    def test_doppler_override_changes_the_equilibrium(self) -> None:
        """Less absorption when hot leaves more xenon at steady state."""
        chain = xenon_chain(
            0.13,
            xe135_xs=Function(
                lambda ctx: 2.65e-18 * (293.0 / ctx["fuel_temp"]) ** 0.5,
                depends_on={"fuel_temp"},
            ),
        )
        cold = chain.equilibrium(1e13, {"fuel_temp": 293.0})[1]
        hot = chain.equilibrium(1e13, {"fuel_temp": 1172.0})[1]
        assert hot > cold  # less absorption when hot, so more xenon survives
