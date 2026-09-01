"""Tests for the generalised Bateman solver."""

import math

import numpy as np
import pytest

from dt_tools import Twin
from dt_tools.components import (
    BatemanComponent,
    ChainBatemanComponent,
    DecayChain,
    Nuclide,
    Transition,
)
from dt_tools.core.resolve import MissingFinalizeKeysError


# --- Helpers ---------------------------------------------------------


def simple_chain(**kw):
    """A -> B, both decaying."""
    return DecayChain(
        [Nuclide("a", decay_constant=1e-2), Nuclide("b", decay_constant=1e-3)],
        [Transition("a", "b")],
        **kw,
    )


class Decayer(ChainBatemanComponent):
    name = "decayer"


class TestDecayChainValidation:
    """A malformed chain must fail at construction, not silently integrate."""

    def test_empty_chain_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one nuclide"):
            DecayChain([])

    def test_duplicate_names_rejected(self) -> None:
        with pytest.raises(ValueError, match="duplicate nuclide name"):
            DecayChain([Nuclide("a"), Nuclide("a")])

    def test_unknown_parent_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown parent"):
            DecayChain([Nuclide("a")], [Transition("nope", "a")])

    def test_unknown_daughter_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown daughter"):
            DecayChain([Nuclide("a")], [Transition("a", "nope")])

    def test_error_lists_known_nuclides(self) -> None:
        """The message should say what was available, not just what failed."""
        with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
            DecayChain([Nuclide("a"), Nuclide("b")], [Transition("a", "c")])

    @pytest.mark.parametrize("branching", [-0.1, 1.5])
    def test_branching_out_of_range_rejected(self, branching: float) -> None:
        with pytest.raises(ValueError, match=r"branching must be in \[0, 1\]"):
            DecayChain(
                [Nuclide("a"), Nuclide("b")],
                [Transition("a", "b", branching=branching)],
            )

    def test_branchings_summing_above_one_rejected(self) -> None:
        """More of the parent cannot leave than is removed."""
        with pytest.raises(ValueError, match="exceeds 1"):
            DecayChain(
                [Nuclide("a"), Nuclide("b"), Nuclide("c")],
                [
                    Transition("a", "b", branching=0.7),
                    Transition("a", "c", branching=0.7),
                ],
            )

    def test_branchings_summing_to_one_allowed(self) -> None:
        chain = DecayChain(
            [Nuclide("a"), Nuclide("b"), Nuclide("c")],
            [
                Transition("a", "b", branching=0.3),
                Transition("a", "c", branching=0.7),
            ],
        )
        assert len(chain) == 3

    def test_modes_accumulate_separately(self) -> None:
        """Decay and capture are independent channels, each capped at 1."""
        chain = DecayChain(
            [Nuclide("a"), Nuclide("b")],
            [
                Transition("a", "b", branching=1.0, mode="decay"),
                Transition("a", "b", branching=1.0, mode="capture"),
            ],
        )
        assert len(chain.transitions) == 2

    def test_unknown_mode_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown transition mode"):
            DecayChain(
                [Nuclide("a"), Nuclide("b")],
                [Transition("a", "b", mode="fission")],
            )

    def test_negative_constants_rejected(self) -> None:
        with pytest.raises(ValueError, match="decay_constant must be >= 0"):
            DecayChain([Nuclide("a", decay_constant=-1.0)])
        with pytest.raises(ValueError, match="must be >= 0"):
            DecayChain([Nuclide("a", absorption_xs=-1.0)])

    def test_invalid_cross_section_names_the_nuclide(self) -> None:
        """In a chain of six, which one is the part worth reporting."""
        with pytest.raises(ValueError, match="'b': absorption_xs is invalid"):
            DecayChain([Nuclide("a"), Nuclide("b", absorption_xs=-1.0)])
        with pytest.raises(TypeError, match="fission_xs is invalid"):
            DecayChain([Nuclide("a")], fission_xs="lots")


class TestDecayChainMatrices:
    """The assembled matrix must match the equations by hand."""

    def test_removal_on_diagonal(self) -> None:
        chain = DecayChain([Nuclide("a", decay_constant=0.5, absorption_xs=2e-3)])
        assert chain.matrix(1000.0)[0, 0] == pytest.approx(-(0.5 + 2.0))

    def test_production_off_diagonal(self) -> None:
        """Row daughter, column parent."""
        A = simple_chain().matrix()
        assert A[1, 0] == pytest.approx(1e-2)
        assert A[0, 1] == 0.0

    def test_capture_scales_with_flux_and_decay_does_not(self) -> None:
        nuclides = [Nuclide("a", decay_constant=0.5, absorption_xs=1e-3), Nuclide("b")]
        decay = DecayChain(nuclides, [Transition("a", "b", mode="decay")])
        capture = DecayChain(nuclides, [Transition("a", "b", mode="capture")])

        assert decay.matrix(0.0)[1, 0] == pytest.approx(0.5)
        assert decay.matrix(100.0)[1, 0] == pytest.approx(0.5)
        assert capture.matrix(0.0)[1, 0] == pytest.approx(0.0)
        assert capture.matrix(100.0)[1, 0] == pytest.approx(0.1)

    def test_branching_splits_production(self) -> None:
        chain = DecayChain(
            [Nuclide("a", decay_constant=1.0), Nuclide("b"), Nuclide("c")],
            [Transition("a", "b", branching=0.3), Transition("a", "c", branching=0.7)],
        )
        A = chain.matrix()
        assert A[1, 0] == pytest.approx(0.3)
        assert A[2, 0] == pytest.approx(0.7)
        # The parent is removed at the full rate regardless of the split.
        assert A[0, 0] == pytest.approx(-1.0)

    def test_source_is_yield_times_fission_xs_times_flux(self) -> None:
        chain = DecayChain(
            [Nuclide("a", fission_yield=0.06), Nuclide("b")], fission_xs=0.13
        )
        S = chain.source(1e13)
        assert S[0] == pytest.approx(0.06 * 0.13 * 1e13)
        assert S[1] == 0.0

    def test_source_is_zero_without_flux(self) -> None:
        chain = DecayChain([Nuclide("a", fission_yield=0.06)], fission_xs=0.13)
        assert np.all(chain.source(0.0) == 0.0)

    def test_matrix_is_metzler(self) -> None:
        """Off-diagonals non-negative -- the property that keeps N >= 0."""
        A = simple_chain().matrix(1e13)
        off = A - np.diag(np.diag(A))
        assert np.all(off >= 0.0)
        assert np.all(np.diag(A) <= 0.0)


class TestAnalyticalAgreement:
    """The integrator must reproduce known closed-form solutions."""

    @staticmethod
    def _march(comp: BatemanComponent, dt: float, steps: int) -> None:
        for _ in range(steps):
            comp.finalize_step({"dt": dt, "flux": 0.0})

    def test_single_nuclide_matches_exponential_decay(self) -> None:
        lam, n0, t_end = 1e-2, 1000.0, 100.0
        exact = n0 * math.exp(-lam * t_end)

        errors = []
        for steps in (1000, 2000):
            comp = Decayer(DecayChain([Nuclide("a", decay_constant=lam)]), {"a": n0})
            self._march(comp, t_end / steps, steps)
            errors.append(abs(comp.inventory_of("a") - exact))

        assert errors[0] < 0.02 * exact
        # Implicit Euler is first order: halving dt should halve the error.
        assert errors[1] == pytest.approx(errors[0] / 2, rel=0.05)

    def test_two_nuclide_chain_matches_bateman(self) -> None:
        """N_b(t) = N_a0 * la/(lb-la) * (exp(-la t) - exp(-lb t))."""
        la, lb, n0, t_end = 1e-2, 1e-3, 1000.0, 200.0
        exact = n0 * la / (lb - la) * (math.exp(-la * t_end) - math.exp(-lb * t_end))

        errors = []
        for steps in (4000, 8000):
            comp = Decayer(simple_chain(), {"a": n0})
            self._march(comp, t_end / steps, steps)
            errors.append(abs(comp.inventory_of("b") - exact))

        assert errors[0] < 0.01 * exact
        assert errors[1] == pytest.approx(errors[0] / 2, rel=0.05)

    def test_saturation_activity_matches_closed_form(self) -> None:
        """Constant source into a decaying nuclide: N -> S/lambda."""
        lam, flux, sigma_f, y = 1e-3, 1e13, 0.1, 0.05
        chain = DecayChain(
            [Nuclide("p", decay_constant=lam, fission_yield=y)], fission_xs=sigma_f
        )
        comp = Decayer(chain)
        for _ in range(20000):
            comp.finalize_step({"dt": 10.0, "flux": flux})

        assert comp.inventory_of("p") == pytest.approx(y * sigma_f * flux / lam, rel=1e-6)

    def test_equilibrium_is_a_fixed_point(self) -> None:
        """Started at equilibrium, the inventory must not drift."""
        lam, flux, sigma_f, y = 1e-3, 1e13, 0.1, 0.05
        chain = DecayChain(
            [Nuclide("p", decay_constant=lam, fission_yield=y)], fission_xs=sigma_f
        )
        eq = y * sigma_f * flux / lam
        comp = Decayer(chain, {"p": eq})
        for _ in range(100):
            comp.finalize_step({"dt": 3600.0, "flux": flux})

        assert comp.inventory_of("p") == pytest.approx(eq, rel=1e-12)


class TestPositivity:
    """The M-matrix argument in the module docstring, checked numerically."""

    def test_inventory_stays_non_negative_at_absurd_step_size(self) -> None:
        comp = Decayer(simple_chain(), {"a": 1.0})
        for dt in (1.0, 1e3, 1e6, 1e12):
            comp.finalize_step({"dt": dt, "flux": 0.0})
            assert np.all(comp.inventory >= 0.0), f"went negative at dt={dt}"

    def test_explicit_euler_would_have_gone_negative(self) -> None:
        """Confirms the test above is actually discriminating."""
        chain = simple_chain()
        n = np.array([1.0, 0.0])
        explicit = n + 1e3 * (chain.matrix(0.0) @ n)
        assert explicit[0] < 0.0

    def test_total_atoms_conserved_when_daughter_is_stable(self) -> None:
        chain = DecayChain(
            [Nuclide("a", decay_constant=1e-2), Nuclide("b")], [Transition("a", "b")]
        )
        comp = Decayer(chain, {"a": 1000.0})
        for _ in range(500):
            comp.finalize_step({"dt": 1.0, "flux": 0.0})
        assert comp.inventory.sum() == pytest.approx(1000.0, rel=1e-9)


class TestComponentContract:
    """The component must honour the framework's contract."""

    def test_declares_concentration_keys(self) -> None:
        comp = Decayer(simple_chain())
        assert comp.provides == {"n_a", "n_b"}
        assert comp.requires == set()

    def test_reads_flux_and_dt_at_finalize_not_as_requires(self) -> None:
        """This is what keeps the chain out of the dependency cycle."""
        comp = Decayer(simple_chain())
        assert comp.finalizes_from == {"dt", "flux"}
        assert "flux" not in comp.requires

    def test_custom_keys_are_honoured(self) -> None:
        comp = Decayer(
            simple_chain(), flux_key="phi", key_prefix="atoms_", dt_key="delta_t"
        )
        assert comp.provides == {"atoms_a", "atoms_b"}
        assert comp.finalizes_from == {"delta_t", "phi"}

    def test_execute_is_repeatable(self) -> None:
        """Many sweeps must not advance the inventory."""
        comp = Decayer(simple_chain(), {"a": 1.0})
        ctx: dict = {}
        for _ in range(50):
            comp.execute(ctx)
        assert ctx["n_a"] == pytest.approx(1.0)
        assert comp.inventory_of("a") == pytest.approx(1.0)

    def test_execute_publishes_the_last_finalized_inventory(self) -> None:
        comp = Decayer(simple_chain(), {"a": 1.0})
        ctx: dict = {}
        comp.execute(ctx)
        before = ctx["n_a"]
        comp.finalize_step({"dt": 10.0, "flux": 0.0})
        comp.execute(ctx)
        assert ctx["n_a"] < before

    def test_derived_keys_are_provided_and_written(self) -> None:
        class WithWorth(ChainBatemanComponent):
            name = "poison"
            derived_provides = {"rho_poison"}

            def write_derived(self, ctx):
                ctx["rho_poison"] = -1e-3 * self.inventory_of("b")

        comp = WithWorth(simple_chain(), {"b": 2.0})
        assert comp.provides == {"n_a", "n_b", "rho_poison"}
        ctx: dict = {}
        comp.execute(ctx)
        assert ctx["rho_poison"] == pytest.approx(-2e-3)


class TestInitialisation:
    """Initial inventories, and the ways they can be wrong."""

    def test_defaults_to_zero(self) -> None:
        assert np.all(Decayer(simple_chain()).inventory == 0.0)

    def test_mapping_and_sequence_agree(self) -> None:
        from_map = Decayer(simple_chain(), {"a": 1.0, "b": 2.0}).inventory
        from_seq = Decayer(simple_chain(), [1.0, 2.0]).inventory
        assert np.array_equal(from_map, from_seq)

    def test_mapping_may_be_partial(self) -> None:
        assert Decayer(simple_chain(), {"b": 2.0}).inventory.tolist() == [0.0, 2.0]

    def test_unknown_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown nuclides"):
            Decayer(simple_chain(), {"nope": 1.0})

    def test_wrong_length_sequence_rejected(self) -> None:
        with pytest.raises(ValueError, match="has 3 entries"):
            Decayer(simple_chain(), [1.0, 2.0, 3.0])

    def test_inventory_is_a_copy(self) -> None:
        comp = Decayer(simple_chain(), {"a": 1.0})
        comp.inventory[0] = 999.0
        assert comp.inventory_of("a") == pytest.approx(1.0)

    def test_set_inventory_replaces_and_chains(self) -> None:
        comp = Decayer(simple_chain())
        assert comp.set_inventory({"a": 5.0}) is comp
        assert comp.inventory_of("a") == pytest.approx(5.0)

    def test_inventory_of_unknown_name_raises(self) -> None:
        with pytest.raises(KeyError, match="not in this chain"):
            Decayer(simple_chain()).inventory_of("nope")


class TestHookErrors:
    """Bad hook output must be caught, not fed to the solver."""

    def test_non_positive_dt_rejected(self) -> None:
        comp = Decayer(simple_chain())
        for dt in (0.0, -1.0):
            with pytest.raises(ValueError, match="must be > 0"):
                comp.finalize_step({"dt": dt, "flux": 0.0})

    def test_wrong_matrix_shape_reported_with_names(self) -> None:
        class BadMatrix(BatemanComponent):
            name = "bad"

            def transition_matrix(self, ctx):
                return np.zeros((3, 3))

        with pytest.raises(ValueError, match=r"transition_matrix returned shape"):
            BadMatrix(["a", "b"]).finalize_step({"dt": 1.0})

    def test_wrong_source_shape_reported(self) -> None:
        class BadSource(BatemanComponent):
            name = "bad"

            def transition_matrix(self, ctx):
                return np.zeros((2, 2))

            def source_vector(self, ctx):
                return np.zeros(5)

        with pytest.raises(ValueError, match=r"source_vector returned shape"):
            BadSource(["a", "b"]).finalize_step({"dt": 1.0})

    def test_duplicate_nuclide_names_rejected(self) -> None:
        class Bare(BatemanComponent):
            name = "bare"

            def transition_matrix(self, ctx):
                return np.zeros((2, 2))

        with pytest.raises(ValueError, match="duplicate nuclide names"):
            Bare(["a", "a"])

    def test_no_nuclides_rejected(self) -> None:
        class Bare(BatemanComponent):
            name = "bare"

            def transition_matrix(self, ctx):
                return np.zeros((0, 0))

        with pytest.raises(ValueError, match="at least one nuclide"):
            Bare([])

    def test_abstract_without_transition_matrix(self) -> None:
        with pytest.raises(TypeError):
            BatemanComponent(["a"])  # type: ignore[abstract]


class TestTwinIntegration:
    """The component must work inside a real twin."""

    def _twin(self) -> Twin:
        twin = Twin()
        twin.add(Decayer(simple_chain(), {"a": 1000.0}))
        return twin

    def test_resolves_as_a_plain_step(self) -> None:
        """Reading flux at finalize keeps it out of any coupled group."""
        plan = self._twin().validate({"dt": 1.0, "flux": 0.0})
        assert len(plan) == 1
        assert plan[0].name == "decayer"

    def test_steps_advance_the_inventory(self) -> None:
        twin = self._twin()
        for _ in range(100):
            ctx = twin.step({"dt": 1.0, "flux": 0.0})
        assert ctx["n_a"] < 1000.0
        assert ctx["n_b"] > 0.0

    def test_run_does_not_advance_the_inventory(self) -> None:
        """run() evaluates without finalizing, so burnup must not happen."""
        twin = self._twin()
        for _ in range(10):
            ctx = twin.run({"dt": 1.0, "flux": 0.0})
        assert ctx["n_a"] == pytest.approx(1000.0)

    def test_missing_flux_fails_at_resolve_time(self) -> None:
        """A finalize read nothing provides is caught before executing."""
        twin = self._twin()
        with pytest.raises(MissingFinalizeKeysError, match="flux"):
            twin.validate({"dt": 1.0})


class TestEquilibrium:
    """Steady-state inventories, used to start a model already converged."""

    def test_single_nuclide_equilibrium_matches_closed_form(self) -> None:
        lam, flux, sigma_f, y = 1e-3, 1e13, 0.1, 0.05
        chain = DecayChain(
            [Nuclide("p", decay_constant=lam, fission_yield=y)], fission_xs=sigma_f
        )
        assert chain.equilibrium(flux)[0] == pytest.approx(y * sigma_f * flux / lam)

    def test_equilibrium_is_stationary_under_the_integrator(self) -> None:
        """The real check: start there and the solver must not move."""
        flux = 1e13
        chain = DecayChain(
            [
                Nuclide("i", decay_constant=2.925e-5, fission_yield=0.064),
                Nuclide("xe", decay_constant=2.107e-5, absorption_xs=2.65e-18,
                        fission_yield=0.0025),
            ],
            [Transition("i", "xe")],
            fission_xs=0.13,
        )
        comp = Decayer(chain, chain.equilibrium(flux))
        start = comp.inventory
        for _ in range(200):
            comp.finalize_step({"dt": 600.0, "flux": flux})
        assert comp.inventory == pytest.approx(start, rel=1e-10)

    def test_integration_converges_to_equilibrium(self) -> None:
        """Started from nothing, the chain must reach the same place."""
        flux = 1e13
        chain = DecayChain(
            [Nuclide("p", decay_constant=1e-4, fission_yield=0.05)], fission_xs=0.1
        )
        comp = Decayer(chain)
        for _ in range(5000):
            comp.finalize_step({"dt": 100.0, "flux": flux})
        assert comp.inventory == pytest.approx(chain.equilibrium(flux), rel=1e-6)

    def test_stable_nuclide_has_no_equilibrium(self) -> None:
        chain = DecayChain([Nuclide("stable", fission_yield=0.01)], fission_xs=0.1)
        with pytest.raises(ValueError, match="no removal path"):
            chain.equilibrium(1e13)

    def test_absorber_has_no_equilibrium_at_zero_flux(self) -> None:
        """Removable only by capture, so at zero flux it accumulates."""
        chain = DecayChain([Nuclide("sm", absorption_xs=4e-20, fission_yield=0.01)],
                           fission_xs=0.1)
        assert chain.equilibrium(1e13)[0] > 0.0
        with pytest.raises(ValueError, match="no removal path"):
            chain.equilibrium(0.0)
