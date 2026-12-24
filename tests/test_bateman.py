"""Tests for the generalised Bateman solver."""

import math
from collections.abc import Mapping
from typing import Any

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
from dt_tools.core.checkpoint import _Fixed
from dt_tools.core.resolve import MissingFinalizeKeysError
from tests.fixed import refused, refused_deletion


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
        """A chain with no nuclides has nothing to integrate."""
        with pytest.raises(ValueError, match="at least one nuclide"):
            DecayChain([])

    def test_duplicate_names_rejected(self) -> None:
        """Names index the vector, so they have to be unique."""
        with pytest.raises(ValueError, match="duplicate nuclide name"):
            DecayChain([Nuclide("a"), Nuclide("a")])

    def test_unknown_parent_rejected(self) -> None:
        """A transition out of a nuclide the chain does not contain."""
        with pytest.raises(ValueError, match="unknown parent"):
            DecayChain([Nuclide("a")], [Transition("nope", "a")])

    def test_unknown_daughter_rejected(self) -> None:
        """A transition into a nuclide the chain does not contain."""
        with pytest.raises(ValueError, match="unknown daughter"):
            DecayChain([Nuclide("a")], [Transition("a", "nope")])

    def test_error_lists_known_nuclides(self) -> None:
        """The message should say what was available, not just what failed."""
        with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
            DecayChain([Nuclide("a"), Nuclide("b")], [Transition("a", "c")])

    @pytest.mark.parametrize("branching", [-0.1, 1.5])
    def test_branching_out_of_range_rejected(self, branching: float) -> None:
        """A branching ratio is a fraction, so it lies in [0, 1]."""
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
        """A parent may split entirely between two daughters."""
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
        """Only decay and capture can drive a transition."""
        with pytest.raises(ValueError, match="unknown transition mode"):
            DecayChain(
                [Nuclide("a"), Nuclide("b")],
                [Transition("a", "b", mode="fission")],
            )

    def test_negative_constants_rejected(self) -> None:
        """Negative decay or absorption constants are unphysical."""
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
        """The diagonal carries decay plus absorption at the given flux."""
        chain = DecayChain([Nuclide("a", decay_constant=0.5, absorption_xs=2e-3)])
        assert chain.matrix(1000.0)[0, 0] == pytest.approx(-(0.5 + 2.0))

    def test_production_off_diagonal(self) -> None:
        """Row daughter, column parent."""
        A = simple_chain().matrix()
        assert A[1, 0] == pytest.approx(1e-2)
        assert A[0, 1] == 0.0

    def test_capture_scales_with_flux_and_decay_does_not(self) -> None:
        """Only capture depends on flux, which is why the two modes are distinct."""
        nuclides = [Nuclide("a", decay_constant=0.5, absorption_xs=1e-3), Nuclide("b")]
        decay = DecayChain(nuclides, [Transition("a", "b", mode="decay")])
        capture = DecayChain(nuclides, [Transition("a", "b", mode="capture")])

        assert decay.matrix(0.0)[1, 0] == pytest.approx(0.5)
        assert decay.matrix(100.0)[1, 0] == pytest.approx(0.5)
        assert capture.matrix(0.0)[1, 0] == pytest.approx(0.0)
        assert capture.matrix(100.0)[1, 0] == pytest.approx(0.1)

    def test_branching_splits_production(self) -> None:
        """Production splits by branching while removal stays at the full rate."""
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
        """The source is the yield against the chain's fission cross section."""
        chain = DecayChain(
            [Nuclide("a", fission_yield=0.06), Nuclide("b")], fission_xs=0.13
        )
        S = chain.source(1e13)
        assert S[0] == pytest.approx(0.06 * 0.13 * 1e13)
        assert S[1] == 0.0

    def test_source_is_zero_without_flux(self) -> None:
        """No fissions, no source."""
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
        """N(t) = N0 * exp(-lambda t), to first order in the step."""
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
        """The M-matrix argument holds at any dt, with no clipping."""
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
        """Nothing leaves the chain, so the total is invariant."""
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
        """One published key per nuclide, and no sweep-time inputs."""
        comp = Decayer(simple_chain())
        assert comp.provides == {"n_a", "n_b"}
        assert comp.requires == set()

    def test_reads_flux_and_dt_at_finalize_not_as_requires(self) -> None:
        """This is what keeps the chain out of the dependency cycle."""
        comp = Decayer(simple_chain())
        assert comp.finalizes_from == {"dt", "flux"}
        assert "flux" not in comp.requires

    def test_custom_keys_are_honoured(self) -> None:
        """The context key names are configurable."""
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
        """A finalize between sweeps is what changes the published value."""
        comp = Decayer(simple_chain(), {"a": 1.0})
        ctx: dict = {}
        comp.execute(ctx)
        before = ctx["n_a"]
        comp.finalize_step({"dt": 10.0, "flux": 0.0})
        comp.execute(ctx)
        assert ctx["n_a"] < before

    def test_derived_keys_are_provided_and_written(self) -> None:
        """A subclass's derived quantity is both declared and written."""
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
        """An unspecified inventory starts empty."""
        assert np.all(Decayer(simple_chain()).inventory == 0.0)

    def test_mapping_and_sequence_agree(self) -> None:
        """The two initialisation forms produce the same vector."""
        from_map = Decayer(simple_chain(), {"a": 1.0, "b": 2.0}).inventory
        from_seq = Decayer(simple_chain(), [1.0, 2.0]).inventory
        assert np.array_equal(from_map, from_seq)

    def test_mapping_may_be_partial(self) -> None:
        """Nuclides the mapping omits default to zero."""
        assert Decayer(simple_chain(), {"b": 2.0}).inventory.tolist() == [0.0, 2.0]

    def test_unknown_name_rejected(self) -> None:
        """A misspelt nuclide is a caller error, not a silent zero."""
        with pytest.raises(ValueError, match="unknown nuclides"):
            Decayer(simple_chain(), {"nope": 1.0})

    def test_wrong_length_sequence_rejected(self) -> None:
        """A sequence initialiser must match the chain length."""
        with pytest.raises(ValueError, match="has 3 entries"):
            Decayer(simple_chain(), [1.0, 2.0, 3.0])

    def test_inventory_is_a_copy(self) -> None:
        """Mutating the returned array must not reach into the component."""
        comp = Decayer(simple_chain(), {"a": 1.0})
        comp.inventory[0] = 999.0
        assert comp.inventory_of("a") == pytest.approx(1.0)

    def test_set_inventory_replaces_and_chains(self) -> None:
        """set_inventory replaces the vector and returns self."""
        comp = Decayer(simple_chain())
        assert comp.set_inventory({"a": 5.0}) is comp
        assert comp.inventory_of("a") == pytest.approx(5.0)

    def test_inventory_of_unknown_name_raises(self) -> None:
        """Querying an absent nuclide names what is available instead."""
        with pytest.raises(KeyError, match="not in this chain"):
            Decayer(simple_chain()).inventory_of("nope")


class TestHookErrors:
    """Bad hook output must be caught, not fed to the solver."""

    def test_non_positive_dt_rejected(self) -> None:
        """A step has to advance time to mean anything."""
        comp = Decayer(simple_chain())
        for dt in (0.0, -1.0):
            with pytest.raises(ValueError, match="must be > 0"):
                comp.finalize_step({"dt": dt, "flux": 0.0})

    def test_wrong_matrix_shape_reported_with_names(self) -> None:
        """A bad hook is caught before the solver ever sees it."""
        class BadMatrix(BatemanComponent):
            name = "bad"

            def transition_matrix(self, ctx):
                return np.zeros((3, 3))

        with pytest.raises(ValueError, match=r"transition_matrix returned shape"):
            BadMatrix(["a", "b"]).finalize_step({"dt": 1.0})

    def test_wrong_source_shape_reported(self) -> None:
        """The source is shape-checked like the matrix."""
        class BadSource(BatemanComponent):
            name = "bad"

            def transition_matrix(self, ctx):
                return np.zeros((2, 2))

            def source_vector(self, ctx):
                return np.zeros(5)

        with pytest.raises(ValueError, match=r"source_vector returned shape"):
            BadSource(["a", "b"]).finalize_step({"dt": 1.0})

    def test_duplicate_nuclide_names_rejected(self) -> None:
        """The component rejects duplicates too, not only the chain."""
        class Bare(BatemanComponent):
            name = "bare"

            def transition_matrix(self, ctx):
                return np.zeros((2, 2))

        with pytest.raises(ValueError, match="duplicate nuclide names"):
            Bare(["a", "a"])

    def test_no_nuclides_rejected(self) -> None:
        """A component with an empty chain has nothing to hold."""
        class Bare(BatemanComponent):
            name = "bare"

            def transition_matrix(self, ctx):
                return np.zeros((0, 0))

        with pytest.raises(ValueError, match="at least one nuclide"):
            Bare([])

    def test_abstract_without_transition_matrix(self) -> None:
        """The matrix hook is abstract, so the base cannot be instantiated."""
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
        """Stepping the twin burns the parent into the daughter."""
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
        """N = y * Sf * phi / lambda."""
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
        """With no removal path the inventory grows without bound."""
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


class TestFixedSettings:
    """A setting the inventory is built from once can't be reassigned (#147)."""

    def test_a_new_key_prefix_is_refused(self) -> None:
        """A user's subclass refuses it, and keeps publishing the old keys."""
        component = Decayer(simple_chain(), {"a": 1.0})
        refused(component, "key_prefix", "m_")
        assert component.key_prefix == "n_"
        ctx: dict = {}
        component.execute(ctx)
        assert ctx == {"n_a": 1.0, "n_b": 0.0}

    def test_following_the_key_prefix_advice_publishes_new_keys(self) -> None:
        """Building with the advised argument gives the new prefix (rule 2)."""
        argument = refused(Decayer(simple_chain()), "key_prefix", "m_")
        component = Decayer(simple_chain(), {"a": 1.0}, **{argument: "m_"})
        assert component.key_prefix == "m_"
        ctx: dict = {}
        component.execute(ctx)
        assert ctx == {"m_a": 1.0, "m_b": 0.0}

    def test_deleting_a_setting_is_refused(self) -> None:
        """A deletion is refused as a reassignment is, and changes nothing."""
        component = Decayer(simple_chain())
        refused_deletion(component, "key_prefix")
        assert component.key_prefix == "n_"

    def test_the_class_holds_the_documented_descriptor(self) -> None:
        """Read off the class, a setting is what the API reference documents."""
        assert isinstance(BatemanComponent.key_prefix, _Fixed)
        assert BatemanComponent.key_prefix.__doc__ == (
            "Prefix of the published concentration keys."
        )

    def test_new_nuclide_names_are_refused(self) -> None:
        """Reversed names would store by one order and read by the other."""
        component = Held(["a", "b"])
        refused(component, "nuclide_names", ("b", "a"))
        assert component.nuclide_names == ("a", "b")
        component.set_inventory({"a": 10.0, "b": 20.0})
        assert component.inventory_of("a") == 10.0
        assert list(component.inventory) == [10.0, 20.0]

    def test_following_the_nuclide_names_advice_orders_the_vector(self) -> None:
        """Building with the advised argument gives the new order (rule 2)."""
        argument = refused(Held(["a", "b"]), "nuclide_names", ("b", "a"))
        component = Held(**{argument: ("b", "a")})
        component.set_inventory({"a": 10.0, "b": 20.0})
        assert component.nuclide_names == ("b", "a")
        assert list(component.inventory) == [20.0, 10.0]

    def test_a_chain_component_advises_a_new_chain_for_new_names(self) -> None:
        """Its names come from the chain, so the advice names the chain."""
        argument = refused(Decayer(simple_chain()), "nuclide_names", ("x",))
        assert argument == "chain"
        component = Decayer(**{argument: DecayChain([Nuclide("x")])})
        assert component.nuclide_names == ("x",)

    def test_a_new_chain_is_refused(self) -> None:
        """The inventory's size and keys come from the chain it was built with."""
        chain = simple_chain()
        component = Decayer(chain, {"a": 1.0})
        bigger = DecayChain([Nuclide("a"), Nuclide("b"), Nuclide("c")])
        refused(component, "chain", bigger)
        assert component.chain is chain
        component.finalize_step({"dt": 1.0, "flux": 0.0})
        assert component.inventory.shape == (2,)

    def test_following_the_chain_advice_sizes_the_inventory(self) -> None:
        """Building with the advised argument gives the new chain (rule 2)."""
        bigger = DecayChain([Nuclide("a"), Nuclide("b"), Nuclide("c")])
        argument = refused(Decayer(simple_chain()), "chain", bigger)
        component = Decayer(**{argument: bigger})
        assert component.chain is bigger
        assert component.nuclide_names == ("a", "b", "c")

    def test_new_nuclides_are_refused(self) -> None:
        """New decay constants would meet the old absorption and index."""
        chain = simple_chain()
        before = chain.matrix(1.0)
        absorbing = (
            Nuclide("a", decay_constant=1.0, absorption_xs=5.0),
            Nuclide("b", decay_constant=1e-3),
        )
        refused(chain, "nuclides", absorbing)
        refused(chain, "nuclides", tuple(reversed(chain.nuclides)))
        assert chain.names == ("a", "b")
        np.testing.assert_array_equal(chain.matrix(1.0), before)

    def test_following_the_nuclides_advice_builds_their_matrix(self) -> None:
        """Building with the advised argument gives the new matrix (rule 2)."""
        absorbing = (
            Nuclide("a", decay_constant=1.0, absorption_xs=5.0),
            Nuclide("b", decay_constant=1e-3),
        )
        argument = refused(simple_chain(), "nuclides", absorbing)
        chain = DecayChain(**{argument: absorbing})
        assert chain.nuclides == absorbing
        assert chain.matrix(1.0)[0, 0] == -6.0


class Held(BatemanComponent):
    """Nuclides that neither decay nor are produced."""

    name = "held"

    def transition_matrix(self, ctx: Mapping[str, Any]) -> np.ndarray:
        """No removal and no production."""
        return np.zeros((len(self.nuclide_names),) * 2)
