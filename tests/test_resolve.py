"""Tests for the DependencyResolver."""

import pytest

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import (
    CollisionError,
    CoupledGroup,
    DependencyResolver,
    MissingFinalizeKeysError,
    MissingInitialGuessError,
    MissingKeysError,
    ResolutionError,
)


# --- Test Components ---


class ComponentA(Component):
    """Provides 'a', requires nothing."""

    @property
    def name(self) -> str:
        return "comp_a"

    @property
    def requires(self) -> set[str]:
        return set()

    @property
    def provides(self) -> set[str]:
        return {"a"}

    def execute(self, ctx: Context) -> None:
        ctx["a"] = 1


class ComponentB(Component):
    """Provides 'b', requires 'a'."""

    @property
    def name(self) -> str:
        return "comp_b"

    @property
    def requires(self) -> set[str]:
        return {"a"}

    @property
    def provides(self) -> set[str]:
        return {"b"}

    def execute(self, ctx: Context) -> None:
        ctx["b"] = ctx["a"] + 1


class ComponentC(Component):
    """Provides 'c', requires 'a' and 'b'."""

    @property
    def name(self) -> str:
        return "comp_c"

    @property
    def requires(self) -> set[str]:
        return {"a", "b"}

    @property
    def provides(self) -> set[str]:
        return {"c"}

    def execute(self, ctx: Context) -> None:
        ctx["c"] = ctx["a"] + ctx["b"]


class ComponentD(Component):
    """Provides 'd', requires 'c'."""

    @property
    def name(self) -> str:
        return "comp_d"

    @property
    def requires(self) -> set[str]:
        return {"c"}

    @property
    def provides(self) -> set[str]:
        return {"d"}

    def execute(self, ctx: Context) -> None:
        ctx["d"] = ctx["c"] * 2


class ComponentAlsoA(Component):
    """Another component that provides 'a' (collision test)."""

    @property
    def name(self) -> str:
        return "comp_also_a"

    @property
    def requires(self) -> set[str]:
        return set()

    @property
    def provides(self) -> set[str]:
        return {"a"}

    def execute(self, ctx: Context) -> None:
        ctx["a"] = 100


class ComponentNeedsMissing(Component):
    """Requires a key that no one provides."""

    @property
    def name(self) -> str:
        return "comp_needs_missing"

    @property
    def requires(self) -> set[str]:
        return {"missing_key"}

    @property
    def provides(self) -> set[str]:
        return {"output"}

    def execute(self, ctx: Context) -> None:
        ctx["output"] = ctx["missing_key"]


class ComponentCycleX(Component):
    """Cycle test: X requires Y, provides X."""

    @property
    def name(self) -> str:
        return "cycle_x"

    @property
    def requires(self) -> set[str]:
        return {"y"}

    @property
    def provides(self) -> set[str]:
        return {"x"}

    def execute(self, ctx: Context) -> None:
        ctx["x"] = ctx["y"]


class ComponentCycleY(Component):
    """Cycle test: Y requires X, provides Y."""

    @property
    def name(self) -> str:
        return "cycle_y"

    @property
    def requires(self) -> set[str]:
        return {"x"}

    @property
    def provides(self) -> set[str]:
        return {"y"}

    def execute(self, ctx: Context) -> None:
        ctx["y"] = ctx["x"]


class ComponentIndependent1(Component):
    """Independent component providing 'ind1'."""

    @property
    def name(self) -> str:
        return "independent_1"

    @property
    def requires(self) -> set[str]:
        return set()

    @property
    def provides(self) -> set[str]:
        return {"ind1"}

    def execute(self, ctx: Context) -> None:
        ctx["ind1"] = "one"


class ComponentIndependent2(Component):
    """Independent component providing 'ind2'."""

    @property
    def name(self) -> str:
        return "independent_2"

    @property
    def requires(self) -> set[str]:
        return set()

    @property
    def provides(self) -> set[str]:
        return {"ind2"}

    def execute(self, ctx: Context) -> None:
        ctx["ind2"] = "two"


# --- Tests ---


class TestDependencyResolver:
    """Tests for DependencyResolver."""

    def test_empty_components(self) -> None:
        """Resolve with no components returns empty list."""
        resolver = DependencyResolver()
        result = resolver.resolve([])
        assert result == []

    def test_single_component_no_deps(self) -> None:
        """Single component with no dependencies resolves correctly."""
        resolver = DependencyResolver()
        result = resolver.resolve([ComponentA()])
        assert len(result) == 1
        assert result[0].name == "comp_a"

    def test_linear_chain(self) -> None:
        """Components in a linear chain are ordered correctly."""
        resolver = DependencyResolver()
        # Provide in wrong order to test sorting
        components = [ComponentC(), ComponentA(), ComponentB()]
        result = resolver.resolve(components)

        names = [c.name for c in result]
        # A must come before B, B must come before C
        assert names.index("comp_a") < names.index("comp_b")
        assert names.index("comp_b") < names.index("comp_c")

    def test_diamond_dependency(self) -> None:
        """Diamond dependency pattern resolves correctly."""
        resolver = DependencyResolver()
        components = [ComponentD(), ComponentC(), ComponentB(), ComponentA()]
        result = resolver.resolve(components)

        names = [c.name for c in result]
        # A before B, A before C, B before C, C before D
        assert names.index("comp_a") < names.index("comp_b")
        assert names.index("comp_a") < names.index("comp_c")
        assert names.index("comp_b") < names.index("comp_c")
        assert names.index("comp_c") < names.index("comp_d")

    def test_deterministic_order(self) -> None:
        """Independent components are sorted alphabetically for determinism."""
        resolver = DependencyResolver()
        components = [ComponentIndependent2(), ComponentIndependent1()]
        result = resolver.resolve(components)

        names = [c.name for c in result]
        # Should be alphabetically sorted since they're independent
        assert names == ["independent_1", "independent_2"]

    def test_deterministic_order_multiple_runs(self) -> None:
        """Multiple runs produce the same order."""
        resolver = DependencyResolver()
        components = [ComponentC(), ComponentA(), ComponentB(), ComponentD()]

        results = [resolver.resolve(components.copy()) for _ in range(5)]
        first_names = [c.name for c in results[0]]

        for result in results[1:]:
            assert [c.name for c in result] == first_names

    def test_initial_keys_satisfy_requirement(self) -> None:
        """Initial keys can satisfy component requirements."""
        resolver = DependencyResolver(initial_keys={"a"})
        # B requires 'a' which is in initial_keys
        result = resolver.resolve([ComponentB()])
        assert len(result) == 1
        assert result[0].name == "comp_b"


class TestMissingKeys:
    """Tests for missing key detection."""

    def test_missing_single_key(self) -> None:
        """Missing single key raises MissingKeysError."""
        resolver = DependencyResolver()
        with pytest.raises(MissingKeysError) as exc_info:
            resolver.resolve([ComponentNeedsMissing()])

        error = exc_info.value
        assert "missing_key" in error.missing
        assert "comp_needs_missing" in error.missing["missing_key"]

    def test_missing_key_message(self) -> None:
        """Error message lists missing key and requiring component."""
        resolver = DependencyResolver()
        with pytest.raises(MissingKeysError) as exc_info:
            resolver.resolve([ComponentNeedsMissing()])

        message = str(exc_info.value)
        assert "missing_key" in message
        assert "comp_needs_missing" in message

    def test_missing_key_partial_chain(self) -> None:
        """Missing key in partial chain is detected."""
        resolver = DependencyResolver()
        # B requires 'a' but A is not included
        with pytest.raises(MissingKeysError) as exc_info:
            resolver.resolve([ComponentB()])

        error = exc_info.value
        assert "a" in error.missing
        assert "comp_b" in error.missing["a"]

    def test_multiple_components_need_same_missing_key(self) -> None:
        """Multiple components needing same missing key are listed."""
        resolver = DependencyResolver()

        class NeedsMissing2(Component):
            @property
            def name(self) -> str:
                return "needs_missing_2"

            @property
            def requires(self) -> set[str]:
                return {"missing_key"}

            @property
            def provides(self) -> set[str]:
                return {"out2"}

            def execute(self, ctx: Context) -> None:
                pass

        with pytest.raises(MissingKeysError) as exc_info:
            resolver.resolve([ComponentNeedsMissing(), NeedsMissing2()])

        error = exc_info.value
        assert len(error.missing["missing_key"]) == 2


class TestCollisions:
    """Tests for key collision detection."""

    def test_collision_detected(self) -> None:
        """Two components providing same key raises CollisionError."""
        resolver = DependencyResolver()
        with pytest.raises(CollisionError) as exc_info:
            resolver.resolve([ComponentA(), ComponentAlsoA()])

        error = exc_info.value
        assert "a" in error.collisions
        assert "comp_a" in error.collisions["a"]
        assert "comp_also_a" in error.collisions["a"]

    def test_collision_message(self) -> None:
        """Error message lists colliding key and both components."""
        resolver = DependencyResolver()
        with pytest.raises(CollisionError) as exc_info:
            resolver.resolve([ComponentA(), ComponentAlsoA()])

        message = str(exc_info.value)
        assert "a" in message
        assert "comp_a" in message
        assert "comp_also_a" in message

    def test_no_collision_different_keys(self) -> None:
        """Components providing different keys don't collide."""
        resolver = DependencyResolver()
        result = resolver.resolve([ComponentA(), ComponentIndependent1()])
        assert len(result) == 2


class Twin1(Component):
    """A component whose name is deliberately shared with the next."""

    name = "twin"
    requires = set()
    provides = {"one"}

    def execute(self, ctx: Context) -> None:
        ctx["one"] = 1


class Twin2(Component):
    """The same name, a different key."""

    name = "twin"
    requires = set()
    provides = {"two"}

    def execute(self, ctx: Context) -> None:
        ctx["two"] = 2


class TestDuplicateNames:
    """Names identify components, so two of one name is not resolvable."""

    def test_a_duplicate_name_is_refused(self) -> None:
        """It used to drop the first component from the plan."""
        with pytest.raises(ResolutionError, match="twin"):
            DependencyResolver().resolve([Twin1(), Twin2()])

    def test_the_message_names_every_repeated_name(self) -> None:
        """So a twin built from a loop says which ones clashed."""
        with pytest.raises(ResolutionError) as caught:
            DependencyResolver().resolve(
                [Twin1(), Twin2(), ComponentA(), ComponentA()]
            )
        message = str(caught.value)
        assert "'twin'" in message
        assert "'comp_a'" in message

    def test_distinct_names_still_resolve(self) -> None:
        """The check costs the ordinary case nothing."""
        assert len(DependencyResolver().resolve(
            [ComponentA(), ComponentIndependent1()]
        )) == 2


class TestCycles:
    """Tests for cycle handling via CoupledGroup."""

    def test_simple_cycle_returns_coupled_group(self) -> None:
        """Two components in a cycle produce a CoupledGroup."""
        resolver = DependencyResolver(initial_keys={"x", "y"})
        result = resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        assert len(result) == 1
        group = result[0]
        assert isinstance(group, CoupledGroup)
        assert set(group.names) == {"cycle_x", "cycle_y"}

    def test_cycle_feedback_keys(self) -> None:
        """Feedback keys are identified for the coupled group."""
        resolver = DependencyResolver(initial_keys={"x", "y"})
        result = resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        group = result[0]
        assert isinstance(group, CoupledGroup)
        # At least one of x, y must be a feedback key (back-edge)
        assert len(group.feedback_keys) > 0
        assert group.feedback_keys <= {"x", "y"}

    def test_missing_initial_guess_raises(self) -> None:
        """Cycle without initial guesses for feedback keys raises error."""
        resolver = DependencyResolver()
        with pytest.raises(MissingInitialGuessError) as exc_info:
            resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        error = exc_info.value
        # At least one feedback key should be reported missing
        assert len(error.missing) > 0

    def test_three_way_cycle(self) -> None:
        """Three components in a cycle produce a CoupledGroup."""

        class CycleP(Component):
            @property
            def name(self) -> str:
                return "cycle_p"

            @property
            def requires(self) -> set[str]:
                return {"r"}

            @property
            def provides(self) -> set[str]:
                return {"p"}

            def execute(self, ctx: Context) -> None:
                pass

        class CycleQ(Component):
            @property
            def name(self) -> str:
                return "cycle_q"

            @property
            def requires(self) -> set[str]:
                return {"p"}

            @property
            def provides(self) -> set[str]:
                return {"q"}

            def execute(self, ctx: Context) -> None:
                pass

        class CycleR(Component):
            @property
            def name(self) -> str:
                return "cycle_r"

            @property
            def requires(self) -> set[str]:
                return {"q"}

            @property
            def provides(self) -> set[str]:
                return {"r"}

            def execute(self, ctx: Context) -> None:
                pass

        resolver = DependencyResolver(initial_keys={"p", "q", "r"})
        result = resolver.resolve([CycleP(), CycleQ(), CycleR()])
        groups = [s for s in result if isinstance(s, CoupledGroup)]
        assert len(groups) == 1
        assert set(groups[0].names) == {"cycle_p", "cycle_q", "cycle_r"}

    def test_partial_cycle_with_valid_component(self) -> None:
        """Cycle is detected alongside acyclic components."""
        resolver = DependencyResolver(initial_keys={"x", "y"})
        result = resolver.resolve(
            [ComponentA(), ComponentCycleX(), ComponentCycleY()]
        )
        # comp_a is acyclic, cycle_x+cycle_y form a coupled group
        types = [type(s).__name__ for s in result]
        assert "CoupledGroup" in types
        # comp_a should still appear as a plain component
        non_groups = [s for s in result if not isinstance(s, CoupledGroup)]
        assert any(c.name == "comp_a" for c in non_groups)


class TestSCCDetection:
    """Tests for SCC-based coupled group detection."""

    def test_dag_produces_no_coupled_groups(self) -> None:
        """A pure DAG produces only plain Component steps."""
        resolver = DependencyResolver()
        result = resolver.resolve(
            [ComponentA(), ComponentB(), ComponentC(), ComponentD()]
        )
        assert all(not isinstance(s, CoupledGroup) for s in result)
        names = [c.name for c in result]
        assert names.index("comp_a") < names.index("comp_b")
        assert names.index("comp_b") < names.index("comp_c")
        assert names.index("comp_c") < names.index("comp_d")

    def test_two_independent_cycles(self) -> None:
        """Two independent cycles produce two CoupledGroups."""

        class CycleM1(Component):
            @property
            def name(self) -> str:
                return "m1"

            @property
            def requires(self) -> set[str]:
                return {"m2_out"}

            @property
            def provides(self) -> set[str]:
                return {"m1_out"}

            def execute(self, ctx: Context) -> None:
                pass

        class CycleM2(Component):
            @property
            def name(self) -> str:
                return "m2"

            @property
            def requires(self) -> set[str]:
                return {"m1_out"}

            @property
            def provides(self) -> set[str]:
                return {"m2_out"}

            def execute(self, ctx: Context) -> None:
                pass

        class CycleN1(Component):
            @property
            def name(self) -> str:
                return "n1"

            @property
            def requires(self) -> set[str]:
                return {"n2_out"}

            @property
            def provides(self) -> set[str]:
                return {"n1_out"}

            def execute(self, ctx: Context) -> None:
                pass

        class CycleN2(Component):
            @property
            def name(self) -> str:
                return "n2"

            @property
            def requires(self) -> set[str]:
                return {"n1_out"}

            @property
            def provides(self) -> set[str]:
                return {"n2_out"}

            def execute(self, ctx: Context) -> None:
                pass

        resolver = DependencyResolver(
            initial_keys={"m1_out", "m2_out", "n1_out", "n2_out"}
        )
        result = resolver.resolve([CycleM1(), CycleM2(), CycleN1(), CycleN2()])
        groups = [s for s in result if isinstance(s, CoupledGroup)]
        assert len(groups) == 2
        group_name_sets = [set(g.names) for g in groups]
        assert {"m1", "m2"} in group_name_sets
        assert {"n1", "n2"} in group_name_sets

    def test_cycle_after_acyclic_component(self) -> None:
        """Coupled group that depends on an acyclic component is ordered after it."""

        class Source(Component):
            @property
            def name(self) -> str:
                return "source"

            @property
            def requires(self) -> set[str]:
                return set()

            @property
            def provides(self) -> set[str]:
                return {"seed"}

            def execute(self, ctx: Context) -> None:
                ctx["seed"] = 1.0

        class LoopA(Component):
            @property
            def name(self) -> str:
                return "loop_a"

            @property
            def requires(self) -> set[str]:
                return {"seed", "lb"}

            @property
            def provides(self) -> set[str]:
                return {"la"}

            def execute(self, ctx: Context) -> None:
                ctx["la"] = ctx["seed"] + ctx["lb"]

        class LoopB(Component):
            @property
            def name(self) -> str:
                return "loop_b"

            @property
            def requires(self) -> set[str]:
                return {"la"}

            @property
            def provides(self) -> set[str]:
                return {"lb"}

            def execute(self, ctx: Context) -> None:
                ctx["lb"] = ctx["la"] * 0.5

        resolver = DependencyResolver(initial_keys={"la", "lb"})
        result = resolver.resolve([LoopB(), Source(), LoopA()])

        # source must come before the coupled group
        assert not isinstance(result[0], CoupledGroup)
        assert result[0].name == "source"  # type: ignore[union-attr]
        assert isinstance(result[1], CoupledGroup)
        assert set(result[1].names) == {"loop_a", "loop_b"}

    def test_missing_initial_guess_error_message(self) -> None:
        """MissingInitialGuessError has a descriptive message."""
        resolver = DependencyResolver()
        with pytest.raises(MissingInitialGuessError) as exc_info:
            resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        message = str(exc_info.value)
        assert "feedback" in message.lower() or "initial" in message.lower()

    def test_deterministic_coupled_group_order(self) -> None:
        """Multiple resolutions produce the same coupled group ordering."""
        resolver = DependencyResolver(initial_keys={"x", "y"})
        components = [ComponentCycleY(), ComponentCycleX()]

        results = [resolver.resolve(components.copy()) for _ in range(5)]
        first = results[0]
        for r in results[1:]:
            assert len(r) == len(first)
            for a, b in zip(first, r):
                if isinstance(a, CoupledGroup):
                    assert isinstance(b, CoupledGroup)
                    assert a.names == b.names
                else:
                    assert a.name == b.name


# --- Regression: self-coupled components ---


class SelfCoupled(Component):
    """Requires and provides the same key -- a one-node cycle."""

    @property
    def name(self) -> str:
        return "self_coupled"

    @property
    def requires(self) -> set[str]:
        return {"v"}

    @property
    def provides(self) -> set[str]:
        return {"v"}

    def execute(self, ctx: Context) -> None:
        # Newton iteration for sqrt(4); fixed point is 2.0
        ctx["v"] = (ctx["v"] + 4 / ctx["v"]) / 2


class TestSelfCoupling:
    """A component depending on its own output is a coupled group."""

    def test_self_loop_becomes_coupled_group(self) -> None:
        """A single-node SCC with a self-edge is not a plain component."""
        resolver = DependencyResolver(initial_keys={"v"})
        result = resolver.resolve([SelfCoupled()])

        assert len(result) == 1
        assert isinstance(result[0], CoupledGroup)

    def test_self_loop_feedback_keys(self) -> None:
        """Feedback keys are the keys both required and provided."""
        resolver = DependencyResolver(initial_keys={"v"})
        result = resolver.resolve([SelfCoupled()])

        assert isinstance(result[0], CoupledGroup)
        assert result[0].feedback_keys == {"v"}
        assert result[0].names == ["self_coupled"]

    def test_self_loop_needs_initial_guess(self) -> None:
        """Without a seed value the self-loop reports a missing guess."""
        resolver = DependencyResolver()

        with pytest.raises(MissingInitialGuessError):
            resolver.resolve([SelfCoupled()])

    def test_plain_component_stays_plain(self) -> None:
        """A component with no self-edge is still a bare Component."""
        resolver = DependencyResolver()
        result = resolver.resolve([ComponentA()])

        assert not isinstance(result[0], CoupledGroup)


class TestErrorMessageDetail:
    """MissingInitialGuessError names the group's whole key exchange."""

    def test_message_lists_exchanged_keys(self) -> None:
        """The message tells the user which key to seed and what the group swaps."""
        resolver = DependencyResolver()
        with pytest.raises(MissingInitialGuessError) as exc_info:
            resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        message = str(exc_info.value)
        assert "Seed ctx[" in message
        assert "internally exchanges" in message

    def test_group_keys_populated(self) -> None:
        """group_keys maps each missing key to every key the group provides."""
        resolver = DependencyResolver()
        with pytest.raises(MissingInitialGuessError) as exc_info:
            resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        group_keys = exc_info.value.group_keys
        assert group_keys
        for missing_key, exchanged in group_keys.items():
            assert missing_key in exchanged
            assert exchanged == {"x", "y"}


class TestScale:
    """Graph algorithms must not be bounded by the interpreter stack."""

    @staticmethod
    def _chain(count: int, reverse_names: bool) -> list[Component]:
        """Build a linear chain k0 -> k1 -> ... of *count* components.

        When *reverse_names* is True the component names sort in the
        opposite order to their dependencies, which forces the deepest
        possible depth-first traversal.
        """
        components: list[Component] = []
        for i in range(count):
            index = count - i if reverse_names else i
            components.append(
                type(
                    f"Chain{i}",
                    (Component,),
                    {
                        "name": f"c{index:05d}",
                        "requires": {f"k{i}"},
                        "provides": {f"k{i + 1}"},
                        "execute": lambda self, ctx: None,
                    },
                )()
            )
        return components

    def test_deep_chain_reverse_sorted_names(self) -> None:
        """A 3000-long chain resolves without exhausting the stack."""
        resolver = DependencyResolver(initial_keys={"k0"})
        result = resolver.resolve(self._chain(3000, reverse_names=True))

        assert len(result) == 3000

    def test_deep_chain_forward_sorted_names(self) -> None:
        """The same chain resolves when names sort with the dependencies."""
        resolver = DependencyResolver(initial_keys={"k0"})
        result = resolver.resolve(self._chain(3000, reverse_names=False))

        assert len(result) == 3000

    def test_deep_chain_execution_order_is_valid(self) -> None:
        """Every component still runs after the one it depends on."""
        resolver = DependencyResolver(initial_keys={"k0"})
        result = resolver.resolve(self._chain(500, reverse_names=True))

        provided = {"k0"}
        for step in result:
            assert not isinstance(step, CoupledGroup)
            assert step.requires <= provided
            provided |= step.provides


class TestPublicApi:
    """The package surface is consistent and properly typed."""

    def test_execution_step_is_a_real_type_alias(self) -> None:
        """ExecutionStep must not be a bare string."""
        from dt_tools.core.resolve import ExecutionStep

        assert not isinstance(ExecutionStep, str)

    def test_top_level_exports_match_core(self) -> None:
        """dt_tools and dt_tools.core expose the same names."""
        import dt_tools
        import dt_tools.core

        assert dt_tools.__all__ == dt_tools.core.__all__

    def test_errors_importable_from_top_level(self) -> None:
        """Every public name in __all__ is actually reachable."""
        import dt_tools

        for name in dt_tools.__all__:
            assert hasattr(dt_tools, name), name

    @pytest.mark.parametrize(
        "name",
        [
            "Checkpointable",
            "Component",
            "Context",
            "Derived",
            "GapError",
            "MissingFinalizeKeysError",
            "Twin",
            "plot_graph",
        ],
    )
    def test_known_names_are_exported(self, name: str) -> None:
        """Both ``__all__`` lists hold a known name from each submodule.

        ``test_top_level_exports_match_core``,
        ``test_errors_importable_from_top_level`` and
        ``TestFinalizeKeys.test_exported_from_both_packages`` all pass when the
        lists are empty, so one name from each submodule ``dt_tools.core``
        imports is pinned here (#135).
        """
        import dt_tools
        import dt_tools.core

        assert name in dt_tools.__all__
        assert name in dt_tools.core.__all__

    def test_importing_package_does_not_require_matplotlib(self) -> None:
        """The viz extra stays optional -- plot_graph imports lazily."""
        import subprocess
        import sys

        code = (
            "import sys, dt_tools; "
            "assert 'matplotlib.pyplot' not in sys.modules"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], check=False
        )
        assert completed.returncode == 0


# --- Regression: finalize-time reads ---


class FinalizeConsumer(Component):
    """Provides 'a' with no inputs, but reads 'b' when finalizing."""

    @property
    def name(self) -> str:
        return "consumer"

    @property
    def requires(self) -> set[str]:
        return set()

    @property
    def provides(self) -> set[str]:
        return {"a"}

    @property
    def finalizes_from(self) -> set[str]:
        return {"b"}

    def execute(self, ctx: Context) -> None:
        ctx["a"] = 1.0


class FinalizeProducer(Component):
    """Consumes 'a' and provides 'b' -- the key the consumer finalizes from."""

    @property
    def name(self) -> str:
        return "producer"

    @property
    def requires(self) -> set[str]:
        return {"a"}

    @property
    def provides(self) -> set[str]:
        return {"b"}

    def execute(self, ctx: Context) -> None:
        ctx["b"] = ctx["a"] * 2.0


class TestFinalizeKeys:
    """finalizes_from constrains nothing, but must still be satisfiable."""

    def test_creates_no_dependency_edge(self) -> None:
        """A finalize read of a downstream key must not form a cycle.

        producer depends on consumer via 'a'. consumer finalizes from 'b',
        which producer provides. Were that an edge, the two would be a
        coupled group; it is not, so they stay a plain chain.
        """
        resolver = DependencyResolver()
        result = resolver.resolve([FinalizeProducer(), FinalizeConsumer()])

        assert not any(isinstance(step, CoupledGroup) for step in result)
        assert [step.name for step in result] == ["consumer", "producer"]

    def test_satisfied_by_a_provider(self) -> None:
        """A finalize key produced during the step resolves cleanly."""
        resolver = DependencyResolver()

        assert len(resolver.resolve([FinalizeProducer(), FinalizeConsumer()])) == 2

    def test_satisfied_by_an_initial_key(self) -> None:
        """A finalize key supplied as an initial value is acceptable."""
        resolver = DependencyResolver(initial_keys={"b"})
        result = resolver.resolve([FinalizeConsumer()])

        assert [step.name for step in result] == ["consumer"]

    def test_unsatisfiable_key_raises(self) -> None:
        """A finalize key nobody provides is a resolve-time error."""
        resolver = DependencyResolver()

        with pytest.raises(MissingFinalizeKeysError):
            resolver.resolve([FinalizeConsumer()])

    def test_error_names_key_and_component(self) -> None:
        """The message identifies the key and who declared it."""
        resolver = DependencyResolver()
        with pytest.raises(MissingFinalizeKeysError) as exc_info:
            resolver.resolve([FinalizeConsumer()])

        message = str(exc_info.value)
        assert "'b'" in message
        assert "consumer" in message
        assert exc_info.value.missing == {"b": ["consumer"]}

    def test_default_is_empty(self) -> None:
        """Components that never override finalizes_from declare nothing."""
        assert ComponentA().finalizes_from == set()

    def test_plain_components_still_resolve(self) -> None:
        """Adding the check does not disturb models that never finalize."""
        resolver = DependencyResolver()
        result = resolver.resolve([ComponentB(), ComponentA()])

        assert [step.name for step in result] == ["comp_a", "comp_b"]

    def test_error_is_a_resolution_error(self) -> None:
        """It joins the existing resolution error hierarchy."""
        assert issubclass(MissingFinalizeKeysError, ResolutionError)

    def test_exported_from_both_packages(self) -> None:
        """The new error is reachable from the top-level package."""
        import dt_tools
        import dt_tools.core

        assert dt_tools.MissingFinalizeKeysError is MissingFinalizeKeysError
        assert dt_tools.__all__ == dt_tools.core.__all__
