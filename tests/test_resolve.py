"""Tests for the DependencyResolver."""

import pytest

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import (
    CollisionError,
    CycleError,
    DependencyResolver,
    MissingKeysError,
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


class TestCycles:
    """Tests for cycle detection."""

    def test_simple_cycle(self) -> None:
        """Two components in a cycle raises CycleError."""
        resolver = DependencyResolver()
        with pytest.raises(CycleError) as exc_info:
            resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        error = exc_info.value
        # Cycle should contain both components
        assert "cycle_x" in error.cycle or "cycle_y" in error.cycle

    def test_cycle_message(self) -> None:
        """Error message identifies cycle components."""
        resolver = DependencyResolver()
        with pytest.raises(CycleError) as exc_info:
            resolver.resolve([ComponentCycleX(), ComponentCycleY()])

        message = str(exc_info.value)
        assert "Circular dependency" in message

    def test_three_way_cycle(self) -> None:
        """Three components in a cycle are detected."""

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

        resolver = DependencyResolver()
        with pytest.raises(CycleError):
            resolver.resolve([CycleP(), CycleQ(), CycleR()])

    def test_partial_cycle_with_valid_component(self) -> None:
        """Cycle is detected even with valid components present."""
        resolver = DependencyResolver()
        with pytest.raises(CycleError):
            resolver.resolve([ComponentA(), ComponentCycleX(), ComponentCycleY()])
