"""Tests for the Twin runner."""

import pytest

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import CycleError, MissingKeysError
from dt_tools.core.twin import Twin


# --- Test Components ---


class InputComponent(Component):
    """Provides initial processed input."""

    @property
    def name(self) -> str:
        return "input"

    @property
    def requires(self) -> set[str]:
        return {"raw_input"}

    @property
    def provides(self) -> set[str]:
        return {"processed_input"}

    def execute(self, ctx: Context) -> None:
        ctx["processed_input"] = ctx["raw_input"] * 2


class ComputeComponent(Component):
    """Performs computation on processed input."""

    @property
    def name(self) -> str:
        return "compute"

    @property
    def requires(self) -> set[str]:
        return {"processed_input"}

    @property
    def provides(self) -> set[str]:
        return {"result"}

    def execute(self, ctx: Context) -> None:
        ctx["result"] = ctx["processed_input"] + 10


class OutputComponent(Component):
    """Formats the final output."""

    @property
    def name(self) -> str:
        return "output"

    @property
    def requires(self) -> set[str]:
        return {"result"}

    @property
    def provides(self) -> set[str]:
        return {"final_output"}

    def execute(self, ctx: Context) -> None:
        ctx["final_output"] = f"Result: {ctx['result']}"


class AdderComponent(Component):
    """Adds two numbers."""

    @property
    def name(self) -> str:
        return "adder"

    @property
    def requires(self) -> set[str]:
        return {"a", "b"}

    @property
    def provides(self) -> set[str]:
        return {"sum"}

    def execute(self, ctx: Context) -> None:
        ctx["sum"] = ctx["a"] + ctx["b"]


class MultiplierComponent(Component):
    """Multiplies sum by a factor."""

    @property
    def name(self) -> str:
        return "multiplier"

    @property
    def requires(self) -> set[str]:
        return {"sum", "factor"}

    @property
    def provides(self) -> set[str]:
        return {"product"}

    def execute(self, ctx: Context) -> None:
        ctx["product"] = ctx["sum"] * ctx["factor"]


class StatefulComponent(Component):
    """Component that tracks execution count."""

    def __init__(self) -> None:
        self.execution_count = 0

    @property
    def name(self) -> str:
        return "stateful"

    @property
    def requires(self) -> set[str]:
        return set()

    @property
    def provides(self) -> set[str]:
        return {"stateful_output"}

    def execute(self, ctx: Context) -> None:
        self.execution_count += 1
        ctx["stateful_output"] = self.execution_count


# --- Tests ---


class TestTwin:
    """Tests for Twin runner."""

    def test_empty_twin(self) -> None:
        """Empty twin with no components runs successfully."""
        twin = Twin()
        ctx = twin.run()
        assert len(ctx) == 0

    def test_single_component(self) -> None:
        """Single component executes correctly."""
        twin = Twin()
        twin.add(StatefulComponent())
        ctx = twin.run()
        assert ctx["stateful_output"] == 1

    def test_linear_pipeline(self) -> None:
        """Linear pipeline of components executes in order."""
        twin = Twin()
        twin.add(OutputComponent())
        twin.add(ComputeComponent())
        twin.add(InputComponent())

        ctx = twin.run({"raw_input": 5})

        assert ctx["processed_input"] == 10  # 5 * 2
        assert ctx["result"] == 20  # 10 + 10
        assert ctx["final_output"] == "Result: 20"

    def test_initial_data(self) -> None:
        """Initial data is available in context."""
        twin = Twin()
        twin.set_initial("a", 3)
        twin.set_initial("b", 4)
        twin.add(AdderComponent())

        ctx = twin.run()
        assert ctx["sum"] == 7

    def test_initial_data_dict(self) -> None:
        """Initial data can be set via dictionary."""
        twin = Twin()
        twin.set_initial_data({"a": 10, "b": 20})
        twin.add(AdderComponent())

        ctx = twin.run()
        assert ctx["sum"] == 30

    def test_run_inputs_override(self) -> None:
        """Run inputs override initial data."""
        twin = Twin()
        twin.set_initial_data({"a": 1, "b": 2})
        twin.add(AdderComponent())

        ctx = twin.run({"a": 100})  # Override 'a'
        assert ctx["sum"] == 102  # 100 + 2

    def test_multi_component_dependencies(self) -> None:
        """Components with multiple dependencies work correctly."""
        twin = Twin()
        twin.add(MultiplierComponent())
        twin.add(AdderComponent())

        ctx = twin.run({"a": 2, "b": 3, "factor": 4})

        assert ctx["sum"] == 5  # 2 + 3
        assert ctx["product"] == 20  # 5 * 4

    def test_add_all(self) -> None:
        """add_all adds multiple components."""
        twin = Twin()
        twin.add_all([InputComponent(), ComputeComponent()])

        assert len(twin) == 2

    def test_method_chaining(self) -> None:
        """Methods return self for chaining."""
        twin = (
            Twin()
            .set_initial("a", 1)
            .set_initial("b", 2)
            .add(AdderComponent())
        )

        ctx = twin.run()
        assert ctx["sum"] == 3

    def test_clear(self) -> None:
        """clear removes all components and initial data."""
        twin = Twin()
        twin.add(AdderComponent())
        twin.set_initial("a", 1)
        twin.clear()

        assert len(twin) == 0
        assert twin.initial_data == {}

    def test_validate_success(self) -> None:
        """validate returns execution order without running."""
        twin = Twin()
        twin.add(ComputeComponent())
        twin.add(InputComponent())

        order = twin.validate({"raw_input": 0})
        names = [c.name for c in order]

        assert names == ["input", "compute"]

    def test_validate_detects_missing(self) -> None:
        """validate detects missing keys."""
        twin = Twin()
        twin.add(ComputeComponent())  # Requires "processed_input"

        with pytest.raises(MissingKeysError):
            twin.validate()

    def test_validate_with_initial_data(self) -> None:
        """validate considers initial_data as available keys."""
        twin = Twin()
        twin.set_initial("processed_input", 0)
        twin.add(ComputeComponent())

        order = twin.validate()
        assert len(order) == 1

    def test_repr(self) -> None:
        """Twin has useful repr."""
        twin = Twin()
        twin.add(AdderComponent())
        twin.set_initial("a", 1)

        repr_str = repr(twin)
        assert "adder" in repr_str
        assert "a" in repr_str

    def test_fresh_context_each_run(self) -> None:
        """Each run creates a fresh context."""
        stateful = StatefulComponent()
        twin = Twin()
        twin.add(stateful)

        ctx1 = twin.run()
        ctx2 = twin.run()

        # Component was executed twice
        assert stateful.execution_count == 2
        # But contexts are independent
        assert ctx1 is not ctx2


class TestTwinErrorHandling:
    """Tests for Twin error handling."""

    def test_missing_input_key(self) -> None:
        """Missing required input key raises MissingKeysError."""
        twin = Twin()
        twin.add(InputComponent())  # Requires "raw_input"

        with pytest.raises(MissingKeysError) as exc_info:
            twin.run()  # No raw_input provided

        assert "raw_input" in str(exc_info.value)

    def test_cycle_detected(self) -> None:
        """Cycle in components raises CycleError."""

        class CycleA(Component):
            @property
            def name(self) -> str:
                return "cycle_a"

            @property
            def requires(self) -> set[str]:
                return {"b_output"}

            @property
            def provides(self) -> set[str]:
                return {"a_output"}

            def execute(self, ctx: Context) -> None:
                pass

        class CycleB(Component):
            @property
            def name(self) -> str:
                return "cycle_b"

            @property
            def requires(self) -> set[str]:
                return {"a_output"}

            @property
            def provides(self) -> set[str]:
                return {"b_output"}

            def execute(self, ctx: Context) -> None:
                pass

        twin = Twin()
        twin.add_all([CycleA(), CycleB()])

        with pytest.raises(CycleError):
            twin.run()


class TestContext:
    """Tests for Context class."""

    def test_basic_operations(self) -> None:
        """Context supports dict-like operations."""
        ctx = Context()

        ctx["key"] = "value"
        assert ctx["key"] == "value"
        assert "key" in ctx
        assert len(ctx) == 1

        del ctx["key"]
        assert "key" not in ctx

    def test_get_with_default(self) -> None:
        """Context.get returns default for missing keys."""
        ctx = Context()
        assert ctx.get("missing") is None
        assert ctx.get("missing", "default") == "default"

    def test_update(self) -> None:
        """Context.update adds multiple items."""
        ctx = Context()
        ctx.update({"a": 1, "b": 2})

        assert ctx["a"] == 1
        assert ctx["b"] == 2

    def test_keys(self) -> None:
        """Context.keys returns set of keys."""
        ctx = Context()
        ctx.update({"x": 1, "y": 2, "z": 3})

        assert ctx.keys() == {"x", "y", "z"}

    def test_clear(self) -> None:
        """Context.clear removes all items."""
        ctx = Context()
        ctx.update({"a": 1, "b": 2})
        ctx.clear()

        assert len(ctx) == 0

    def test_key_error(self) -> None:
        """Missing key raises KeyError."""
        ctx = Context()

        with pytest.raises(KeyError):
            _ = ctx["nonexistent"]
