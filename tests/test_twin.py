"""Tests for the Twin runner."""

import pytest

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import ConvergenceError, CoupledGroup, MissingInitialGuessError, MissingKeysError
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


class TestCoupledExecution:
    """Tests for coupled-group (cyclic) execution."""

    def _make_coupled_twin(self) -> Twin:
        """Build a twin with two coupled components: x = (y+1)/2, y = (x+1)/3.

        Analytical solution: x = 5/5 = 1.0  (actually x=5/5? let's derive)
        x = (y + 1) / 2
        y = (x + 1) / 3
        Substituting: x = ((x+1)/3 + 1)/2 = (x+1+3)/(6) = (x+4)/6
        6x = x + 4 → 5x = 4 → x = 0.8
        y = (0.8 + 1) / 3 = 0.6
        """

        class CompX(Component):
            @property
            def name(self) -> str:
                return "comp_x"

            @property
            def requires(self) -> set[str]:
                return {"y"}

            @property
            def provides(self) -> set[str]:
                return {"x"}

            def execute(self, ctx: Context) -> None:
                ctx["x"] = (ctx["y"] + 1.0) / 2.0

        class CompY(Component):
            @property
            def name(self) -> str:
                return "comp_y"

            @property
            def requires(self) -> set[str]:
                return {"x"}

            @property
            def provides(self) -> set[str]:
                return {"y"}

            def execute(self, ctx: Context) -> None:
                ctx["y"] = (ctx["x"] + 1.0) / 3.0

        twin = Twin()
        twin.add_all([CompX(), CompY()])
        twin.set_initial_data({"x": 0.0, "y": 0.0})
        return twin

    def test_coupled_converges(self) -> None:
        """Coupled components converge to the analytical solution."""
        twin = self._make_coupled_twin()
        ctx = twin.run()

        assert abs(ctx["x"] - 0.8) < 1e-6
        assert abs(ctx["y"] - 0.6) < 1e-6

    def test_validate_returns_coupled_group(self) -> None:
        """validate() returns a CoupledGroup for cyclic dependencies."""
        twin = self._make_coupled_twin()
        order = twin.validate()

        assert len(order) == 1
        assert isinstance(order[0], CoupledGroup)
        assert set(order[0].names) == {"comp_x", "comp_y"}

    def test_coupled_with_upstream(self) -> None:
        """Coupled group works when it has upstream dependencies."""

        class Source(Component):
            @property
            def name(self) -> str:
                return "source"

            @property
            def requires(self) -> set[str]:
                return set()

            @property
            def provides(self) -> set[str]:
                return {"offset"}

            def execute(self, ctx: Context) -> None:
                ctx["offset"] = 10.0

        class CoupA(Component):
            @property
            def name(self) -> str:
                return "coup_a"

            @property
            def requires(self) -> set[str]:
                return {"b_val", "offset"}

            @property
            def provides(self) -> set[str]:
                return {"a_val"}

            def execute(self, ctx: Context) -> None:
                ctx["a_val"] = (ctx["b_val"] + ctx["offset"]) / 2.0

        class CoupB(Component):
            @property
            def name(self) -> str:
                return "coup_b"

            @property
            def requires(self) -> set[str]:
                return {"a_val"}

            @property
            def provides(self) -> set[str]:
                return {"b_val"}

            def execute(self, ctx: Context) -> None:
                ctx["b_val"] = ctx["a_val"] / 3.0

        twin = Twin()
        twin.add_all([Source(), CoupA(), CoupB()])
        twin.set_initial_data({"a_val": 0.0, "b_val": 0.0})
        ctx = twin.run()

        # a = (b + 10) / 2, b = a / 3
        # a = (a/3 + 10)/2 → 2a = a/3 + 10 → 6a = a + 30 → a = 6.0
        # b = 2.0
        assert abs(ctx["a_val"] - 6.0) < 1e-6
        assert abs(ctx["b_val"] - 2.0) < 1e-6

    def test_convergence_error(self) -> None:
        """Non-converging system raises ConvergenceError."""

        class Diverge(Component):
            @property
            def name(self) -> str:
                return "diverge"

            @property
            def requires(self) -> set[str]:
                return {"feedback"}

            @property
            def provides(self) -> set[str]:
                return {"output"}

            def execute(self, ctx: Context) -> None:
                ctx["output"] = ctx["feedback"] * 2.0 + 1.0

        class Echo(Component):
            @property
            def name(self) -> str:
                return "echo"

            @property
            def requires(self) -> set[str]:
                return {"output"}

            @property
            def provides(self) -> set[str]:
                return {"feedback"}

            def execute(self, ctx: Context) -> None:
                ctx["feedback"] = ctx["output"]

        twin = Twin(max_iterations=5, tolerance=1e-10)
        twin.add_all([Diverge(), Echo()])
        twin.set_initial_data({"feedback": 1.0, "output": 0.0})

        with pytest.raises(ConvergenceError):
            twin.run()

    def test_custom_tolerance_and_iterations(self) -> None:
        """Custom tolerance and max_iterations are respected."""
        twin = self._make_coupled_twin()
        twin.tolerance = 1e-12
        twin.max_iterations = 200

        ctx = twin.run()
        assert abs(ctx["x"] - 0.8) < 1e-12

    def test_mixed_coupled_and_uncoupled(self) -> None:
        """Twin with both coupled and uncoupled components."""

        class Upstream(Component):
            @property
            def name(self) -> str:
                return "upstream"

            @property
            def requires(self) -> set[str]:
                return set()

            @property
            def provides(self) -> set[str]:
                return {"base"}

            def execute(self, ctx: Context) -> None:
                ctx["base"] = 5.0

        class CycA(Component):
            @property
            def name(self) -> str:
                return "cyc_a"

            @property
            def requires(self) -> set[str]:
                return {"cyc_b_out", "base"}

            @property
            def provides(self) -> set[str]:
                return {"cyc_a_out"}

            def execute(self, ctx: Context) -> None:
                ctx["cyc_a_out"] = (ctx["cyc_b_out"] + ctx["base"]) / 2.0

        class CycB(Component):
            @property
            def name(self) -> str:
                return "cyc_b"

            @property
            def requires(self) -> set[str]:
                return {"cyc_a_out"}

            @property
            def provides(self) -> set[str]:
                return {"cyc_b_out"}

            def execute(self, ctx: Context) -> None:
                ctx["cyc_b_out"] = ctx["cyc_a_out"] / 4.0

        class Downstream(Component):
            @property
            def name(self) -> str:
                return "downstream"

            @property
            def requires(self) -> set[str]:
                return {"cyc_a_out"}

            @property
            def provides(self) -> set[str]:
                return {"final"}

            def execute(self, ctx: Context) -> None:
                ctx["final"] = ctx["cyc_a_out"] * 2.0

        twin = Twin()
        twin.add_all([Upstream(), CycA(), CycB(), Downstream()])
        twin.set_initial_data({"cyc_a_out": 0.0, "cyc_b_out": 0.0})
        ctx = twin.run()

        # a = (b + 5)/2, b = a/4 → a = (a/4 + 5)/2 → 2a = a/4 + 5 → 8a = a + 20 → a = 20/7
        expected_a = 20.0 / 7.0
        assert abs(ctx["cyc_a_out"] - expected_a) < 1e-6
        assert abs(ctx["final"] - expected_a * 2.0) < 1e-6


class TestTwinErrorHandling:
    """Tests for Twin error handling."""

    def test_missing_input_key(self) -> None:
        """Missing required input key raises MissingKeysError."""
        twin = Twin()
        twin.add(InputComponent())  # Requires "raw_input"

        with pytest.raises(MissingKeysError) as exc_info:
            twin.run()  # No raw_input provided

        assert "raw_input" in str(exc_info.value)

    def test_cycle_without_initial_guess(self) -> None:
        """Cycle without initial guesses raises MissingInitialGuessError."""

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

        with pytest.raises(MissingInitialGuessError):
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


# --- Regression: convergence settings validation ---


class TestIterationSettings:
    """Twin validates its convergence settings up front."""

    @pytest.mark.parametrize("max_iterations", [0, -1, -100])
    def test_invalid_max_iterations(self, max_iterations: int) -> None:
        """max_iterations below 1 is rejected at construction."""
        with pytest.raises(ValueError, match="max_iterations"):
            Twin(max_iterations=max_iterations)

    @pytest.mark.parametrize("tolerance", [0, 0.0, -1e-9, -1.0])
    def test_invalid_tolerance(self, tolerance: float) -> None:
        """A non-positive tolerance is rejected at construction."""
        with pytest.raises(ValueError, match="tolerance"):
            Twin(tolerance=tolerance)

    def test_valid_settings_accepted(self) -> None:
        """Boundary-valid settings construct fine."""
        twin = Twin(max_iterations=1, tolerance=1e-12)

        assert twin.max_iterations == 1
        assert twin.tolerance == 1e-12

    def test_defaults_are_valid(self) -> None:
        """The default Twin constructs without complaint."""
        twin = Twin()

        assert twin.max_iterations == 100
        assert twin.tolerance == 1e-6


# --- Regression: self-coupled component execution ---


class SqrtNewton(Component):
    """Newton iteration for sqrt(4); requires and provides the same key."""

    @property
    def name(self) -> str:
        return "sqrt_newton"

    @property
    def requires(self) -> set[str]:
        return {"v"}

    @property
    def provides(self) -> set[str]:
        return {"v"}

    def execute(self, ctx: Context) -> None:
        ctx["v"] = (ctx["v"] + 4 / ctx["v"]) / 2


class TestSelfCoupledExecution:
    """A self-dependent component must be iterated, not run once."""

    def test_self_loop_converges(self) -> None:
        """The Newton iteration reaches its fixed point, not one step of it."""
        twin = Twin()
        twin.add(SqrtNewton())

        result = twin.run({"v": 1.0})

        assert result["v"] == pytest.approx(2.0)

    def test_self_loop_resolves_to_coupled_group(self) -> None:
        """validate reports the self-loop as a coupled group."""
        twin = Twin()
        twin.add(SqrtNewton())

        plan = twin.validate({"v": 1.0})

        assert len(plan) == 1
        assert isinstance(plan[0], CoupledGroup)
        assert plan[0].feedback_keys == {"v"}

    def test_self_loop_without_seed_raises(self) -> None:
        """A self-loop needs an initial guess like any other feedback key."""
        twin = Twin()
        twin.add(SqrtNewton())

        with pytest.raises(MissingInitialGuessError):
            twin.run()

    def test_non_converging_self_loop_raises(self) -> None:
        """A diverging self-loop reports ConvergenceError, not a wrong answer."""

        class Diverge(Component):
            @property
            def name(self) -> str:
                return "diverge"

            @property
            def requires(self) -> set[str]:
                return {"w"}

            @property
            def provides(self) -> set[str]:
                return {"w"}

            def execute(self, ctx: Context) -> None:
                ctx["w"] = ctx["w"] * 2 + 1

        twin = Twin(max_iterations=5)
        twin.add(Diverge())

        with pytest.raises(ConvergenceError):
            twin.run({"w": 1.0})


class TestContextDunders:
    """Context's remaining dict-like protocol methods."""

    def test_delitem_missing_key_raises(self) -> None:
        """Deleting an absent key raises KeyError."""
        ctx = Context()

        with pytest.raises(KeyError):
            del ctx["nope"]

    def test_contains(self) -> None:
        """__contains__ reflects present and absent keys."""
        ctx = Context()
        ctx["present"] = 1

        assert "present" in ctx
        assert "absent" not in ctx

    def test_len_tracks_size(self) -> None:
        """__len__ follows insertions and deletions."""
        ctx = Context()
        assert len(ctx) == 0

        ctx.update({"a": 1, "b": 2})
        assert len(ctx) == 2

        del ctx["a"]
        assert len(ctx) == 1

    def test_repr_shows_data(self) -> None:
        """__repr__ includes the underlying mapping."""
        ctx = Context()
        ctx["temperature"] = 300.0

        text = repr(ctx)
        assert text.startswith("Context(")
        assert "temperature" in text

    def test_overwrite_replaces_value(self) -> None:
        """__setitem__ on an existing key replaces rather than appends."""
        ctx = Context()
        ctx["k"] = 1
        ctx["k"] = 2

        assert ctx["k"] == 2
        assert len(ctx) == 1

