"""Tests for the Twin runner."""

import pytest

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import (
    ConvergenceError,
    CoupledGroup,
    MissingInitialGuessError,
    MissingKeysError,
    NonFiniteError,
)
from dt_tools.core.adapters import Derived, Mapped
from dt_tools.core.twin import Twin, _convergence_metric, _flatten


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
        assert twin.atol == 1e-9
        assert twin.rtol == 1e-8
        assert twin.tolerance is None

    @pytest.mark.parametrize("atol", [0, 0.0, -1e-12, -1.0])
    def test_invalid_atol(self, atol: float) -> None:
        """atol must be strictly positive -- it is the near-zero scale floor."""
        with pytest.raises(ValueError, match="atol"):
            Twin(atol=atol)

    @pytest.mark.parametrize("rtol", [-1e-12, -1.0])
    def test_invalid_rtol(self, rtol: float) -> None:
        """A negative rtol is rejected."""
        with pytest.raises(ValueError, match="rtol"):
            Twin(rtol=rtol)

    def test_zero_rtol_allowed(self) -> None:
        """rtol=0 is legal: it selects a purely absolute test."""
        twin = Twin(rtol=0.0)

        assert twin.rtol == 0.0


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


# --- Regression: mixed absolute/relative convergence ---


class LargeScaleProducer(Component):
    """Feeds a large-magnitude key back into a loop (flux-like, ~1e13)."""

    @property
    def name(self) -> str:
        return "large_producer"

    @property
    def requires(self) -> set[str]:
        return {"big"}

    @property
    def provides(self) -> set[str]:
        return {"small"}

    def execute(self, ctx: Context) -> None:
        ctx["small"] = ctx["big"] / 4.0


class LargeScaleConsumer(Component):
    """Closes the loop; fixed point is big = 2e13."""

    @property
    def name(self) -> str:
        return "large_consumer"

    @property
    def requires(self) -> set[str]:
        return {"small"}

    @property
    def provides(self) -> set[str]:
        return {"big"}

    def execute(self, ctx: Context) -> None:
        ctx["big"] = ctx["small"] + 1.5e13


class ZeroSeekingController(Component):
    """Drives its own feedback key to exactly 0.0."""

    @property
    def name(self) -> str:
        return "zero_controller"

    @property
    def requires(self) -> set[str]:
        return {"rho"}

    @property
    def provides(self) -> set[str]:
        return {"rod"}

    def execute(self, ctx: Context) -> None:
        ctx["rod"] = -ctx["rho"] * 0.5


class ZeroSeekingBalance(Component):
    """Fixed point is rho = 0.0 exactly."""

    @property
    def name(self) -> str:
        return "zero_balance"

    @property
    def requires(self) -> set[str]:
        return {"rod"}

    @property
    def provides(self) -> set[str]:
        return {"rho"}

    def execute(self, ctx: Context) -> None:
        ctx["rho"] = ctx["rod"]


class TestMixedConvergence:
    """atol + rtol must handle both very large and near-zero feedback keys."""

    def test_large_magnitude_key_converges(self) -> None:
        """A ~1e13 feedback key converges on the relative half of the test."""
        twin = Twin()
        twin.add_all([LargeScaleProducer(), LargeScaleConsumer()])

        ctx = twin.run({"big": 1.0e13, "small": 0.0})

        assert ctx["big"] == pytest.approx(2.0e13, rel=1e-6)

    def test_absolute_only_needs_a_bigger_budget(self) -> None:
        """Within one budget, mixed converges the 1e13 key and absolute cannot.

        An absolute 1e-6 on a 1e13 quantity asks for a change far below the
        ulp of the value (~2e-3), so it can only ever succeed by landing on
        an exact floating-point fixed point -- which takes far longer, and
        for a nonlinear loop may never happen at all.
        """
        budget = 18
        inputs = {"big": 1.0e13, "small": 0.0}

        mixed = Twin(max_iterations=budget)
        mixed.add_all([LargeScaleProducer(), LargeScaleConsumer()])
        assert mixed.run(inputs)["big"] == pytest.approx(2.0e13, rel=1e-6)

        absolute = Twin(max_iterations=budget, rtol=0.0, atol=1e-6)
        absolute.add_all([LargeScaleProducer(), LargeScaleConsumer()])
        with pytest.raises(ConvergenceError):
            absolute.run(inputs)

    def test_key_converging_to_zero_converges(self) -> None:
        """A feedback key heading to 0.0 converges on the absolute half.

        A purely relative test never converges here: the change and the
        value shrink at the same rate, so their ratio is constant.
        """
        twin = Twin()
        twin.add_all([ZeroSeekingController(), ZeroSeekingBalance()])

        ctx = twin.run({"rho": 1.0e-3})

        assert ctx["rho"] == pytest.approx(0.0, abs=1e-8)

    def test_key_converging_to_zero_fails_a_purely_relative_test(self) -> None:
        """With atol driven to nothing, the zero-seeking key cannot converge."""
        twin = Twin(atol=1e-300, rtol=1e-8, max_iterations=50)
        twin.add_all([ZeroSeekingController(), ZeroSeekingBalance()])

        with pytest.raises(ConvergenceError):
            twin.run({"rho": 1.0e-3})

    def test_mixed_scales_in_one_group(self) -> None:
        """One group holding both a 1e13 key and a ~1 key converges."""

        class Coupler(Component):
            @property
            def name(self) -> str:
                return "coupler"

            @property
            def requires(self) -> set[str]:
                return {"huge"}

            @property
            def provides(self) -> set[str]:
                return {"tiny"}

            def execute(self, ctx: Context) -> None:
                ctx["tiny"] = ctx["huge"] * 1e-13

        class Backfeed(Component):
            @property
            def name(self) -> str:
                return "backfeed"

            @property
            def requires(self) -> set[str]:
                return {"tiny"}

            @property
            def provides(self) -> set[str]:
                return {"huge"}

            def execute(self, ctx: Context) -> None:
                ctx["huge"] = 1e13 + ctx["tiny"] * 1e12

        twin = Twin()
        twin.add_all([Coupler(), Backfeed()])

        ctx = twin.run({"huge": 1.0e13, "tiny": 0.0})

        assert ctx["huge"] > 1e13
        assert 0.0 < ctx["tiny"] < 100.0


class TestDeprecatedTolerance:
    """The old absolute-only tolerance keeps working, loudly."""

    def test_tolerance_still_converges(self) -> None:
        """A legacy tolerance value still drives convergence."""
        twin = Twin(tolerance=1e-10)
        twin.add_all([ZeroSeekingController(), ZeroSeekingBalance()])

        with pytest.deprecated_call():
            ctx = twin.run({"rho": 1.0e-3})

        assert ctx["rho"] == pytest.approx(0.0, abs=1e-9)

    def test_tolerance_warns(self) -> None:
        """Using tolerance emits a DeprecationWarning naming the replacement."""
        twin = Twin(tolerance=1e-8)
        twin.add_all([ZeroSeekingController(), ZeroSeekingBalance()])

        with pytest.warns(DeprecationWarning, match="atol and rtol"):
            twin.run({"rho": 1.0e-3})

    def test_tolerance_assigned_after_construction_takes_effect(self) -> None:
        """tolerance set post-construction is honoured, not just at __init__."""
        twin = Twin()
        twin.tolerance = 1e-11

        with pytest.deprecated_call():
            twin.add_all([ZeroSeekingController(), ZeroSeekingBalance()])
            twin.run({"rho": 1.0e-3})

    def test_tolerance_is_absolute_only(self) -> None:
        """tolerance maps to rtol=0, so a large-scale key stays hard to converge."""
        twin = Twin(tolerance=1e-6, max_iterations=18)
        twin.add_all([LargeScaleProducer(), LargeScaleConsumer()])

        with pytest.raises(ConvergenceError), pytest.deprecated_call():
            twin.run({"big": 1.0e13, "small": 0.0})


class TestConvergenceDiagnostics:
    """ConvergenceError should say which key failed and why."""

    def _failing_twin(self) -> Twin:
        twin = Twin(rtol=0.0, atol=1e-6, max_iterations=20)
        twin.add_all([LargeScaleProducer(), LargeScaleConsumer()])
        return twin

    def test_names_the_worst_key(self) -> None:
        """The offending feedback key is reported."""
        with pytest.raises(ConvergenceError) as exc_info:
            self._failing_twin().run({"big": 1.0e13, "small": 0.0})

        assert exc_info.value.worst_key in {"big", "small"}

    def test_reports_tolerances_in_force(self) -> None:
        """The error carries the atol/rtol actually used."""
        with pytest.raises(ConvergenceError) as exc_info:
            self._failing_twin().run({"big": 1.0e13, "small": 0.0})

        assert exc_info.value.atol == 1e-6
        assert exc_info.value.rtol == 0.0

    def test_message_shows_scale_mismatch(self) -> None:
        """The message contrasts the change against what was allowed."""
        with pytest.raises(ConvergenceError) as exc_info:
            self._failing_twin().run({"big": 1.0e13, "small": 0.0})

        message = str(exc_info.value)
        assert "worst key" in message
        assert "allows |change| <=" in message
        assert "normalised error" in message


class TestConvergenceCriterion:
    """Unit tests for the mixed criterion itself, independent of any model."""

    def test_scale_awareness_for_large_values(self) -> None:
        """A 1e-7 relative change passes mixed but not absolute-only."""
        old = {"flux": 1.0e13}
        new = {"flux": 1.0e13 + 1.0e6}

        absolute, _, _, _ = _convergence_metric(old, new, atol=1e-6, rtol=0.0)
        mixed, _, _, _ = _convergence_metric(old, new, atol=1e-9, rtol=1e-6)

        assert absolute > 1e11  # hopeless
        assert mixed < 1.0  # converged

    def test_absolute_floor_near_zero(self) -> None:
        """A 50% relative change at 1e-12 passes mixed but not relative-only."""
        old = {"rho": 2.0e-12}
        new = {"rho": 1.0e-12}

        relative, _, _, _ = _convergence_metric(old, new, atol=1e-300, rtol=1e-8)
        mixed, _, _, _ = _convergence_metric(old, new, atol=1e-9, rtol=1e-8)

        assert relative > 1.0  # never converges
        assert mixed < 1.0  # converged

    def test_reports_the_worst_key(self) -> None:
        """The worst-scoring key is identified, not merely the largest change."""
        old = {"flux": 1.0e13, "rho": 0.0}
        new = {"flux": 1.0e13 + 1.0, "rho": 1.0e-3}

        _, key, delta, value = _convergence_metric(old, new, atol=1e-9, rtol=1e-8)

        # flux moved by 1.0 but that is tiny relative to 1e13;
        # rho moved by only 1e-3 yet is far outside its own allowance.
        assert key == "rho"
        assert delta == pytest.approx(1.0e-3)
        assert value == pytest.approx(1.0e-3)

    def test_no_feedback_keys_is_converged(self) -> None:
        """An empty feedback set scores zero rather than raising."""
        error, key, _, _ = _convergence_metric({}, {}, atol=1e-9, rtol=1e-8)

        assert error == 0.0
        assert key is None

    def test_unchanged_values_score_zero(self) -> None:
        """Identical sweeps converge immediately."""
        values = {"a": 1.0e13, "b": 0.0, "c": -3.5}

        error, _, _, _ = _convergence_metric(values, dict(values), 1e-9, 1e-8)

        assert error == 0.0

    def test_non_numeric_counts_as_unconverged_when_changed(self) -> None:
        """A flipped non-numeric flag blocks convergence."""
        changed, _, _, _ = _convergence_metric(
            {"mode": "startup"}, {"mode": "power"}, atol=1e-9, rtol=1e-8
        )
        same, _, _, _ = _convergence_metric(
            {"mode": "power"}, {"mode": "power"}, atol=1e-9, rtol=1e-8
        )

        assert changed > 1.0
        assert same == 0.0


# --- Regression: the two-phase step ---


class Driver(Component):
    """Publishes a value derived from a seeded input."""

    @property
    def name(self) -> str:
        return "driver"

    @property
    def requires(self) -> set[str]:
        return {"seed"}

    @property
    def provides(self) -> set[str]:
        return {"driver_out"}

    def execute(self, ctx: Context) -> None:
        ctx["driver_out"] = ctx["seed"] * 2.0


class Recorder(Component):
    """Counts execute and finalize calls, and keeps what it saw."""

    def __init__(self) -> None:
        self.executes = 0
        self.finalizes = 0
        self.seen: list[float] = []

    @property
    def name(self) -> str:
        return "recorder"

    @property
    def requires(self) -> set[str]:
        return set()

    @property
    def provides(self) -> set[str]:
        return {"recorder_out"}

    @property
    def finalizes_from(self) -> set[str]:
        return {"driver_out"}

    def execute(self, ctx: Context) -> None:
        self.executes += 1
        ctx["recorder_out"] = 0.0

    def finalize_step(self, ctx) -> None:
        self.finalizes += 1
        self.seen.append(ctx["driver_out"])


class TestStep:
    """Twin.step() runs the plan, then advances component state."""

    @staticmethod
    def _twin() -> tuple[Twin, Recorder]:
        recorder = Recorder()
        twin = Twin()
        twin.add_all([Driver(), recorder])
        return twin, recorder

    def test_step_finalizes_once_per_component(self) -> None:
        """One step means exactly one finalize call."""
        twin, recorder = self._twin()

        twin.step({"seed": 1.0})

        assert recorder.finalizes == 1

    def test_run_does_not_finalize(self) -> None:
        """run() evaluates without advancing state."""
        twin, recorder = self._twin()

        twin.run({"seed": 1.0})

        assert recorder.finalizes == 0
        assert recorder.executes == 1

    def test_finalize_sees_the_completed_plan(self) -> None:
        """finalize_step runs after every component, not interleaved."""
        twin, recorder = self._twin()

        twin.step({"seed": 3.0})

        # driver_out is only available once driver has run
        assert recorder.seen == [6.0]

    def test_state_advances_across_steps(self) -> None:
        """Repeated steps accumulate state inside the component."""
        twin, recorder = self._twin()

        for value in (1.0, 2.0, 3.0):
            twin.step({"seed": value})

        assert recorder.seen == [2.0, 4.0, 6.0]
        assert recorder.finalizes == 3

    def test_step_returns_the_context(self) -> None:
        """step() hands back the same context run() would."""
        twin, _ = self._twin()

        ctx = twin.step({"seed": 2.0})

        assert ctx["driver_out"] == 4.0

    def test_default_finalize_is_a_noop(self) -> None:
        """Components that never override finalize_step are unaffected."""
        twin = Twin()
        twin.add_all([InputComponent(), ComputeComponent()])

        ctx = twin.step({"raw_input": 5.0})

        assert ctx["result"] == 20.0

    def test_finalize_runs_after_a_coupled_group_converges(self) -> None:
        """A finalize read of a feedback key sees the converged value."""

        class Watcher(Component):
            def __init__(self) -> None:
                self.seen: list[float] = []

            name = "watcher"
            requires = set()
            provides = {"watcher_out"}
            finalizes_from = {"x"}

            def execute(self, ctx: Context) -> None:
                ctx["watcher_out"] = 0.0

            def finalize_step(self, ctx) -> None:
                self.seen.append(ctx["x"])

        class CompX(Component):
            name = "comp_x"
            requires = {"y"}
            provides = {"x"}

            def execute(self, ctx: Context) -> None:
                ctx["x"] = (ctx["y"] + 1.0) / 2.0

        class CompY(Component):
            name = "comp_y"
            requires = {"x"}
            provides = {"y"}

            def execute(self, ctx: Context) -> None:
                ctx["y"] = (ctx["x"] + 1.0) / 3.0

        watcher = Watcher()
        twin = Twin()
        twin.add_all([CompX(), CompY(), watcher])
        twin.set_initial_data({"x": 0.0, "y": 0.0})

        twin.step()

        # x = (y+1)/2, y = (x+1)/3  ->  x = 0.8
        assert watcher.seen == [pytest.approx(0.8)]
        assert len(watcher.seen) == 1  # once, not once per sweep


class TestFinalizeContextIsReadOnly:
    """finalize_step may not write to the context."""

    @staticmethod
    def _run(finalize_body) -> None:
        class Writer(Component):
            name = "writer"
            requires = {"seed"}
            provides = {"writer_out"}
            finalizes_from = {"seed"}

            def execute(self, ctx: Context) -> None:
                ctx["writer_out"] = 1.0

            def finalize_step(self, ctx) -> None:
                finalize_body(ctx)

        twin = Twin()
        twin.add(Writer())
        twin.step({"seed": 1.0})

    def test_setitem_raises(self) -> None:
        """Assigning a key during finalize is rejected."""

        def write(ctx):
            ctx["sneaky"] = 1.0

        with pytest.raises(TypeError, match="does not support item assignment"):
            self._run(write)

    def test_delitem_raises(self) -> None:
        """Deleting a key during finalize is rejected."""

        def delete(ctx):
            del ctx["seed"]

        with pytest.raises(TypeError, match="does not support item deletion"):
            self._run(delete)

    def test_the_underlying_context_is_unchanged(self) -> None:
        """A blocked write leaves no trace in the real context."""
        twin = Twin()
        captured: list = []

        class Peek(Component):
            name = "peek"
            requires = {"seed"}
            provides = {"peek_out"}
            finalizes_from = {"seed"}

            def execute(self, ctx: Context) -> None:
                ctx["peek_out"] = 1.0

            def finalize_step(self, ctx) -> None:
                captured.append(dict(ctx))

        twin.add(Peek())
        ctx = twin.step({"seed": 1.0})

        assert "sneaky" not in ctx
        assert captured == [{"seed": 1.0, "peek_out": 1.0}]

    def test_reads_still_work(self) -> None:
        """Reading is unaffected -- the view is a Mapping."""
        captured: list = []

        def body(ctx):
            captured.append((ctx["seed"], "seed" in ctx, len(ctx) > 0))

        self._run(body)
        assert captured == [(1.0, True, True)]


class TestComponentOwnedHistory:
    """A component may keep as much history as its scheme needs."""

    def test_multi_level_history(self) -> None:
        """A BDF-style component retains several past values."""

        class HistoryKeeper(Component):
            def __init__(self, depth: int) -> None:
                self.history: list[float] = []
                self._depth = depth

            name = "history_keeper"
            requires = set()
            provides = {"levels"}
            finalizes_from = {"driver_out"}

            def execute(self, ctx: Context) -> None:
                ctx["levels"] = float(len(self.history))

            def finalize_step(self, ctx) -> None:
                self.history.append(ctx["driver_out"])
                del self.history[: -self._depth]

        keeper = HistoryKeeper(depth=3)
        twin = Twin()
        twin.add_all([Driver(), keeper])

        for value in (1.0, 2.0, 3.0, 4.0, 5.0):
            twin.step({"seed": value})

        assert keeper.history == [6.0, 8.0, 10.0]

    def test_history_depth_is_invisible_to_the_graph(self) -> None:
        """Keeping more history does not change the resolved plan."""

        class Deep(Component):
            def __init__(self) -> None:
                self.history: list[float] = []

            name = "deep"
            requires = set()
            provides = {"deep_out"}
            finalizes_from = {"driver_out"}

            def execute(self, ctx: Context) -> None:
                ctx["deep_out"] = 0.0

            def finalize_step(self, ctx) -> None:
                self.history.append(ctx["driver_out"])

        twin = Twin()
        twin.add_all([Driver(), Deep()])

        plan = twin.validate({"seed": 1.0})

        assert [step.name for step in plan] == ["deep", "driver"]


class TestArrayFeedbackKeys:
    """A feedback key holding a vector.

    Before this was handled, such a group raised numpy's "truth value of an
    array is ambiguous" from inside the convergence metric -- an opaque
    failure a long way from its cause.  Profiles and reduced states are
    ordinary things for a component to exchange, so the metric reduces an
    array by its worst element.
    """

    @staticmethod
    def _twin(gain: float, **kwargs) -> Twin:
        """A two-component cycle exchanging a length-3 vector."""
        import numpy as np

        class Damped(Component):
            name = "damped"
            requires = {"y"}
            provides = {"x"}

            def execute(self, ctx):
                ctx["x"] = np.asarray(ctx["y"], dtype=float) * gain

        class Offset(Component):
            name = "offset"
            requires = {"x"}
            provides = {"y"}

            def execute(self, ctx):
                ctx["y"] = np.asarray(ctx["x"], dtype=float) + np.array([1.0, 2.0, 3.0])

        return Twin(**kwargs).add_all([Damped(), Offset()])

    def test_a_vector_cycle_converges(self) -> None:
        """x = gain*(x + b) has the fixed point b*gain/(1-gain)."""
        import numpy as np

        ctx = self._twin(0.5).run({"x": np.zeros(3)})
        assert ctx["x"] == pytest.approx(np.array([1.0, 2.0, 3.0]))

    def test_the_worst_element_decides(self) -> None:
        """One unconverged entry holds the whole key back."""
        old = {"k": [1.0, 2.0, 3.0]}
        new = {"k": [1.0, 2.0, 3.5]}
        error, key, delta, _ = _convergence_metric(old, new, 1e-9, 1e-8)
        assert key == "k"
        assert delta == pytest.approx(0.5)
        assert error > 1.0

    def test_an_unchanged_vector_scores_zero(self) -> None:
        """No movement, no error."""
        old = {"k": [1.0, 2.0]}
        assert _convergence_metric(old, {"k": [1.0, 2.0]}, 1e-9, 1e-8)[0] == 0.0

    def test_a_diverging_vector_raises_convergence_error(self) -> None:
        """Not a numpy ValueError, which is what it used to do."""
        import numpy as np

        with pytest.raises(ConvergenceError):
            self._twin(1.5, max_iterations=20).run({"x": np.zeros(3)})

    def test_a_length_change_counts_as_unconverged(self) -> None:
        """Nothing sensible to compare, so it must not look converged."""
        error, _, _, _ = _convergence_metric(
            {"k": [1.0]}, {"k": [1.0, 2.0]}, 1e-9, 1e-8
        )
        assert error > 1.0

    def test_an_empty_vector_is_trivially_converged(self) -> None:
        """Nothing to move, so nothing to converge."""
        assert _convergence_metric({"k": []}, {"k": []}, 1e-9, 1e-8)[0] == 0.0

    def test_multidimensional_arrays_are_flattened(self) -> None:
        """Iterating a 2-D array gives rows, which are not numbers."""
        import numpy as np

        error, _, delta, _ = _convergence_metric(
            {"k": np.zeros((2, 2))}, {"k": np.ones((2, 2))}, 1e-9, 1e-8
        )
        assert delta == pytest.approx(1.0)
        assert error > 1.0

    def test_scalars_are_unaffected(self) -> None:
        """The array branch must not change what scalars already did."""
        assert _convergence_metric({"k": 1.0}, {"k": 1.0}, 1e-9, 1e-8)[0] == 0.0
        error, _, delta, value = _convergence_metric(
            {"k": 2.0}, {"k": 2.5}, 1e-9, 1e-8
        )
        assert delta == pytest.approx(0.5) and value == pytest.approx(2.5)
        assert error == pytest.approx(0.5 / (1e-9 + 1e-8 * 2.5))

    def test_non_numeric_values_still_score_zero_or_one(self) -> None:
        """The old fallback survives for things that are not numbers."""
        assert _convergence_metric({"k": "a"}, {"k": "a"}, 1e-9, 1e-8)[1] == "k"
        assert _convergence_metric({"k": "a"}, {"k": "a"}, 1e-9, 1e-8)[2] == 0.0
        assert _convergence_metric({"k": "a"}, {"k": "b"}, 1e-9, 1e-8)[2] == 1.0

    def test_a_mapping_is_compared_by_equality_not_by_its_keys(self) -> None:
        """Iterating a dict yields keys, which are not what changed.

        A dict keyed by numbers would otherwise report those keys as its
        value and look converged however far the values moved.
        """
        before = {"k": {1.0: "a", 2.0: "b"}}
        after = {"k": {1.0: "CHANGED", 2.0: "ALSO"}}
        assert _flatten(before["k"]) is None
        assert _convergence_metric(before, after, 1e-9, 1e-8)[0] > 1.0
        assert _convergence_metric(before, dict(before), 1e-9, 1e-8)[0] == 0.0

    def test_a_mapping_of_numbers_is_measured_by_its_values(self) -> None:
        """A cross-section set is a feedback key like any other.

        Falling back to equality would score it 1.0 for any change at all,
        so a group holding one could never converge.
        """
        before = {"k": {"a": 1.0, "b": [2.0, 3.0]}}
        after = {"k": {"a": 1.0, "b": [2.0, 3.5]}}
        assert _flatten(before["k"]) == (1.0, 2.0, 3.0)
        _, _, delta, value = _convergence_metric(before, after, 1e-9, 1e-8)
        assert delta == pytest.approx(0.5)
        assert value == pytest.approx(3.5)
        assert _convergence_metric(before, before, 1e-9, 1e-8)[0] == 0.0

    def test_a_mapping_whose_entries_changed_shape_is_unconverged(
        self,
    ) -> None:
        """Nothing sensible to compare element by element."""
        before = {"k": {"a": [1.0]}}
        after = {"k": {"a": [1.0, 2.0]}}
        assert _convergence_metric(before, after, 1e-9, 1e-8)[0] > 1.0

    def test_an_object_iterated_by_index_does_not_raise(self) -> None:
        """An xs_tools XSSet is keyed by strings and has no __iter__.

        Python falls back to iterating it by index, so item 0 raises a
        KeyError -- which the guard has to treat as "not numeric" rather
        than let out into the middle of a coupled solve.
        """

        class KeyedByName:
            # No __iter__ and no keys(), so the last resort is index
            # iteration, and this raises something that is not a TypeError.
            def __getitem__(self, name):
                """Look a name up, as a set of named arrays does."""
                return {"a": 1.0}[name]

        assert _flatten(KeyedByName()) is None
        assert _convergence_metric(
            {"k": KeyedByName()}, {"k": KeyedByName()}, 1e-9, 1e-8
        )[0] > 1.0

    def test_an_object_whose_ravel_takes_arguments_does_not_raise(self) -> None:
        """ravel is a duck-typing hook, so something else may own the name."""

        class NotAnArray:
            # The signature is the point: ravel() with no arguments raises.
            def ravel(self, order):  # pylint: disable=unused-argument
                """Something else's ravel, which takes an argument."""
                return [1.0]

        assert _flatten(NotAnArray()) is None

    def test_a_ragged_non_numeric_comparison_does_not_raise(self) -> None:
        """The ambiguous-truth-value crash, guarded at its source."""
        import numpy as np

        error, _, _, _ = _convergence_metric(
            {"k": np.array(["a", "b"])}, {"k": np.array(["a", "c"])}, 1e-9, 1e-8
        )
        assert error > 1.0

    def test_a_sequence_of_sequences_is_flattened_through(self) -> None:
        """A Mapped gather of one profile per member."""
        assert _flatten(([1.0, 2.0], [3.0])) == (1.0, 2.0, 3.0)
        assert _flatten(((1.0, 2.0), (3.0, 4.0))) == (1.0, 2.0, 3.0, 4.0)

    def test_a_non_numeric_leaf_still_refuses(self) -> None:
        """One level down or ten, a leaf has to be a number."""
        assert _flatten(([1.0], "x")) is None
        assert _flatten(([1.0], [None])) is None

    def test_a_string_item_is_not_followed(self) -> None:
        """Iterating a one-character string yields that string again."""
        assert _flatten("abc") is None
        assert _flatten(["a"]) is None

    def test_gathered_arrays_converge_inside_a_cycle(self) -> None:
        """A Mapped gather of one array per member, as a feedback key.

        ``==`` on two tuples of arrays has no truth value, so the group
        could not tell whether the key had moved and every sweep scored a
        change of 1.0 until the iteration limit.
        """
        import numpy as np

        class Profile(Component):
            """A member publishing a profile rather than a number."""

            name = "profile"
            requires = {"x", "level"}
            provides = {"shape"}

            def execute(self, ctx):
                """Publish three points scaled by the shared level."""
                ctx["shape"] = (
                    np.array([1.0, 2.0, 3.0]) * ctx["x"] * ctx["level"]
                )

        twin = (
            Twin(max_iterations=50)
            .add(Mapped(lambda index: Profile(), 2,
                        scatter={"x": "xs"}, prefix="pin_"))
            .add(Derived(
                "level",
                lambda ctx: 1.0 + 0.01 * sum(
                    float(profile.sum()) for profile in ctx["pin_shape"]
                ),
                requires={"pin_shape"},
            ))
        )
        context = twin.run({"xs": (1.0, 2.0), "level": 1.0, "pin_shape": ()})
        # level = 1 + 0.01 * 6 * level * (1 + 2), so level = 1 / 0.82.
        assert context["level"] == pytest.approx(1.0 / 0.82)

    def test_a_gathered_profile_is_scored_elementwise(self) -> None:
        """It used to report a change of 1.0 whatever the values did."""
        old = {"k": ([1.0, 2.0], [3.0])}
        error, _, delta, _ = _convergence_metric(
            old, {"k": ([1.0, 2.0], [3.0])}, 1e-9, 1e-8
        )
        assert error == 0.0
        assert delta == 0.0
        _, _, delta, _ = _convergence_metric(
            old, {"k": ([1.0, 2.0], [3.5])}, 1e-9, 1e-8
        )
        assert delta == pytest.approx(0.5)


class TestDuplicateNames:
    """A name already in the twin is refused when it is added."""

    def named(self, name, key):
        """A component with the given name providing the given key."""

        class Named(Component):
            """A one-key component."""

            def __init__(self):
                self._name, self._key = name, key

            name = property(lambda self: self._name)
            requires = property(lambda self: set())
            provides = property(lambda self: {self._key})

            def execute(self, ctx):
                """Publish the key."""
                ctx[self._key] = 1.0

        return Named()

    def test_add_refuses_a_name_already_present(self) -> None:
        """Rather than dropping the first component at resolve time."""
        twin = Twin().add(self.named("dup", "a"))
        with pytest.raises(ValueError, match="dup"):
            twin.add(self.named("dup", "b"))

    def test_add_all_refuses_one_too(self) -> None:
        """Both within the batch and against what is already there."""
        with pytest.raises(ValueError, match="dup"):
            Twin().add_all([self.named("dup", "a"), self.named("dup", "b")])
        twin = Twin().add(self.named("dup", "a"))
        with pytest.raises(ValueError, match="dup"):
            twin.add_all([self.named("dup", "b")])

    def test_the_message_says_what_to_do(self) -> None:
        """Two instances of one class is how this happens."""
        twin = Twin().add(self.named("dup", "a"))
        try:
            twin.add(self.named("dup", "b"))
        except ValueError as error:
            assert "unique" in str(error)

    def test_the_component_is_not_added(self) -> None:
        """A refused add leaves the twin as it was."""
        twin = Twin().add(self.named("dup", "a"))
        with pytest.raises(ValueError):
            twin.add(self.named("dup", "b"))
        assert len(twin.components) == 1

    def test_distinct_names_are_unaffected(self) -> None:
        """The ordinary path still chains."""
        twin = Twin().add(self.named("one", "a")).add(self.named("two", "b"))
        assert twin.run()["a"] == 1.0
        assert len(twin.components) == 2


class Spoiler(Component):
    """Half a cycle that writes whatever it is told, however unphysical."""

    def __init__(self, value):
        self.value = value

    name = "spoiler"
    requires = {"q"}
    provides = {"p"}

    def execute(self, ctx):
        """Publish the planted value."""
        ctx["p"] = self.value


class Leg(Component):
    """The other half, so the two form a cycle."""

    name = "leg"
    requires = {"p"}
    provides = {"q"}

    def execute(self, ctx):
        """An ordinary affine step, over a scalar or a profile."""
        value = ctx["p"]
        try:
            magnitude = float(value)
        except TypeError:
            magnitude = sum(float(item) for item in value)
        ctx["q"] = 0.5 * magnitude + 1.0


class TestNonFiniteValues:
    """A NaN or an infinity fails the solve rather than settling it."""

    def coupled(self, value, **settings):
        """A two-component cycle whose first leg plants *value*."""
        settings.setdefault("max_iterations", 50)
        return Twin(**settings).add(Spoiler(value)).add(Leg())

    def test_a_nan_fails_on_the_first_judged_sweep(self) -> None:
        """Not after burning the whole iteration budget."""
        twin = self.coupled(float("nan"))
        with pytest.raises(NonFiniteError) as caught:
            twin.run({"p": 1.0, "q": 1.0})
        assert caught.value.iterations == 1

    def test_the_message_names_the_key_and_the_reason(self) -> None:
        """Both, because a bare 'did not converge' sends you hunting."""
        twin = self.coupled(float("nan"))
        with pytest.raises(NonFiniteError, match="non-finite"):
            twin.run({"p": 1.0, "q": 1.0})
        try:
            twin.run({"p": 1.0, "q": 1.0})
        except NonFiniteError as error:
            assert "'p'" in str(error)

    def test_an_infinity_fails_the_same_way(self) -> None:
        """An overflow is as unjudgeable as a NaN."""
        with pytest.raises(NonFiniteError):
            self.coupled(float("inf")).run({"p": 1.0, "q": 1.0})

    def test_it_is_still_a_convergence_error(self) -> None:
        """So existing handling keeps working."""
        with pytest.raises(ConvergenceError):
            self.coupled(float("nan")).run({"p": 1.0, "q": 1.0})

    def test_a_nan_inside_a_sequence_is_caught(self) -> None:
        """The element decides, and max() would have hidden it."""
        with pytest.raises(NonFiniteError):
            self.coupled([1.0, float("nan"), 3.0]).run(
                {"p": [1.0, 2.0, 3.0], "q": 1.0}
            )

    def test_a_nan_after_a_finite_element_is_caught(self) -> None:
        """max() returns the finite one when the NaN is not first."""
        old = {"k": [1.0, 1.0]}
        new = {"k": [1.0, float("nan")]}
        error, key, delta, _ = _convergence_metric(old, new, 1e-9, 1e-8)
        assert key == "k"
        assert error == float("inf")
        assert delta == float("inf")

    def test_the_verdict_does_not_depend_on_key_order(self) -> None:
        """A NaN compares false either way, so order used to decide it."""
        finite = ("a", 1.0, 1.0)
        spoilt = ("b", 1.0, float("nan"))
        forwards = _convergence_metric(
            {finite[0]: finite[1], spoilt[0]: spoilt[1]},
            {finite[0]: finite[2], spoilt[0]: spoilt[2]},
            1e-9,
            1e-8,
        )
        backwards = _convergence_metric(
            {spoilt[0]: spoilt[1], finite[0]: finite[1]},
            {spoilt[0]: spoilt[2], finite[0]: finite[2]},
            1e-9,
            1e-8,
        )
        # The tuples hold a NaN, which is never equal to itself, so the
        # verdict is compared rather than the whole payload.
        assert forwards[0] == backwards[0] == float("inf")
        assert forwards[1] == backwards[1] == "b"
        assert forwards[2] == backwards[2] == float("inf")

    def test_two_non_finite_keys_report_the_first_by_name(self) -> None:
        """So the message is the same whatever order they were visited in."""
        nan = float("nan")
        error, key, _, _ = _convergence_metric(
            {"zulu": 1.0, "alpha": 1.0}, {"zulu": nan, "alpha": nan}, 1e-9, 1e-8
        )
        assert error == float("inf")
        assert key == "alpha"

    def test_a_finite_solve_is_untouched(self) -> None:
        """The guard costs the ordinary path nothing."""
        result = self.coupled(2.0).run({"p": 0.0, "q": 0.0})
        assert result["p"] == 2.0
        assert result["q"] == pytest.approx(2.0)
