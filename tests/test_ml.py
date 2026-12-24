"""Tests for wrapping a trained prediction strategy as a component.

These run without ml_tools installed.  That is the point of the ``predict``
seam: the component reads feature names by duck typing and only the
prediction call needs ml_tools' containers, so a stub strategy exercises
everything except that one function.  One test at the end uses the real
package when it is available.
"""

import math

import numpy as np
import pytest

from dt_tools import Component, Twin
from dt_tools.components import ReactivityFeedback
from dt_tools.components.ml import (
    PredictionComponent,
    PredictionParameter,
    mltools_predict,
)
from tests.fixed import refused


class StubStrategy:
    """A trained strategy, without any of the machinery.

    Shaped like an ml_tools strategy: ``input_features`` is a mapping from
    name to feature processor, ``predicted_feature_names`` is ordered, and
    predictions come back as arrays even for scalar quantities.
    """

    def __init__(self, inputs=("a", "b"), outputs=("y",), trained=True, fn=None):
        self.input_features = {name: None for name in inputs}
        self.predicted_feature_names = list(outputs)
        # camelCase because that is ml_tools' attribute name; a stub that
        # renamed it would not stand in for the real thing.
        self.isTrained = trained  # pylint: disable=invalid-name
        self._fn = fn or (lambda values: sum(values.values()))
        self.calls = 0

    def __call__(self, _strategy, values):
        """Stand in for the predict seam, returning float32 arrays."""
        self.calls += 1
        result = self._fn(values)
        if not isinstance(result, dict):
            result = {self.predicted_feature_names[0]: result}
        return {
            name: np.asarray(value, dtype="float32").reshape(-1)
            for name, value in result.items()
        }


def component(strategy=None, **kwargs):
    """Build a component wired to a stub's own predict."""
    strategy = strategy or StubStrategy()
    kwargs.setdefault("predict", strategy)
    return PredictionComponent(strategy, **kwargs)


class TestFeaturesComeFromTheStrategy:
    """The whole point: nothing about the wiring is restated by the caller."""

    def test_requires_is_the_strategys_inputs(self) -> None:
        """requires comes straight off the strategy."""
        strategy = StubStrategy(inputs=("burnup", "power", "flux"))
        assert component(strategy).requires == {"burnup", "power", "flux"}

    def test_provides_is_the_strategys_outputs(self) -> None:
        """provides likewise, with nothing restated."""
        strategy = StubStrategy(outputs=("cips_index", "margin"))
        assert component(strategy).provides == {"cips_index", "margin"}

    def test_feature_names_are_context_keys(self) -> None:
        """No mapping layer: a feature name is the key it reads or writes."""
        strategy = StubStrategy(inputs=("x",), outputs=("z",))
        comp = component(strategy)
        ctx = {"x": 2.0}
        comp.execute(ctx)
        assert ctx["z"] == pytest.approx(2.0)

    def test_input_order_is_preserved(self) -> None:
        """Order matters to a model even though a set does not preserve it."""
        strategy = StubStrategy(inputs=("z", "a", "m"))
        assert component(strategy).input_names == ("z", "a", "m")

    def test_a_dict_or_a_list_of_features_both_work(self) -> None:
        """ml_tools uses a dict for inputs and a list for outputs."""
        strategy = StubStrategy()
        strategy.input_features = ["p", "q"]
        assert component(strategy).requires == {"p", "q"}


class TestExecution:
    """Gather, predict, scatter."""

    def test_writes_every_declared_output(self) -> None:
        """Each predicted feature lands under its own name."""
        strategy = StubStrategy(outputs=("y", "w"))
        comp = component(
            strategy, predict=lambda s, v: {"y": np.array([1.0]), "w": np.array([2.0])}
        )
        ctx: dict = {"a": 0.0, "b": 0.0}
        comp.execute(ctx)
        assert ctx["y"] == pytest.approx(1.0) and ctx["w"] == pytest.approx(2.0)

    def test_reads_only_the_declared_inputs(self) -> None:
        """Extra context keys are none of the model's business."""
        seen = {}

        def spy(_strategy, values):
            seen.update(values)
            return {"y": np.array([0.0])}

        comp = component(StubStrategy(inputs=("a",)), predict=spy)
        comp.execute({"a": 1.0, "unrelated": 99.0})
        assert set(seen) == {"a"}

    def test_missing_input_raises_by_name(self) -> None:
        """A missing context key says which one."""
        with pytest.raises(KeyError, match="b"):
            component().execute({"a": 1.0})

    def test_a_declared_output_the_model_omits_is_caught(self) -> None:
        """Otherwise a provided key silently never appears."""
        comp = component(
            StubStrategy(outputs=("y", "w")), predict=lambda s, v: {"y": np.array([1.0])}
        )
        with pytest.raises(KeyError, match="declared 'w'"):
            comp.execute({"a": 1.0, "b": 2.0})

    def test_execute_is_repeatable(self) -> None:
        """A trained model is pure, which Gauss-Seidel requires."""
        comp = component()
        ctx = {"a": 2.0, "b": 3.0}
        for _ in range(10):
            comp.execute(ctx)
        assert ctx["y"] == pytest.approx(5.0)

    def test_no_finalize_step_of_its_own(self) -> None:
        """Stateless, so it inherits the base class no-op."""
        comp = component()
        assert comp.finalizes_from == set()
        assert comp.finalize_step({}) is None


class TestScalarUnwrapping:
    """A model returns arrays; a twin wants numbers."""

    def test_size_one_becomes_a_float(self) -> None:
        """The common case: a scalar quantity returned as an array."""
        comp = component(predict=lambda s, v: {"y": np.array([3.5], dtype="float32")})
        ctx: dict = {"a": 0.0, "b": 0.0}
        comp.execute(ctx)
        assert isinstance(ctx["y"], float) and ctx["y"] == pytest.approx(3.5)

    def test_a_zero_dimensional_array_becomes_a_float(self) -> None:
        """So does a bare numpy scalar."""
        comp = component(predict=lambda s, v: {"y": np.float32(2.25)})
        ctx: dict = {"a": 0.0, "b": 0.0}
        comp.execute(ctx)
        assert isinstance(ctx["y"], float)

    def test_a_profile_passes_through_untouched(self) -> None:
        """Anything longer than one element is left alone."""
        profile = np.array([1.0, 2.0, 3.0])
        comp = component(predict=lambda s, v: {"y": profile})
        ctx: dict = {"a": 0.0, "b": 0.0}
        comp.execute(ctx)
        assert ctx["y"] is profile


class TestValidation:
    """A strategy that cannot be wired up must say so at construction."""

    def test_untrained_strategy_rejected(self) -> None:
        """Caught here rather than deep inside the backend."""
        with pytest.raises(ValueError, match="is not trained"):
            component(StubStrategy(trained=False))

    def test_a_strategy_without_the_trained_flag_is_accepted(self) -> None:
        """The attribute is optional; not every predictor has one."""
        strategy = StubStrategy()
        del strategy.isTrained
        assert component(strategy).requires == {"a", "b"}

    @pytest.mark.parametrize("attribute", ["input_features", "predicted_feature_names"])
    def test_a_bare_string_is_rejected_not_split(self, attribute: str) -> None:
        """"power" is iterable, so it would become five features.

        ml_tools accepts a bare str as a FeatureSpec when *setting* features,
        so being handed one is realistic rather than hypothetical.
        """
        strategy = StubStrategy()
        setattr(strategy, attribute, "power")
        with pytest.raises(TypeError, match=r"Wrap it in a list: \['power'\]"):
            component(strategy)

    def test_object_without_features_rejected(self) -> None:
        """Not everything is a prediction strategy."""
        with pytest.raises(TypeError, match="has no 'input_features'"):
            PredictionComponent(object())

    def test_non_iterable_features_rejected(self) -> None:
        """Feature names have to be readable."""
        strategy = StubStrategy()
        strategy.input_features = 42
        with pytest.raises(TypeError, match="not iterable"):
            component(strategy)

    @pytest.mark.parametrize("attribute", ["input_features", "predicted_feature_names"])
    def test_empty_features_rejected(self, attribute: str) -> None:
        """A strategy with no features cannot be wired to a context."""
        strategy = StubStrategy()
        setattr(strategy, attribute, [])
        with pytest.raises(ValueError, match="is empty"):
            component(strategy)

    def test_name_defaults_and_is_settable(self) -> None:
        """Only needed to tell two predictors apart."""
        assert component().name == "prediction"
        assert component(name="surrogate").name == "surrogate"

    def test_repr_names_the_wiring(self) -> None:
        """The repr should show what it reads and writes."""
        text = repr(component())
        assert "StubStrategy" in text and "'a', 'b'" in text


class TestTwinIntegration:
    """Behaviour inside a real twin."""

    def test_resolves_as_a_plain_step(self) -> None:
        """Alone it forms no cycle."""
        twin = Twin().add(component())
        plan = twin.validate({"a": 1.0, "b": 2.0})
        assert len(plan) == 1 and plan[0].name == "prediction"

    def test_runs_in_a_twin(self) -> None:
        """End to end through Twin.run."""
        ctx = Twin().add(component()).run({"a": 2.0, "b": 3.0})
        assert ctx["y"] == pytest.approx(5.0)

    def test_a_missing_input_fails_at_resolve_time(self) -> None:
        """The resolver names it before anything executes."""
        from dt_tools.core.resolve import MissingKeysError

        twin = Twin().add(component())
        with pytest.raises(MissingKeysError, match="a"):
            twin.validate({})

    def test_a_surrogate_can_close_a_feedback_loop(self) -> None:
        """The case the component exists for: standing in for physics."""

        class Physics(Component):
            name = "physics"
            requires = {"y"}
            provides = {"a", "b"}

            def execute(self, ctx):
                ctx["a"] = 10.0 - 0.5 * ctx["y"]
                ctx["b"] = 1.0

        # The resolver cuts the physics -> prediction edges here, so a and b
        # are what need seeding; it names them when the guess is missing.
        seed = {"a": 0.0, "b": 0.0}
        # rtol loosened for float32 predictions -- see TestFloat32Precision.
        twin = Twin(rtol=1e-6).add_all([component(), Physics()])
        plan = twin.validate(seed)
        assert len(plan) == 1  # one coupled group
        ctx = twin.run(seed)
        # Self-consistent: y = a + b with a = 10 - y/2, b = 1.
        assert ctx["y"] == pytest.approx(ctx["a"] + ctx["b"], rel=1e-6)
        assert ctx["y"] == pytest.approx(11.0 / 1.5, rel=1e-6)

    def test_two_models_need_distinct_names(self) -> None:
        """Two components providing the same key collide."""
        from dt_tools.core.resolve import CollisionError

        first = component(StubStrategy(inputs=("a",), outputs=("y",)), name="first")
        second = component(StubStrategy(inputs=("a",), outputs=("y",)), name="second")
        with pytest.raises(CollisionError):
            Twin().add_all([first, second]).validate({"a": 1.0})


class TestPredictionParameter:
    """One predicted feature, as a parameter a component evaluates."""

    def test_depends_on_is_the_strategys_inputs(self) -> None:
        """Nothing restated: the parameter reads what the model reads."""
        strategy = StubStrategy(inputs=("rod_TR", "rod_RR"), outputs=("beta",))
        parameter = PredictionParameter(strategy, "beta", predict=strategy)
        assert parameter.depends_on == frozenset({"rod_TR", "rod_RR"})

    def test_evaluates_to_the_feature_as_a_float(self) -> None:
        """A size-1 prediction comes back as a number."""
        strategy = StubStrategy()
        value = PredictionParameter(strategy, "y", predict=strategy)(
            {"a": 2.0, "b": 3.0})
        assert isinstance(value, float) and value == pytest.approx(5.0)

    def test_picks_one_feature_of_several(self) -> None:
        """A model predicting two quantities gives either as a parameter."""
        strategy = StubStrategy(outputs=("y", "z"),
                                fn=lambda v: {"y": v["a"], "z": v["b"]})
        parameter = PredictionParameter(strategy, "z", predict=strategy)
        assert parameter({"a": 2.0, "b": 3.0}) == pytest.approx(3.0)

    def test_a_feature_the_model_does_not_predict_is_refused(self) -> None:
        """Named at construction, not at the first evaluation."""
        strategy = StubStrategy()
        with pytest.raises(ValueError, match="'w'"):
            PredictionParameter(strategy, "w", predict=strategy)

    def test_an_untrained_strategy_is_refused(self) -> None:
        """As for the component."""
        with pytest.raises(ValueError, match="not trained"):
            PredictionParameter(StubStrategy(trained=False), "y")

    def test_its_inputs_reach_the_owning_components_requires(self) -> None:
        """A feedback coefficient from a surface: the component requires the
        surface's inputs, and the resolver checks them."""
        strategy = StubStrategy(inputs=("fuel_temp",), outputs=("alpha",),
                                fn=lambda v: -1.0e-5 * v["fuel_temp"] / 300.0)
        feedback = ReactivityFeedback(
            value_key="fuel_temp",
            coefficient=PredictionParameter(strategy, "alpha", predict=strategy),
            reactivity_key="rho_temp")
        assert "fuel_temp" in feedback.requires
        ctx = Twin().add(feedback).run({"fuel_temp": 600.0})
        assert ctx["rho_temp"] == pytest.approx(-2.0e-5 * 600.0, rel=1e-6)

    def test_repr_names_the_wiring(self) -> None:
        """Strategy type, feature and inputs."""
        strategy = StubStrategy(inputs=("x",), outputs=("y",))
        text = repr(PredictionParameter(strategy, "y", predict=strategy))
        assert "StubStrategy" in text and "'y'" in text and "['x']" in text


class TestPredictionParameterReuse:
    """A prediction is reused while its inputs are bit for bit the same,
    and no one can change it."""

    def test_predicts_again_only_when_an_input_changes(self) -> None:
        """Parked inputs are one prediction, however often it is asked."""
        strategy = StubStrategy()
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        for _ in range(5):
            parameter({"a": 2.0, "b": 3.0, "unrelated": 1.0})
        parameter({"a": 2.0, "b": 4.0})
        assert strategy.calls == 2

    def test_an_array_edited_in_place_is_seen(self) -> None:
        """The inputs are remembered as they were, not as the context's
        array now is."""
        strategy = StubStrategy(inputs=("a",), fn=lambda v: v["a"].sum())
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        ctx = {"a": np.array([1.0, 2.0])}
        assert parameter(ctx) == pytest.approx(3.0)
        ctx["a"][0] = 5.0
        assert parameter(ctx) == pytest.approx(7.0)

    def test_a_negative_zero_is_seen(self) -> None:
        """``-0.0 == 0.0``, but a predictor can tell them apart."""
        strategy = StubStrategy(inputs=("a",),
                                fn=lambda v: math.copysign(1.0, v["a"]))
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        assert parameter({"a": 0.0}) == 1.0
        assert parameter({"a": -0.0}) == -1.0

    def test_a_one_ulp_change_is_seen(self) -> None:
        """Compared bit for bit, not within a tolerance."""
        strategy = StubStrategy(inputs=("a",))
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        parameter({"a": np.array([1.0])})
        parameter({"a": np.array([np.nextafter(1.0, 2.0)])})
        assert strategy.calls == 2

    @pytest.mark.parametrize("dtype", [float, complex])
    def test_a_new_shape_is_seen(self, dtype) -> None:
        """The same bytes in a new shape are a new input.  A complex item
        has no unsigned type of its size, so its bits are taken as bytes."""
        strategy = StubStrategy(inputs=("a",), fn=lambda v: v["a"].ndim)
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        assert parameter({"a": np.zeros(2, dtype=dtype)}) == 1.0
        assert parameter({"a": np.zeros((1, 2), dtype=dtype)}) == 2.0

    def test_a_new_dtype_is_seen(self) -> None:
        """An integer zero and a float zero share their bytes."""
        strategy = StubStrategy(inputs=("a",),
                                fn=lambda v: float(v["a"].dtype.kind == "i"))
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        assert parameter({"a": np.zeros(1)}) == 0.0
        assert parameter({"a": np.zeros(1, dtype=np.int64)}) == 1.0

    def test_a_new_type_is_seen(self) -> None:
        """A list and an array of the same floats are read differently."""
        strategy = StubStrategy(inputs=("a",),
                                fn=lambda v: float(isinstance(v["a"], list)))
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        assert parameter({"a": np.array([0.0])}) == 0.0
        assert parameter({"a": [0.0]}) == 1.0

    def test_an_object_input_is_predicted_every_time(self) -> None:
        """Its bytes are a pointer, which stays the same while the object
        it points to is edited."""
        strategy = StubStrategy(inputs=("a",), fn=lambda v: v["a"]["x"])
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        ctx = {"a": {"x": 1.0}}
        assert parameter(ctx) == 1.0
        ctx["a"]["x"] = 2.0
        assert parameter(ctx) == 2.0

    def test_a_ragged_input_is_predicted_every_time(self) -> None:
        """It has no array form to key on, so it is not refused either, even
        once a keyed prediction is stored."""
        strategy = StubStrategy(inputs=("a",), fn=lambda v: len(v["a"]))
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        assert parameter({"a": [1.0]}) == 1.0
        for _ in range(2):
            assert parameter({"a": [[1.0], [1.0, 2.0]]}) == 2.0
        assert strategy.calls == 3

    @pytest.mark.parametrize("error", [TypeError, RuntimeError])
    def test_an_input_numpy_refuses_is_predicted_every_time(self, error) -> None:
        """As a GPU tensor or one that tracks gradients refuses: whatever
        numpy raises, the input is not keyed, and not refused either."""

        class Refuses:
            """Raises from ``__array__``."""

            value = 1.0

            def __array__(self, *_args, **_kwargs):
                raise error("no array for you")

        strategy = StubStrategy(inputs=("a",), fn=lambda v: v["a"].value)
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        for _ in range(2):
            assert parameter({"a": Refuses()}) == 1.0
        assert strategy.calls == 2

    def test_a_caller_cannot_change_the_stored_prediction(self) -> None:
        """Each caller gets its own copy of a profile, free to edit."""
        strategy = StubStrategy(inputs=("a",), fn=lambda v: [v["a"], 2.0])
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        for _ in range(3):
            profile = parameter({"a": 1.0})
            np.testing.assert_array_equal(profile, [1.0, 2.0])
            profile[0] = 9.0
        assert strategy.calls == 1

    def test_the_predictor_cannot_change_the_stored_prediction(self) -> None:
        """A predictor that hands back an array it keeps may reuse it."""
        strategy = StubStrategy(inputs=("a",))
        kept = np.array([1.0, 2.0])
        parameter = PredictionParameter(
            strategy, "y", predict=lambda _strategy, _values: {"y": kept})
        parameter({"a": 1.0})
        kept[0] = 9.0
        np.testing.assert_array_equal(parameter({"a": 1.0}), [1.0, 2.0])

    def test_a_new_prediction_is_handed_back_as_a_copy(self) -> None:
        """Not the predictor's own array, which it may reuse under the
        caller."""
        strategy = StubStrategy(inputs=("a",))
        kept = np.array([1.0, 2.0])
        parameter = PredictionParameter(
            strategy, "y", predict=lambda _strategy, _values: {"y": kept})
        profile = parameter({"a": 1.0})
        kept[0] = 9.0
        np.testing.assert_array_equal(profile, [1.0, 2.0])

    def test_an_object_array_prediction_is_copied_deeply(self) -> None:
        """An array copy would share the lists it holds."""
        strategy = StubStrategy(inputs=("a",))
        predicted = np.empty(2, dtype=object)
        predicted[0], predicted[1] = [1.0, 2.0], [3.0]
        parameter = PredictionParameter(
            strategy, "y", predict=lambda _strategy, _values: {"y": predicted})
        for _ in range(3):
            profile = parameter({"a": 1.0})
            assert profile.tolist() == [[1.0, 2.0], [3.0]]
            profile[0].append(99.0)

    def test_a_list_prediction_is_copied_too(self) -> None:
        """A predictor may hand back a list, which a caller can edit."""
        strategy = StubStrategy(inputs=("a",))
        parameter = PredictionParameter(
            strategy, "y", predict=lambda _strategy, _values: {"y": [1.0, 2.0]})
        for _ in range(3):
            profile = parameter({"a": 1.0})
            assert profile == [1.0, 2.0]
            profile[0] = 9.0


class TestPredictionParameterReuseSeesItsConfiguration:
    """The stored prediction is reused only for the ``predict`` and the
    ``feature`` it was made with (#148)."""

    def test_a_reassigned_predict_predicts_again(self) -> None:
        """At an input it has seen, the new predictor is asked."""
        strategy = StubStrategy(inputs=("a",))
        parameter = PredictionParameter(
            strategy, "y", predict=lambda _strategy, v: {"y": v["a"]})
        assert parameter({"a": 1.0}) == 1.0
        parameter.predict = lambda _strategy, v: {"y": 2.0 * v["a"]}
        assert parameter({"a": 1.0}) == 2.0

    def test_the_same_predict_reassigned_reuses(self) -> None:
        """Only a different object is a new predictor."""
        strategy = StubStrategy(inputs=("a",))
        parameter = PredictionParameter(strategy, "y", predict=strategy)
        parameter({"a": 1.0})
        parameter.predict = strategy
        parameter({"a": 1.0})
        assert strategy.calls == 1

    def test_an_equal_predict_is_a_new_one(self) -> None:
        """Compared by identity: a predictor that says it equals the stored
        one may still predict differently."""

        class Scaled:
            """Equal to every other Scaled, whatever its slope."""

            def __init__(self, slope):
                self.slope = slope

            def __call__(self, _strategy, values):
                return {"y": self.slope * values["a"]}

            def __eq__(self, other):
                return isinstance(other, Scaled)

            __hash__ = object.__hash__

        strategy = StubStrategy(inputs=("a",))
        parameter = PredictionParameter(strategy, "y", predict=Scaled(1.0))
        assert parameter({"a": 1.0}) == 1.0
        parameter.predict = Scaled(2.0)
        assert parameter({"a": 1.0}) == 2.0

    @pytest.mark.parametrize("built, reassigned", [("y", "z"), ("z", "y")])
    def test_a_reassigned_feature_predicts_again(self, built, reassigned) -> None:
        """At an input it has seen, the new feature is handed back.  Each
        way, since the new name sorts after the old one, or before it."""
        strategy = StubStrategy(inputs=("x",), outputs=("y", "z"),
                                fn=lambda v: {"y": v["x"], "z": 10.0 * v["x"]})
        parameter = PredictionParameter(strategy, built, predict=strategy)
        expected = {"y": 1.0, "z": 10.0}
        assert parameter({"x": 1.0}) == expected[built]
        parameter.feature = reassigned
        assert parameter({"x": 1.0}) == expected[reassigned]

    def test_a_feature_reassigned_to_an_equal_string_reuses(self) -> None:
        """Compared by value: an equal name is the same feature."""
        strategy = StubStrategy(inputs=("x",), outputs=("beta",))
        parameter = PredictionParameter(strategy, "beta", predict=strategy)
        parameter({"x": 1.0})
        # Built at run time, since one-letter strings are shared.
        equal = "".join(["be", "ta"])
        assert equal == parameter.feature and equal is not parameter.feature
        parameter.feature = equal
        parameter({"x": 1.0})
        assert strategy.calls == 1


class TestFloat32Precision:
    """Predictions come back float32, which bounds how tight rtol can be.

    Worth pinning rather than just documenting: a surrogate inside a coupled
    group cannot converge below the precision of its own output, and the
    failure looks like a mysterious non-convergence rather than a type
    problem.
    """

    class _Physics(Component):
        name = "physics"
        requires = {"y"}
        provides = {"a", "b"}

        def execute(self, ctx):
            ctx["a"] = 10.0 - 0.5 * ctx["y"]
            ctx["b"] = 1.0

    def _twin(self, rtol: float) -> Twin:
        return Twin(rtol=rtol).add_all([component(), self._Physics()])

    def test_float32_output_cannot_meet_the_default_rtol(self) -> None:
        """1e-8 is tighter than float32 can represent, so the group dithers."""
        from dt_tools.core.resolve import ConvergenceError

        with pytest.raises(ConvergenceError, match="worst key"):
            self._twin(1e-8).run({"a": 0.0, "b": 0.0})

    def test_loosening_rtol_past_float32_eps_converges(self) -> None:
        """Above float32 precision the group settles."""
        ctx = self._twin(1e-6).run({"a": 0.0, "b": 0.0})
        assert ctx["y"] == pytest.approx(11.0 / 1.5, rel=1e-6)

    def test_the_residual_is_around_float32_eps(self) -> None:
        """Confirms the cause is precision, not a runaway iteration."""
        from dt_tools.core.resolve import ConvergenceError

        with pytest.raises(ConvergenceError) as info:
            self._twin(1e-8).run({"a": 0.0, "b": 0.0})
        relative = info.value.worst_delta / info.value.worst_value
        # pylint cannot see through numpy's C extension to finfo.eps.
        eps = np.finfo(np.float32).eps  # pylint: disable=no-member
        assert relative < 10 * eps


class TestMLToolsSeam:
    """The default predict path, exercised only when ml_tools is installed."""

    def test_default_predict_is_the_mltools_one(self) -> None:
        """Not imported at construction, only when a prediction is made."""
        comp = PredictionComponent(StubStrategy())
        assert comp.predict is mltools_predict

    def test_importing_this_module_does_not_load_ml_tools(self) -> None:
        """The reason it is not re-exported from dt_tools.components."""
        import subprocess
        import sys

        code = (
            "import sys, dt_tools.components.ml as m; "
            "assert 'ml_tools' not in sys.modules, sorted(sys.modules)[:0] or 'leaked'; "
            "assert 'tensorflow' not in sys.modules"
        )
        assert subprocess.run(
            [sys.executable, "-c", code], check=False
        ).returncode == 0

    def test_round_trip_through_a_real_strategy(self) -> None:
        """End to end against ml_tools itself, when it is available."""
        pytest.importorskip("ml_tools")

        # Optional by design: CI does not install ml_tools, because doing so
        # would pull in tensorflow. importorskip guards the run; pylint sees
        # the imports statically and cannot know they are conditional.
        # pylint: disable=import-error
        from sklearn.linear_model import LinearRegression

        from ml_tools import SeriesCollection, State, StateSeries
        from ml_tools.model.feature_processor import NoProcessing
        from ml_tools.model.sklearn_strategy import SklearnStrategy

        rng = np.random.default_rng(0)
        series = []
        for _ in range(60):
            a, b = rng.uniform(0, 5), rng.uniform(0, 5)
            series.append(
                StateSeries([State({
                    "a": np.array([a]),
                    "b": np.array([b]),
                    "y": np.array([3.0 * a - 2.0 * b]),
                })])
            )
        strategy = SklearnStrategy(
            {"a": NoProcessing(), "b": NoProcessing()}, "y", LinearRegression
        )
        strategy.train(SeriesCollection(series))

        comp = PredictionComponent(strategy)
        assert comp.requires == {"a", "b"}
        assert comp.provides == {"y"}

        ctx = Twin().add(comp).run({"a": 2.0, "b": 1.0})
        assert ctx["y"] == pytest.approx(4.0, abs=1e-3)
        assert isinstance(ctx["y"], float)


def dispatch(strategy, values):
    """A predict seam that predicts with whichever strategy it is handed."""
    return strategy(strategy, values)


class TestFixedStrategy:
    """The feature names are read off the strategy once (#147)."""

    @staticmethod
    def _other():
        """A strategy with other features, predicting something else."""
        return StubStrategy(inputs=("c",), outputs=("z",), fn=lambda v: -1.0)

    def test_a_new_strategy_is_refused_by_a_component(self) -> None:
        """It keeps its features, and predicts with the old strategy."""
        strategy = StubStrategy()
        comp = PredictionComponent(strategy, predict=dispatch)
        refused(comp, "strategy", self._other())
        assert comp.strategy is strategy
        assert comp.requires == {"a", "b"} and comp.provides == {"y"}
        ctx: dict = {"a": 1.0, "b": 2.0}
        comp.execute(ctx)
        assert ctx == {"a": 1.0, "b": 2.0, "y": 3.0}

    def test_following_the_component_advice_takes_its_features(self) -> None:
        """Building with the advised argument gives the new strategy (rule 2)."""
        other = self._other()
        argument = refused(component(), "strategy", other)
        comp = PredictionComponent(**{argument: other}, predict=dispatch)
        assert comp.strategy is other
        assert comp.requires == {"c"} and comp.provides == {"z"}

    def test_a_new_strategy_is_refused_by_a_parameter(self) -> None:
        """It keeps its inputs, and predicts with the old strategy."""
        strategy = StubStrategy()
        parameter = PredictionParameter(strategy, "y", predict=dispatch)
        refused(parameter, "strategy", self._other())
        assert parameter.strategy is strategy
        assert parameter.depends_on == {"a", "b"}
        assert parameter({"a": 1.0, "b": 2.0}) == 3.0

    def test_following_the_parameter_advice_takes_its_inputs(self) -> None:
        """Building with the advised argument gives the new strategy (rule 2)."""
        other = self._other()
        parameter = PredictionParameter(StubStrategy(), "y", predict=dispatch)
        argument = refused(parameter, "strategy", other)
        rebuilt = PredictionParameter(**{argument: other}, feature="z",
                                      predict=dispatch)
        assert rebuilt.strategy is other
        assert rebuilt.depends_on == {"c"}
        assert rebuilt({"c": 5.0}) == -1.0
