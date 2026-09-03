"""Tests for state-dependent parameters."""

import numpy as np
import pytest

from dt_tools.components.parameters import (
    Constant,
    Function,
    Interpolated,
    Parameter,
    as_parameter,
)


class TestConstant:
    """Scalars and vectors that read nothing."""

    def test_scalar_returns_a_float(self) -> None:
        """A generation time is one number."""
        parameter = Constant(4.6e-5)
        assert parameter({}) == pytest.approx(4.6e-5)
        assert isinstance(parameter({}), float)

    def test_vector_returns_an_array(self) -> None:
        """Per-group data is a vector, which is why this exists."""
        parameter = Constant([0.038, 0.213, 0.188])
        assert parameter({}) == pytest.approx([0.038, 0.213, 0.188])

    def test_reads_nothing(self) -> None:
        """A constant declares no context keys."""
        assert Constant(1.0).depends_on == frozenset()

    def test_negatives_are_allowed(self) -> None:
        """A reactivity or a temperature coefficient is routinely negative."""
        assert Constant(-1.05e-4)({}) == pytest.approx(-1.05e-4)
        assert Constant([-1.0, 2.0])({}) == pytest.approx([-1.0, 2.0])

    def test_empty_vector_rejected(self) -> None:
        """A vector parameter with no entries has no value."""
        with pytest.raises(ValueError, match="at least one entry"):
            Constant([])

    def test_empty_matrix_rejected(self) -> None:
        """Emptiness is the only shape complaint left."""
        with pytest.raises(ValueError, match="at least one entry"):
            Constant(np.zeros((0, 3)))

    def test_matrix_returns_an_array(self) -> None:
        """A group-to-group scattering matrix is G x G, not a vector."""
        parameter = Constant([[0.50, 0.00], [0.02, 1.10]])
        value = parameter({})
        assert value.shape == (2, 2)
        assert value.ravel() == pytest.approx([0.50, 0.00, 0.02, 1.10])


class TestInterpolated:
    """Tabulated data, scalar or vector valued."""

    def test_scalar_table_interpolates(self) -> None:
        """The scalar case, as before."""
        table = Interpolated("burnup", [0.0, 10.0], [1.0, 2.0])
        assert table({"burnup": 5.0}) == pytest.approx(1.5)
        assert isinstance(table({"burnup": 5.0}), float)

    def test_declares_its_key(self) -> None:
        """The key it is indexed on."""
        assert Interpolated("burnup", [0.0, 1.0], [1.0, 2.0]).depends_on == (
            frozenset({"burnup"})
        )

    def test_vector_table_interpolates_each_component(self) -> None:
        """A row per point, a column per group."""
        table = Interpolated(
            "burnup", [0.0, 10.0], [[1.0, 5.0, 9.0], [2.0, 4.0, 6.0]]
        )
        assert table({"burnup": 5.0}) == pytest.approx([1.5, 4.5, 7.5])

    def test_ends_are_held_not_extrapolated(self) -> None:
        """Extrapolating physical data can walk it out of range."""
        table = Interpolated("burnup", [0.0, 10.0], [[1.0, 5.0], [2.0, 4.0]])
        assert table({"burnup": -99.0}) == pytest.approx([1.0, 5.0])
        assert table({"burnup": 999.0}) == pytest.approx([2.0, 4.0])

    def test_strict_rejects_out_of_range(self) -> None:
        """With strict=True an out-of-range lookup raises."""
        table = Interpolated("burnup", [0.0, 10.0], [1.0, 2.0], strict=True)
        with pytest.raises(ValueError, match="outside the tabulated range"):
            table({"burnup": 11.0})

    def test_negative_values_are_allowed(self) -> None:
        """Unlike a cross section, a generic parameter may be negative."""
        table = Interpolated("t", [0.0, 1.0], [-1.0, 1.0])
        assert table({"t": 0.5}) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "points,values,match",
        [
            ([], [], "table is empty"),
            ([0.0, 1.0, 2.0], [1.0, 2.0], "3 points but 2 values"),
            ([1.0, 0.0], [1.0, 2.0], "strictly increasing"),
            ([0.0, 1.0], 5.0, "indexed by point"),
            ([0.0, 1.0], np.zeros((2, 0)), "no values"),
        ],
    )
    def test_bad_tables_rejected(self, points, values, match) -> None:
        """A table that cannot be interpolated is rejected at construction."""
        with pytest.raises(ValueError, match=match):
            Interpolated("k", points, values)

    def test_non_one_dimensional_points_rejected(self) -> None:
        """Abscissae are a single axis."""
        with pytest.raises(ValueError, match="must be one-dimensional"):
            Interpolated("k", [[0.0, 1.0]], [1.0, 2.0])


class TestFunction:
    """Arbitrary callables with declared dependencies."""

    def test_scalar_and_vector_both_work(self) -> None:
        """One callable shape covers a generation time and per-group data."""
        scalar = Function(lambda ctx: 2.0 * ctx["x"], {"x"})
        vector = Function(lambda ctx: np.array([1.0, 2.0]) * ctx["x"], {"x"})
        assert scalar({"x": 3.0}) == pytest.approx(6.0)
        assert vector({"x": 3.0}) == pytest.approx([3.0, 6.0])

    def test_declares_what_it_was_told(self) -> None:
        """Dependencies cannot be inferred, only declared."""
        assert Function(lambda ctx: 1.0, {"a", "b"}).depends_on == frozenset(
            {"a", "b"}
        )

    def test_defaults_to_no_dependencies(self) -> None:
        """Empty when none are given."""
        assert Function(lambda ctx: 1.0).depends_on == frozenset()

    def test_non_callable_rejected(self) -> None:
        """A Function must have something to call."""
        with pytest.raises(TypeError, match="must be callable"):
            Function(42)

    def test_negatives_are_allowed(self) -> None:
        """A callable parameter is unconstrained in sign too."""
        assert Function(lambda ctx: -5.0)({}) == pytest.approx(-5.0)


class TestAsParameter:
    """Coercion of the shorthand forms."""

    def test_number_becomes_a_scalar_constant(self) -> None:
        """The commonest shorthand."""
        assert as_parameter(2.5)({}) == pytest.approx(2.5)

    def test_sequence_becomes_a_vector_constant(self) -> None:
        """Per-group data written as a list."""
        assert as_parameter([1.0, 2.0])({}) == pytest.approx([1.0, 2.0])

    def test_array_becomes_a_vector_constant(self) -> None:
        """And as a numpy array."""
        assert as_parameter(np.array([1.0, 2.0]))({}) == pytest.approx(
            [1.0, 2.0]
        )

    def test_callable_is_wrapped(self) -> None:
        """A bare callable becomes a Function with no declared keys."""
        assert as_parameter(lambda ctx: 3.0)({}) == pytest.approx(3.0)

    def test_parameter_passes_through(self) -> None:
        """An existing Parameter is returned unchanged."""
        parameter = Constant(1.0)
        assert as_parameter(parameter) is parameter

    def test_other_types_rejected(self) -> None:
        """Anything else is a specification error."""
        with pytest.raises(TypeError, match="expected a number, a sequence"):
            as_parameter("warm")


class TestCheckHook:
    """The seam a constrained parameter uses; xs is the real client."""

    def test_check_runs_on_every_evaluation(self) -> None:
        """The hook fires on each call and at construction."""
        class Positive(Constant):
            def _check(self, value):
                if np.any(np.asarray(value) < 0):
                    raise ValueError("must be >= 0")
                return value

        assert Positive(1.0)({}) == pytest.approx(1.0)
        with pytest.raises(ValueError, match="must be >= 0"):
            Positive(-1.0)

    def test_check_runs_at_construction_for_a_table(self) -> None:
        """So bad data is rejected where it is written, not where it is used."""

        class Positive(Interpolated):
            def _check(self, value):
                if np.any(np.asarray(value) < 0):
                    raise ValueError("must be >= 0")
                return value

        with pytest.raises(ValueError, match="must be >= 0"):
            Positive("k", [0.0, 1.0], [1.0, -1.0])

    def test_base_check_is_a_no_op(self) -> None:
        """The generic parameter constrains nothing."""
        # Reaching the hook directly is the point of the test.
        check = Parameter._check  # pylint: disable=protected-access
        assert check(Constant(1.0), -7.0) == pytest.approx(-7.0)


class TestRepr:
    """Every parameter says what it is, including its shape."""

    def test_constant(self) -> None:
        """The value itself."""
        assert "4.6e-05" in repr(Constant(4.6e-5))

    def test_interpolated_reports_the_trailing_shape(self) -> None:
        """So a matrix table is distinguishable from a vector one."""
        scalar = repr(Interpolated("burnup", [0.0, 30.0], [1.0, 2.0]))
        assert "2 points," in scalar
        vector = repr(Interpolated("burnup", [0.0, 30.0], [[1.0, 2.0]] * 2))
        assert "2 points x 2," in vector
        matrix = repr(
            Interpolated("burnup", [0.0, 30.0], np.zeros((2, 3, 3)))
        )
        assert "2 points x 3 x 3," in matrix

    def test_function_reports_its_dependencies(self) -> None:
        """The keys are the interesting part of a callable."""
        text = repr(Function(lambda ctx: 1.0, depends_on={"b", "a"}))
        assert "['a', 'b']" in text
