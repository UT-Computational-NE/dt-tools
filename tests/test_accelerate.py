"""Tests for accelerating a coupled group's fixed-point iteration."""

import pytest

from dt_tools import Component, Twin
from dt_tools.core.accelerate import (
    ANDERSON,
    Accelerator,
    Anderson,
    pack,
    unpack,
)
from dt_tools.core.resolve import ConvergenceError
from dt_tools.core.sweep import JACOBI


class Leg(Component):
    """One half of a cycle: ``out <- gain * in + shift``."""

    def __init__(self, name, reads, writes, gain, shift):
        self._name = name
        self._reads = {reads}
        self._writes = {writes}
        self.gain = gain
        self.shift = shift
        self.calls = 0

    name = property(lambda self: self._name)
    requires = property(lambda self: self._reads)
    provides = property(lambda self: self._writes)

    def execute(self, ctx):
        """Apply the affine map."""
        self.calls += 1
        (read,) = self._reads
        (write,) = self._writes
        ctx[write] = self.gain * float(ctx[read]) + self.shift


def cycle(gain_a=0.97, gain_b=0.99, **settings):
    """A two-component cycle, and the leg that counts the sweeps.

    Converges slowly by design: the product of the gains is 0.96, so plain
    Picard needs hundreds of sweeps.
    """
    first = Leg("a", "q", "p", gain_a, 0.1)
    settings.setdefault("max_iterations", 4000)
    twin = (
        Twin(**settings)
        .add(first)
        .add(Leg("b", "p", "q", gain_b, 0.2))
    )
    return twin, first


#: Where that cycle actually sits: p = 0.97 q + 0.1, q = 0.99 p + 0.2.
EXACT_P = 0.294 / (1.0 - 0.97 * 0.99)

#: A 4x4 map with a spectral radius above one, so Picard runs away from the
#: fixed point and only the extrapolation can reach it.  Anderson restarts
#: once on the way; what it does after that restart is the test.
EXPANDING = (
    (1.094482, 1.074786, -1.064277, -0.996307),
    (0.805197, 0.566328, 0.407353, -0.460473),
    (0.254266, 0.256324, 0.194890, -0.819881),
    (-0.166393, -0.255524, 0.535229, 1.187567),
)
EXPANDING_OFFSET = (0.898791, 0.088354, -0.110292, -0.463519)


class TestItConvergesFaster:
    """The point of it."""

    def test_anderson_beats_picard_by_two_orders(self) -> None:
        """A slow cycle, accelerated."""
        twin, leg = cycle()
        twin.run({"p": 0.0, "q": 0.0})
        picard = leg.calls

        twin, leg = cycle(acceleration=ANDERSON)
        twin.run({"p": 0.0, "q": 0.0})
        assert leg.calls < picard / 50
        assert leg.calls < 10

    def test_it_lands_closer_to_the_fixed_point(self) -> None:
        """And not only sooner.

        The convergence test measures the change between sweeps, which for
        a slowly-converging Picard iteration understates the remaining
        error by roughly rate/(1 - rate).  Anderson's step is the honest
        one, so the same tolerance stops nearer the answer.
        """
        twin, _ = cycle()
        picard = twin.run({"p": 0.0, "q": 0.0})["p"]

        twin, _ = cycle(acceleration=ANDERSON)
        accelerated = twin.run({"p": 0.0, "q": 0.0})["p"]

        assert accelerated == pytest.approx(EXACT_P, rel=1e-8)
        assert abs(accelerated - EXACT_P) < abs(picard - EXACT_P)

    def test_relaxation_converges_what_picard_cannot(self) -> None:
        """A cycle with a gain product below -1 oscillates apart."""
        twin, _ = cycle(gain_a=-1.05, gain_b=1.0, max_iterations=400)
        with pytest.raises(ConvergenceError):
            twin.run({"p": 0.0, "q": 0.0})

        twin, _ = cycle(gain_a=-1.05, gain_b=1.0, relaxation=0.4)
        exact = (-1.05 * 0.2 + 0.1) / (1.0 + 1.05)
        assert twin.run({"p": 0.0, "q": 0.0})["p"] == pytest.approx(exact)

    def test_anderson_converges_it_too(self) -> None:
        """Without being told a relaxation factor."""
        twin, _ = cycle(gain_a=-1.05, gain_b=1.0, acceleration=ANDERSON)
        exact = (-1.05 * 0.2 + 0.1) / (1.0 + 1.05)
        assert twin.run({"p": 0.0, "q": 0.0})["p"] == pytest.approx(exact)

    def test_it_works_on_a_parallel_sweep(self) -> None:
        """The two settings are independent."""
        twin, leg = cycle(
            acceleration=ANDERSON, sweep=JACOBI, max_workers=2
        )
        context = twin.run({"p": 0.0, "q": 0.0})
        assert context["p"] == pytest.approx(EXACT_P, rel=1e-8)
        assert leg.calls < 20


class TestItDoesNotBreakAnything:
    """What has to keep working."""

    def test_the_answer_is_the_same(self) -> None:
        """The fixed point belongs to the components."""
        twin, _ = cycle()
        picard = twin.run({"p": 0.0, "q": 0.0})
        twin, _ = cycle(acceleration=ANDERSON)
        assert twin.run({"p": 0.0, "q": 0.0})["p"] == pytest.approx(
            picard["p"], rel=1e-5
        )

    def test_a_key_that_is_not_a_number_is_left_alone(self) -> None:
        """It is recomputed from the ones that were accelerated."""

        class Tagged(Component):
            """Publishes a dict alongside the number."""

            name = "tagged"
            requires = {"p"}
            provides = {"q", "label"}

            def execute(self, ctx):
                """Close the cycle, and describe it."""
                ctx["q"] = 0.99 * float(ctx["p"]) + 0.2
                ctx["label"] = {"where": ctx["p"]}

        twin = (
            Twin(acceleration=ANDERSON, max_iterations=200)
            .add(Leg("a", "q", "p", 0.97, 0.1))
            .add(Tagged())
        )
        context = twin.run({"p": 0.0, "q": 0.0, "label": {}})
        assert context["p"] == pytest.approx(EXACT_P, rel=1e-8)
        assert context["label"]["where"] == pytest.approx(context["p"])

    def test_the_window_does_not_survive_a_step(self) -> None:
        """One solve, one window: the next step is a different problem."""
        twin, leg = cycle(acceleration=ANDERSON)
        twin.step({"p": 0.0, "q": 0.0})
        first = leg.calls
        leg.calls = 0
        twin.step({"p": 0.0, "q": 0.0})
        assert leg.calls == first

    def test_a_plan_without_a_cycle_is_unaffected(self) -> None:
        """Nothing to accelerate."""

        class Once(Component):
            """One-way."""

            name = "once"
            requires = {"a"}
            provides = {"b"}

            def execute(self, ctx):
                """Double it."""
                ctx["b"] = 2.0 * ctx["a"]

        assert Twin(acceleration=ANDERSON).add(Once()).run({"a": 2.0})["b"] == 4.0


class TestPacking:
    """Turning named values into a vector and back."""

    def test_scalars_sequences_and_arrays_round_trip(self) -> None:
        """Including the shape of an array."""
        import numpy as np  # pylint: disable=import-outside-toplevel

        values = {
            "scalar": 1.0,
            "sequence": [2.0, 3.0],
            "array": np.array([[4.0, 5.0], [6.0, 7.0]]),
        }
        vector, layout = pack(values)
        assert vector == [4.0, 5.0, 6.0, 7.0, 1.0, 2.0, 3.0]
        restored = unpack(vector, layout)
        assert restored["scalar"] == 1.0
        assert restored["sequence"] == [2.0, 3.0]
        assert restored["array"].shape == (2, 2)
        assert restored["array"][1][1] == 7.0

    def test_a_single_element_sequence_stays_a_sequence(self) -> None:
        """Its kind is recorded, not guessed from its length."""
        vector, layout = pack({"one": [5.0]})
        assert unpack(vector, layout)["one"] == [5.0]

    def test_a_tuple_comes_back_a_tuple(self) -> None:
        """A list would change the key's type behind the model's back.

        Mapped gathers into tuples, so a gathered key exchanged inside an
        accelerated group goes through here every sweep.
        """
        vector, layout = pack({"pins": (1.0, 2.0, 3.0)})
        restored = unpack(vector, layout)["pins"]
        assert restored == (1.0, 2.0, 3.0)
        assert isinstance(restored, tuple)

    def test_a_list_comes_back_a_list(self) -> None:
        """The container is recorded, not defaulted to."""
        vector, layout = pack({"xs": [1.0, 2.0]})
        assert isinstance(unpack(vector, layout)["xs"], list)

    def test_a_zero_dimensional_value_is_left_alone(self) -> None:
        """It would come back as a 0-d array, changing the key's type."""
        import numpy as np  # pylint: disable=import-outside-toplevel

        vector, layout = pack(
            {"flag": np.bool_(True), "zero_d": np.array(2.0), "x": 1.0}
        )
        assert vector == [1.0]
        assert [entry[0] for entry in layout] == ["x"]

    def test_a_numpy_float_is_a_scalar(self) -> None:
        """It subclasses float, so it packs and comes back as one."""
        import numpy as np  # pylint: disable=import-outside-toplevel

        vector, layout = pack({"x": np.float64(2.0)})
        assert vector == [2.0]
        assert unpack(vector, layout)["x"] == 2.0

    def test_what_cannot_be_a_number_is_skipped(self) -> None:
        """A set, a flag, a string: absent from the vector and the layout."""
        vector, layout = pack(
            {"tag": "startup", "flag": True, "mapping": {"a": 1.0}, "x": 2.0}
        )
        assert vector == [2.0]
        assert [entry[0] for entry in layout] == ["x"]


class TestTheAlgorithm:
    """Anderson on its own, without a twin around it."""

    def linear(self, depth, relaxation=1.0, steps=500):
        """Iterate x <- A x + b, returning the sweeps taken and the answer."""
        matrix = ((0.9, 0.3), (0.0, 0.95))
        offset = (0.1, 0.2)
        # (I - A) x = b, solved by hand for the check.
        exact = [13.0, 4.0]
        accelerator = Anderson(depth=depth, relaxation=relaxation)
        x = [0.0, 0.0]
        for taken in range(1, steps + 1):
            g = [
                matrix[i][0] * x[0] + matrix[i][1] * x[1] + offset[i]
                for i in range(2)
            ]
            x = accelerator.next(x, g)
            if max(abs(a - b) for a, b in zip(x, exact)) < 1e-9:
                return taken, x, accelerator
        return steps, x, accelerator

    def expanding(self, depth=5, steps=60):
        """Iterate the expanding map, returning sweeps taken and restarts.

        Convergence is measured on the fixed-point residual itself, so the
        root does not have to be written down.
        """
        accelerator = Anderson(depth=depth)
        x = [0.0] * 4
        for taken in range(1, steps + 1):
            g = [
                sum(row[j] * x[j] for j in range(4)) + offset
                for row, offset in zip(EXPANDING, EXPANDING_OFFSET)
            ]
            if max(abs(a - b) for a, b in zip(g, x)) < 1e-9:
                return taken, accelerator.restarts
            x = accelerator.next(x, g)
        return None, accelerator.restarts

    def test_it_is_exact_once_the_window_spans_the_problem(self) -> None:
        """Two unknowns, so two differences are enough."""
        taken, x, _ = self.linear(depth=2)
        assert taken <= 5
        assert x[0] == pytest.approx(13.0, abs=1e-9)

    def test_a_deeper_window_is_no_worse(self) -> None:
        """Extra history is discarded by the least squares, not harmful."""
        assert self.linear(depth=5)[0] <= self.linear(depth=2)[0] + 1

    def test_depth_zero_is_plain_iteration(self) -> None:
        """Nothing to extrapolate from, so it is Picard."""
        taken, _, _ = self.linear(depth=0)
        assert taken > 100

    def test_relaxation_damps_the_step(self) -> None:
        """Half the residual, so half the step."""
        accelerator = Anderson(depth=0, relaxation=0.5)
        assert accelerator.next([0.0], [1.0]) == [0.5]

    def test_a_growing_residual_throws_the_window_away(self) -> None:
        """Which is how it recovers from a bad extrapolation."""
        accelerator = Anderson(depth=5, restart=2.0)
        accelerator.next([0.0], [1.0])
        accelerator.next([1.0], [2.0])
        assert accelerator.restarts == 0
        accelerator.next([0.0], [100.0])
        assert accelerator.restarts == 1

    def test_a_restart_forgets_the_old_minimum(self) -> None:
        """The discarded window is what that minimum described.

        Holding on to it restarts every later sweep whose residual is above
        it, which leaves the window empty and the iteration at Picard.
        """
        accelerator = Anderson(depth=5, restart=2.0)
        accelerator.next([0.0], [1.0])
        accelerator.next([0.0], [0.01])
        accelerator.next([0.0], [1.0])
        assert accelerator.restarts == 1
        # Smaller than the residual the surviving window was built from, so
        # it is not growth and must not throw that window away again.
        accelerator.next([0.0], [0.5])
        assert accelerator.restarts == 1

    def test_it_still_converges_after_a_restart(self) -> None:
        """An expanding map Picard cannot solve at all.

        With the minimum left stale, the restart at sweep three makes every
        later sweep restart too, and the iteration never converges.
        """
        taken, restarts = self.expanding()
        assert restarts >= 1
        assert taken is not None and taken <= 20

    def test_a_layout_change_restarts_it(self) -> None:
        """The window is meaningless once the shapes move."""
        accelerator = Accelerator(depth=3)
        accelerator.next({"x": 0.0}, {"x": 1.0})
        # A key appears in one and not the other, so the vectors no longer
        # line up and the window cannot be reused.
        assert accelerator.next({"x": 1.0, "y": 2.0}, {"x": 1.5}) == {}
        assert accelerator.next({"x": 1.5}, {"x": 1.75}) == {"x": 1.75}


class TestSettings:
    """What the knobs accept."""

    def test_an_unknown_method_is_rejected(self) -> None:
        """Naming what is allowed."""
        with pytest.raises(ValueError, match="anderson"):
            Twin(acceleration="newton")

    def test_a_negative_depth_is_rejected(self) -> None:
        """Zero is meaningful; less is not."""
        with pytest.raises(ValueError, match="acceleration_depth"):
            Twin(acceleration_depth=-1)

    def test_a_setting_changed_after_construction_is_checked(self) -> None:
        """Otherwise a typo silently turns the acceleration off."""
        twin, _ = cycle()
        twin.acceleration = "newton"
        with pytest.raises(ValueError, match="anderson"):
            twin.run({"p": 0.0, "q": 0.0})

    def test_a_relaxation_of_zero_is_rejected(self) -> None:
        """It would never move."""
        with pytest.raises(ValueError, match="relaxation"):
            Twin(relaxation=0.0)

    def test_the_algorithm_checks_its_own_arguments(self) -> None:
        """Because it is usable without a twin."""
        with pytest.raises(ValueError, match="depth"):
            Anderson(depth=-1)
        with pytest.raises(ValueError, match="ridge"):
            Anderson(ridge=-1.0)
        with pytest.raises(ValueError, match="restart"):
            Anderson(restart=1.0)
