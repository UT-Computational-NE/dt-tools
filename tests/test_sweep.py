"""Tests for how a coupled group's sweep visits its components.

Gauss-Seidel and Jacobi reach the same fixed point by different paths; a
Jacobi sweep may be spread over threads because no component can observe
another's writes until the sweep is over.
"""

import threading

import pytest

from dt_tools import Component, Twin
from dt_tools.core.filters import Filter
from dt_tools.core.sweep import GAUSS_SEIDEL, JACOBI, _Scratch, jacobi_sweep


class Half(Component):
    """x <- (y + 1) / 2, half of a contraction toward (1, 1)."""

    name = "half"
    requires = {"y"}
    provides = {"x"}

    def execute(self, ctx):
        """Move x toward its fixed point."""
        ctx["x"] = 0.5 * (ctx["y"] + 1.0)


class Third(Component):
    """y <- (x + 2) / 3, the other half."""

    name = "third"
    requires = {"x"}
    provides = {"y"}

    def execute(self, ctx):
        """Move y toward its fixed point."""
        ctx["y"] = (ctx["x"] + 2.0) / 3.0


def coupled(**settings):
    """A two-component cycle whose fixed point is x = y = 1."""
    return Twin(**settings).add(Half()).add(Third())


class TestBothReachTheSameAnswer:
    """The fixed point belongs to the components, not to the sweep."""

    def test_jacobi_matches_gauss_seidel(self) -> None:
        """Same model, same answer, to the same tolerance."""
        seidel = coupled().run({"x": 0.0, "y": 0.0})
        jacobi = coupled(sweep=JACOBI).run({"x": 0.0, "y": 0.0})
        assert jacobi["x"] == pytest.approx(seidel["x"], rel=1e-6)
        assert jacobi["y"] == pytest.approx(seidel["y"], rel=1e-6)
        assert jacobi["x"] == pytest.approx(1.0, rel=1e-6)

    def test_workers_do_not_change_the_answer(self) -> None:
        """Merged in the group's order, so threads cannot reorder anything."""
        one = coupled(sweep=JACOBI).run({"x": 0.0, "y": 0.0})
        many = coupled(sweep=JACOBI, max_workers=4).run({"x": 0.0, "y": 0.0})
        assert many["x"] == pytest.approx(one["x"], rel=1e-12)
        assert many["y"] == pytest.approx(one["y"], rel=1e-12)

    def test_jacobi_takes_more_sweeps(self) -> None:
        """The price of the parallelism, on a model where both converge."""
        class Counted(Half):
            """Records how often the group swept."""

            def __init__(self):
                self.calls = 0

            def execute(self, ctx):
                """Count, then do the work."""
                self.calls += 1
                super().execute(ctx)

        counts = {}
        for style in (GAUSS_SEIDEL, JACOBI):
            counted = Counted()
            Twin(sweep=style).add(counted).add(Third()).run(
                {"x": 0.0, "y": 0.0}
            )
            counts[style] = counted.calls
        assert counts[JACOBI] > counts[GAUSS_SEIDEL]


class TestJacobiSemantics:
    """Every component reads the same snapshot."""

    def test_a_component_does_not_see_this_sweep_s_writes(self) -> None:
        """Which is the definition, and the reason threads are safe."""
        from dt_tools import Context  # pylint: disable=import-outside-toplevel

        seen = []

        class Watcher(Component):
            """Records the x it was given."""

            name = "watcher"
            requires = {"x"}
            provides = {"y"}

            def execute(self, ctx):
                """Note what the snapshot held."""
                seen.append(ctx["x"])
                ctx["y"] = (ctx["x"] + 2.0) / 3.0

        ctx = Context({"x": 3.0, "y": 0.0})
        jacobi_sweep([Half(), Watcher()], ctx)
        # Half wrote x = 0.5 during the sweep; the watcher still read the 3.0
        # the sweep started with.
        assert seen == [3.0]
        assert ctx["x"] == pytest.approx(0.5)

    def test_the_first_sweep_primes_keys_that_need_no_seed(self) -> None:
        """Only back-edge keys are seeded, so the rest must be produced."""

        class Middle(Component):
            """An internal key that is not on the back edge."""

            name = "middle"
            requires = {"y"}
            provides = {"m"}

            def execute(self, ctx):
                """Pass y through under another name."""
                ctx["m"] = ctx["y"]

        class End(Component):
            """Closes the cycle through the un-seeded key."""

            name = "end"
            requires = {"m"}
            provides = {"y"}

            def execute(self, ctx):
                """Contract toward the fixed point."""
                ctx["y"] = 0.5 * ctx["m"] + 1.0

        context = (
            Twin(sweep=JACOBI, max_workers=2)
            .add(Middle())
            .add(End())
            .run({"y": 0.0})
        )
        assert context["y"] == pytest.approx(2.0, rel=1e-6)

    def test_writes_are_isolated_until_the_sweep_ends(self) -> None:
        """Directly, on the sweep function itself."""
        from dt_tools import Context  # pylint: disable=import-outside-toplevel

        ctx = Context({"x": 0.0, "y": 0.0})
        jacobi_sweep([Half(), Third()], ctx)
        # Both read x = y = 0, so neither saw the other's write.
        assert ctx["x"] == pytest.approx(0.5)
        assert ctx["y"] == pytest.approx(2.0 / 3.0)

    def test_filters_still_condition_inside_the_loop(self) -> None:
        """Applied to the producer's writes, before they are merged."""

        class Doubler(Filter):
            """Doubles whatever it is given, so its effect is unmistakable."""

            def estimate(self, value, ctx):
                """Return twice the value."""
                return 2.0 * value

            def commit(self, value):
                """Nothing to advance."""

        twin = coupled(sweep=JACOBI)
        twin.add_filter(Doubler("x"))
        context = twin.run({"x": 0.0, "y": 0.0})
        # x <- 2 * (y + 1) / 2 = y + 1 and y <- (x + 2) / 3 meet at x = 2.5.
        assert context["x"] == pytest.approx(2.5, rel=1e-6)


class TestWhatConvergenceIsTestedOn:
    """Every key the group exchanges, not only the back edges."""

    def weakly_coupled(self, **settings):
        """A fast large key and a slow small one, barely joined.

        The resolver puts only the fast one on the back edge, and the two
        are coupled through 1e-9 and 1e-12 -- so the fast one settles long
        before the slow one is anywhere near its own fixed point.
        """

        class Fast(Component):
            """Large scale, quick rate."""

            name = "fast"
            requires = {"slow"}
            provides = {"fast"}

            def __init__(self):
                self.calls = 0

            def execute(self, ctx):
                """Contract quickly, barely reading the other key."""
                self.calls += 1
                ctx["fast"] = (
                    0.3 * float(ctx["fast"]) + 1e6 + 1e-9 * float(ctx["slow"])
                )

        class Slow(Component):
            """Small scale, slow rate -- the one that decides the answer."""

            name = "slow"
            requires = {"fast"}
            provides = {"slow"}

            def execute(self, ctx):
                """Contract slowly."""
                ctx["slow"] = (
                    0.99 * float(ctx["slow"]) + 1.0 + 1e-12 * float(ctx["fast"])
                )

        fast = Fast()
        twin = Twin(max_iterations=9000, **settings).add(fast).add(Slow())
        exact = (1.0 + 1e-12 * (1e6 / 0.7)) / 0.01
        return twin, fast, exact

    def test_a_weakly_coupled_key_is_not_left_behind(self) -> None:
        """The failure this is written against.

        Watching only the back edge, this group reported convergence after
        17 sweeps with the slow key 84% wrong: the back edge had stopped
        moving because it barely depends on the key that had not.
        """
        twin, fast, exact = self.weakly_coupled()
        context = twin.run({"fast": 0.0, "slow": 0.0})
        assert fast.calls > 100
        assert abs(context["slow"] - exact) / exact < 1e-5

    def test_it_holds_under_a_parallel_sweep_too(self) -> None:
        """Same test, same answer, the other way round the loop."""
        twin, _, exact = self.weakly_coupled(sweep=JACOBI)
        context = twin.run({"fast": 0.0, "slow": 0.0})
        assert abs(context["slow"] - exact) / exact < 1e-5

    def test_a_first_sweep_is_never_convergence(self) -> None:
        """A key seen once has nothing to be compared against."""

        class Produce(Component):
            """Publishes an internal key that nothing seeds."""

            name = "produce"
            requires = {"back"}
            provides = {"middle"}

            def __init__(self):
                self.calls = 0

            def execute(self, ctx):
                """Constant, so a back-edge test would stop immediately."""
                self.calls += 1
                ctx["middle"] = 5.0

        class Close(Component):
            """Closes the cycle."""

            name = "close"
            requires = {"middle"}
            provides = {"back"}

            def execute(self, ctx):
                """Constant too."""
                ctx["back"] = float(ctx["middle"])

        produce = Produce()
        Twin().add(produce).add(Close()).run({"back": 5.0})
        assert produce.calls >= 2


class TestParallelism:
    """Threads, and what happens when one of them fails."""

    def test_the_components_really_run_at_the_same_time(self) -> None:
        """A barrier only clears if both are inside the sweep together."""
        barrier = threading.Barrier(2, timeout=5.0)

        class Blocking(Component):
            """Waits for its sibling before finishing."""

            def __init__(self, name, requires, provides):
                self._name, self._requires, self._provides = (
                    name, requires, provides
                )

            name = property(lambda self: self._name)
            requires = property(lambda self: self._requires)
            provides = property(lambda self: self._provides)

            def execute(self, ctx):
                """Publish, then wait for the other one to arrive."""
                ctx[next(iter(self._provides))] = 1.0
                barrier.wait()

        twin = Twin(sweep=JACOBI, max_workers=2, max_iterations=2)
        twin.add(Blocking("a", {"q"}, {"p"})).add(Blocking("b", {"p"}, {"q"}))
        # Sweep 1 is sequential, so it must not block: the barrier is only
        # reached by both in the parallel sweep that follows.
        with pytest.raises(threading.BrokenBarrierError):
            twin.run({"p": 0.0, "q": 0.0})

    def test_an_exception_in_a_worker_surfaces(self) -> None:
        """Not swallowed, and not left to fail somewhere unrelated."""

        class Broken(Component):
            """Fails on the second sweep, which is the parallel one."""

            name = "broken"
            requires = {"x"}
            provides = {"y"}

            def __init__(self):
                self.calls = 0

            def execute(self, ctx):
                """Work once, then fail."""
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("no")
                ctx["y"] = 1.0

        twin = Twin(sweep=JACOBI, max_workers=2).add(Half()).add(Broken())
        with pytest.raises(RuntimeError, match="no"):
            twin.run({"x": 0.0, "y": 0.0})


class TestSettings:
    """What the two knobs will and will not accept."""

    def test_an_unknown_sweep_is_rejected(self) -> None:
        """Naming what is allowed."""
        with pytest.raises(ValueError, match="jacobi"):
            Twin(sweep="newton")

    def test_workers_below_one_are_rejected(self) -> None:
        """Zero threads would run nothing."""
        with pytest.raises(ValueError, match="max_workers"):
            Twin(sweep=JACOBI, max_workers=0)

    def test_workers_with_gauss_seidel_are_rejected(self) -> None:
        """Its order is the algorithm, so it cannot be spread out."""
        with pytest.raises(ValueError, match="sequential by construction"):
            Twin(max_workers=4)

    def test_settings_changed_after_construction_are_checked(self) -> None:
        """The check runs per group, not only in __post_init__."""
        twin = coupled()
        twin.max_workers = 4
        with pytest.raises(ValueError, match="sequential by construction"):
            twin.run({"x": 0.0, "y": 0.0})

    def test_a_plan_without_a_cycle_is_unaffected(self) -> None:
        """There is no sweep to choose, so the setting does nothing."""

        class Source(Component):
            """One-way."""

            name = "source"
            requires = {"a"}
            provides = {"b"}

            def execute(self, ctx):
                """Double it."""
                ctx["b"] = 2.0 * ctx["a"]

        assert Twin(sweep=JACOBI).add(Source()).run({"a": 2.0})["b"] == 4.0


class TestScratchIsAContext:
    """A component must not be able to tell it is not the real one."""

    def test_it_answers_everything_a_component_can_reach(self) -> None:
        """update and data included: missing either fails only in threads."""
        scratch = _Scratch({"a": 1.0})
        scratch.update({"b": 2.0, "c": 3.0})
        assert scratch["b"] == 2.0 and scratch["c"] == 3.0
        assert scratch.data == {"a": 1.0, "b": 2.0, "c": 3.0}
        assert scratch.writes == {"b": 2.0, "c": 3.0}

    def test_data_is_a_copy(self) -> None:
        """Writing to it must not look like writing to the context."""
        scratch = _Scratch({"a": 1.0})
        scratch.data["a"] = 99.0
        assert scratch["a"] == 1.0

    def test_a_component_writing_through_update_sweeps_correctly(self) -> None:
        """End to end, since that is the shape that would have failed."""
        from dt_tools import Context  # pylint: disable=import-outside-toplevel

        class Bulk(Component):
            """Writes its outputs in one go."""

            name = "bulk"
            requires = {"x"}
            provides = {"y", "z"}

            def execute(self, ctx):
                """Two keys, one call."""
                ctx.update({"y": 2.0 * ctx["x"], "z": 3.0 * ctx["x"]})

        ctx = Context({"x": 2.0})
        jacobi_sweep([Bulk()], ctx)
        assert (ctx["y"], ctx["z"]) == (4.0, 6.0)


class TestScratch:
    """The private view a component gets during a Jacobi sweep."""

    def test_it_reads_through_and_records_writes(self) -> None:
        """Reads fall through; writes stay put."""
        scratch = _Scratch({"a": 1.0})
        scratch["b"] = 2.0
        assert scratch["a"] == 1.0 and scratch["b"] == 2.0
        assert scratch.writes == {"b": 2.0}

    def test_it_answers_the_rest_of_the_context_protocol(self) -> None:
        """So execute cannot tell it is not a Context."""
        scratch = _Scratch({"a": 1.0})
        scratch["b"] = 2.0
        assert "a" in scratch and "b" in scratch and "c" not in scratch
        assert scratch.get("c", 3.0) == 3.0
        assert scratch.get("b") == 2.0
        assert scratch.keys() == {"a", "b"}
        assert "b" in repr(scratch)

    def test_a_missing_key_still_raises(self) -> None:
        """The snapshot is not a defaulting dict."""
        with pytest.raises(KeyError):
            _Scratch({})["nope"]  # pylint: disable=expression-not-assigned
