"""Tests for the visualization utilities."""

import io

import pytest

from dt_tools.core.component import Component
from dt_tools.core.context import Context
from dt_tools.core.resolve import CoupledGroup, DependencyResolver
from dt_tools.core.twin import Twin
from dt_tools.core.visualize import print_graph


# --- Reusable components ---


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


class Sink(Component):
    @property
    def name(self) -> str:
        return "sink"

    @property
    def requires(self) -> set[str]:
        return {"la", "lb"}

    @property
    def provides(self) -> set[str]:
        return {"result"}

    def execute(self, ctx: Context) -> None:
        ctx["result"] = ctx["la"] + ctx["lb"]


# --- Tests ---


class TestPrintGraph:
    """Tests for the ASCII text graph."""

    def test_dag_output(self) -> None:
        """DAG with no cycles produces clean output."""
        twin = Twin()
        twin.add(Source())
        twin.set_initial("raw", 1)

        buf = io.StringIO()
        text = twin.print_graph(file=buf)

        assert "Component Graph" in text
        assert "source" in text
        assert "Coupled Group" not in text

    def test_coupled_group_output(self) -> None:
        """Coupled group is shown with box and feedback keys."""
        twin = Twin()
        twin.add_all([Source(), LoopA(), LoopB(), Sink()])
        twin.set_initial_data({"la": 0.0, "lb": 0.0})

        buf = io.StringIO()
        text = twin.print_graph(file=buf)

        assert "Coupled Group" in text
        assert "feedback keys" in text
        assert "source" in text
        assert "loop_a" in text
        assert "loop_b" in text
        assert "sink" in text

    def test_returns_string(self) -> None:
        """print_graph returns the rendered text."""
        twin = Twin()
        twin.add(Source())

        text = twin.print_graph(file=io.StringIO())
        assert isinstance(text, str)
        assert len(text) > 0

    def test_accepts_raw_plan(self) -> None:
        """print_graph accepts a resolved execution plan directly."""
        resolver = DependencyResolver(initial_keys={"la", "lb"})
        plan = resolver.resolve([Source(), LoopA(), LoopB(), Sink()])

        buf = io.StringIO()
        text = print_graph(plan, file=buf)
        assert "source" in text

    def test_edge_labels_shown(self) -> None:
        """Edges between components show key names."""
        twin = Twin()
        twin.add_all([Source(), LoopA(), LoopB()])
        twin.set_initial_data({"la": 0.0, "lb": 0.0})

        text = twin.print_graph(file=io.StringIO())
        # The edge from source to loop_a carries key "seed"
        assert "seed" in text


class TestPlotGraph:
    """Tests for the networkx+matplotlib plotting."""

    def test_plot_import_error_message(self) -> None:
        """plot_graph gives a helpful message if networkx/matplotlib missing."""
        # We can only test this if they ARE installed — in which case
        # we just validate it runs without error.
        twin = Twin()
        twin.add_all([Source(), LoopA(), LoopB(), Sink()])
        twin.set_initial_data({"la": 0.0, "lb": 0.0})

        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend
            fig = twin.plot_graph(show=False)
            assert fig is not None
        except ImportError:
            pytest.skip("networkx/matplotlib not installed")


# --- Regression: feedback edge labelling ---


class MultiKeyProducer(Component):
    """Closes a cycle while also feeding two forward keys into it."""

    @property
    def name(self) -> str:
        return "producer"

    @property
    def requires(self) -> set[str]:
        return {"x"}

    @property
    def provides(self) -> set[str]:
        return {"y", "z"}

    def execute(self, ctx: Context) -> None:
        ctx["y"] = ctx["x"] + 1
        ctx["z"] = 0.0


class MultiKeyConsumer(Component):
    """Consumes both forward keys and provides the cycle's feedback key."""

    @property
    def name(self) -> str:
        return "consumer"

    @property
    def requires(self) -> set[str]:
        return {"y", "z"}

    @property
    def provides(self) -> set[str]:
        return {"x"}

    def execute(self, ctx: Context) -> None:
        ctx["x"] = ctx["y"] / 2 + ctx["z"]


class TestFeedbackEdgeLabelling:
    """Only genuine feedback edges are tagged '(feedback)'."""

    @staticmethod
    def _twin() -> Twin:
        twin = Twin()
        twin.add_all([MultiKeyConsumer(), MultiKeyProducer()])
        twin.set_initial("x", 1.0)
        return twin

    def test_only_feedback_keys_are_tagged(self) -> None:
        """Three intra-group edges, one feedback key -> exactly one tag."""
        twin = self._twin()
        plan = twin.validate()

        assert isinstance(plan[0], CoupledGroup)
        assert plan[0].feedback_keys == {"x"}

        text = twin.print_graph(file=io.StringIO())
        assert text.count("(feedback)") == 1

    def test_tag_is_on_the_feedback_edge(self) -> None:
        """The tagged edge is the one carrying the feedback key."""
        twin = self._twin()

        text = twin.print_graph(file=io.StringIO())
        tagged = [line for line in text.splitlines() if "(feedback)" in line]

        assert len(tagged) == 1
        assert "(x)" in tagged[0]

    def test_forward_intra_group_edges_untagged(self) -> None:
        """Non-feedback edges inside the group carry no tag."""
        twin = self._twin()

        text = twin.print_graph(file=io.StringIO())
        for line in text.splitlines():
            if "(y)" in line or "(z)" in line:
                assert "(feedback)" not in line

    def test_dag_has_no_feedback_tags(self) -> None:
        """A cycle-free graph tags nothing."""
        twin = Twin()
        twin.add(Source())

        text = twin.print_graph(file=io.StringIO())
        assert "(feedback)" not in text

    def test_feedback_edges_helper_returns_keyed_triples(self) -> None:
        """_feedback_edges reports (src, dst, key), shared by both views."""
        from dt_tools.core.visualize import _build_edges, _feedback_edges

        twin = self._twin()
        plan = twin.validate()
        _, _, edges = _build_edges(twin.components)

        assert _feedback_edges(plan, edges) == {("consumer", "producer", "x")}
