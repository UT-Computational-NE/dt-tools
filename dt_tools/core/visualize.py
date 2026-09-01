"""Visualization utilities for component dependency graphs.

Provides two views:

* ``print_graph`` — ASCII text summary printed to the terminal.
* ``plot_graph`` — Interactive matplotlib window via networkx (requires
  the ``viz`` optional dependency group).

Both accept either a ``Twin`` instance or a pre-resolved execution plan
(``list[Component | CoupledGroup]``) plus the raw component list.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from dt_tools.core.component import Component
from dt_tools.core.resolve import CoupledGroup, ExecutionStep

if TYPE_CHECKING:
    from dt_tools.core.twin import Twin


# ======================================================================
# Helpers to extract edge information
# ======================================================================


def _build_edges(
    components: list[Component],
) -> tuple[dict[str, Component], dict[str, str], list[tuple[str, str, str]]]:
    """Build the full edge list from component requires/provides.

    Returns:
        comp_by_name: name → Component
        key_provider: key → provider component name
        edges: list of (source_name, target_name, key) tuples
    """
    comp_by_name = {c.name: c for c in components}
    key_provider: dict[str, str] = {}
    for c in components:
        for k in c.provides:
            key_provider[k] = c.name

    edges: list[tuple[str, str, str]] = []
    for c in components:
        for k in c.requires:
            if k in key_provider:
                edges.append((key_provider[k], c.name, k))

    return comp_by_name, key_provider, edges


def _resolve_plan(
    twin_or_steps: Twin | list[ExecutionStep],
    inputs: dict[str, Any] | None = None,
) -> tuple[list[ExecutionStep], list[Component]]:
    """Normalise input to (execution_plan, flat_components)."""
    # Avoid circular import at module level
    from dt_tools.core.twin import Twin

    if isinstance(twin_or_steps, Twin):
        plan = twin_or_steps.validate(inputs)
        components = list(twin_or_steps.components)
    else:
        plan = twin_or_steps
        components = []
        for step in plan:
            if isinstance(step, CoupledGroup):
                components.extend(step.components)
            else:
                components.append(step)
    return plan, components


def _feedback_edges(
    plan: list[ExecutionStep],
    edges: list[tuple[str, str, str]],
) -> set[tuple[str, str, str]]:
    """Identify which edges are feedback edges of a coupled group.

    An edge is a feedback edge only when both endpoints are in the same
    coupled group *and* the key it carries is one of that group's
    ``feedback_keys``.  Other intra-group edges are ordinary forward edges
    within the group's Gauss-Seidel sweep.

    Args:
        plan: Resolved execution plan.
        edges: Edge list from :func:`_build_edges`.

    Returns:
        Set of (source_name, target_name, key) triples.
    """
    feedback: set[tuple[str, str, str]] = set()
    for step in plan:
        if isinstance(step, CoupledGroup):
            group_names = set(step.names)
            for src, dst, key in edges:
                if (
                    src in group_names
                    and dst in group_names
                    and key in step.feedback_keys
                ):
                    feedback.add((src, dst, key))
    return feedback


def _coupled_sets(plan: list[ExecutionStep]) -> dict[str, int]:
    """Map component name → coupled-group index (0-based) for grouped comps."""
    mapping: dict[str, int] = {}
    idx = 0
    for step in plan:
        if isinstance(step, CoupledGroup):
            for c in step.components:
                mapping[c.name] = idx
            idx += 1
    return mapping


# ======================================================================
# 1) ASCII text graph
# ======================================================================


def print_graph(
    twin_or_steps: Twin | list[ExecutionStep],
    inputs: dict[str, Any] | None = None,
    *,
    file: Any = None,
) -> str:
    """Print an ASCII representation of the component graph.

    Args:
        twin_or_steps: A Twin instance or a resolved execution plan.
        inputs: Optional inputs (used when passing a Twin to resolve the plan).
        file: Writable file object (defaults to sys.stdout).

    Returns:
        The rendered string.
    """
    if file is None:
        file = sys.stdout

    plan, components = _resolve_plan(twin_or_steps, inputs)
    _, _, edges = _build_edges(components)
    feedback = _feedback_edges(plan, edges)

    # Build adjacency for display
    outgoing: dict[str, list[tuple[str, str]]] = {}
    for src, dst, key in edges:
        outgoing.setdefault(src, []).append((dst, key))

    lines: list[str] = []
    lines.append("Component Graph")
    lines.append("=" * 50)

    step_num = 0
    for step in plan:
        if isinstance(step, CoupledGroup):
            step_num += 1
            lines.append("")
            lines.append("┌─ Coupled Group (iterate until convergence) ────")
            lines.append(
                f"│  feedback keys: {{{', '.join(sorted(step.feedback_keys))}}}"
            )
            for comp in step.components:
                _append_component_lines(
                    lines, comp, outgoing, feedback, step_num, prefix="│  "
                )
            lines.append("└─────────────────────────────────────────────────")
        else:
            step_num += 1
            _append_component_lines(
                lines, step, outgoing, feedback, step_num, prefix=""
            )

    text = "\n".join(lines)
    print(text, file=file)
    return text


def _append_component_lines(
    lines: list[str],
    comp: Component,
    outgoing: dict[str, list[tuple[str, str]]],
    feedback: set[tuple[str, str, str]],
    step_num: int,
    prefix: str,
) -> None:
    """Append lines describing a single component and its edges."""
    lines.append(f"{prefix}")
    lines.append(f"{prefix}[{step_num}] {comp.name}")
    lines.append(
        f"{prefix}    requires: {{{', '.join(sorted(comp.requires))}}}"
    )
    lines.append(
        f"{prefix}    provides: {{{', '.join(sorted(comp.provides))}}}"
    )

    targets = outgoing.get(comp.name, [])
    for dst, key in sorted(targets):
        tag = " (feedback)" if (comp.name, dst, key) in feedback else ""
        lines.append(f"{prefix}    ──({key})──▶ {dst}{tag}")


# ======================================================================
# 2) networkx + matplotlib plot
# ======================================================================


def plot_graph(  # pylint: disable=too-many-locals
    twin_or_steps: Twin | list[ExecutionStep],
    inputs: dict[str, Any] | None = None,
    *,
    show: bool = True,
    title: str = "Component Graph",
) -> Any:
    """Plot the component graph using networkx and matplotlib.

    Requires the ``viz`` optional dependencies (``networkx``, ``matplotlib``).

    Nodes inside a coupled group are coloured differently and enclosed
    in a labelled box.  Feedback edges are drawn as dashed red arrows.

    Args:
        twin_or_steps: A Twin instance or a resolved execution plan.
        inputs: Optional inputs (used when passing a Twin to resolve the plan).
        show: Whether to call ``plt.show()`` (set False for non-interactive use).
        title: Figure title.

    Returns:
        The matplotlib Figure object.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import networkx as nx
    except ImportError as exc:
        raise ImportError(
            "plot_graph requires networkx and matplotlib. "
            "Install them with:  pip install dt_tools[viz]"
        ) from exc

    plan, components = _resolve_plan(twin_or_steps, inputs)
    _, _, edges = _build_edges(components)
    coupled = _coupled_sets(plan)

    # Identify feedback edges, collapsing (src, dst, key) triples to the
    # (src, dst) pairs networkx draws.
    feedback_edges: set[tuple[str, str]] = {
        (src, dst) for src, dst, _key in _feedback_edges(plan, edges)
    }

    # Build networkx DiGraph
    G = nx.DiGraph()  # pylint: disable=invalid-name  # networkx convention
    for c in components:
        G.add_node(c.name)
    edge_labels: dict[tuple[str, str], str] = {}
    for src, dst, key in edges:
        G.add_edge(src, dst)
        existing = edge_labels.get((src, dst), "")
        edge_labels[(src, dst)] = f"{existing}, {key}" if existing else key

    pos = nx.spring_layout(G, seed=42, k=2.0)

    # Colour nodes
    acyclic_color = "#4A90D9"
    coupled_color = "#E8743B"
    node_colors = [
        coupled_color if name in coupled else acyclic_color
        for name in G.nodes()
    ]

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Draw coupled group bounding boxes
    group_nodes: dict[int, list[str]] = {}
    for name, gid in coupled.items():
        group_nodes.setdefault(gid, []).append(name)

    for gid, names in group_nodes.items():
        xs = [pos[n][0] for n in names]
        ys = [pos[n][1] for n in names]
        pad = 0.15
        rect = mpatches.FancyBboxPatch(
            (min(xs) - pad, min(ys) - pad),
            max(xs) - min(xs) + 2 * pad,
            max(ys) - min(ys) + 2 * pad,
            boxstyle="round,pad=0.05",
            facecolor="#FFF3E0",
            edgecolor=coupled_color,
            linewidth=2,
            linestyle="--",
            zorder=0,
        )
        ax.add_patch(rect)
        ax.text(
            (min(xs) + max(xs)) / 2,
            max(ys) + pad + 0.05,
            "coupled",
            ha="center",
            fontsize=9,
            fontstyle="italic",
            color=coupled_color,
        )

    # Normal edges
    normal_edges = [e for e in G.edges() if e not in feedback_edges]
    fb_edges = [e for e in G.edges() if e in feedback_edges]

    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors, node_size=700, edgecolors="white", linewidths=2
    )
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_weight="bold")
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=normal_edges,
        ax=ax,
        edge_color="#666666",
        arrows=True,
        arrowsize=20,
        connectionstyle="arc3,rad=0.1",
    )
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=fb_edges,
        ax=ax,
        edge_color="#D32F2F",
        style="dashed",
        arrows=True,
        arrowsize=20,
        width=2,
        connectionstyle="arc3,rad=0.15",
    )
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, ax=ax, font_size=7, font_color="#444444"
    )

    # Legend
    legend_handles = [
        mpatches.Patch(color=acyclic_color, label="Acyclic component"),
        mpatches.Patch(color=coupled_color, label="Coupled component"),
        plt.Line2D([0], [0], color="#D32F2F", linestyle="--", linewidth=2, label="Feedback edge"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

    ax.axis("off")
    fig.tight_layout()

    if show:
        plt.show()

    return fig
