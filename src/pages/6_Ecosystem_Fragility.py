"""
Ecosystem Fragility Explorer — Interactive Streamlit Visualization

Visualizes the AI safety evaluation ecosystem as a dependency graph.
Allows users to:
1. Explore the full graph (requirements → domains → benchmarks → orgs → models)
2. Simulate node failures (click to remove → see impact on governance requirements)
3. View fragility metrics (SPOF, redundancy, betweenness centrality)

Built with NetworkX + Plotly for interactive graph rendering.
"""

import json
import sys
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import networkx as nx
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

from graph.dependency_graph import build_ecosystem_graph, run_full_analytics


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(page_title="Ecosystem Fragility", layout="wide")

st.title("Evaluation Ecosystem Fragility Explorer")
st.markdown("""
This interactive tool models the AI safety evaluation ecosystem as a
**critical infrastructure dependency graph** — mapping how governance requirements
depend on benchmarks, which depend on organizations evaluating specific models.

**Methodology**: Adapted from Rinaldi et al. (2001) critical infrastructure protection
and IEC 61025 Fault Tree Analysis. All graph edges except benchmark→domain mappings are
automated from structured public data sources.
""")


# =============================================================================
# LOAD / BUILD GRAPH
# =============================================================================

@st.cache_resource
def load_graph():
    """Build the ecosystem graph (cached)."""
    G, metadata = build_ecosystem_graph(project_root)
    analytics = run_full_analytics(G)
    return G, metadata, analytics


G, metadata, analytics = load_graph()


# =============================================================================
# SIDEBAR CONTROLS
# =============================================================================

st.sidebar.header("Controls")

# Layer visibility
st.sidebar.subheader("Visible Layers")
show_requirements = st.sidebar.checkbox("Layer 1: Governance Requirements", value=True)
show_domains = st.sidebar.checkbox("Layer 2: Safety Domains", value=True)
show_benchmarks = st.sidebar.checkbox("Layer 3: Benchmarks", value=True)
show_orgs = st.sidebar.checkbox("Layer 4: Organizations", value=False)
show_models = st.sidebar.checkbox("Layer 5: Model Families", value=False)

visible_layers = set()
if show_requirements:
    visible_layers.add(1)
if show_domains:
    visible_layers.add(2)
if show_benchmarks:
    visible_layers.add(3)
if show_orgs:
    visible_layers.add(4)
if show_models:
    visible_layers.add(5)

# Failure simulation
st.sidebar.subheader("Failure Simulation")
removable_nodes = []
for node, data in G.nodes(data=True):
    if data.get("layer") in (2, 3, 4):
        removable_nodes.append((node, data.get("label", node)))

removable_nodes.sort(key=lambda x: x[1])
selected_removal = st.sidebar.selectbox(
    "Remove node to simulate failure:",
    options=["(none)"] + [f"{label} [{node}]" for node, label in removable_nodes],
    index=0,
)

removed_node = None
if selected_removal != "(none)":
    # Parse node ID from selection
    removed_node = selected_removal.split(" [")[1].rstrip("]")


# =============================================================================
# GRAPH LAYOUT
# =============================================================================

def compute_hierarchical_layout(G: nx.DiGraph, visible_layers: set,
                                 removed_node: str = None) -> dict:
    """Compute hierarchical layout with layers as y-coordinates."""
    pos = {}
    layer_nodes = {}

    for node, data in G.nodes(data=True):
        layer = data.get("layer", 0)
        if layer not in visible_layers:
            continue
        if node == removed_node:
            continue
        layer_nodes.setdefault(layer, []).append(node)

    # Y position by layer (top = layer 1, bottom = layer 5)
    max_layer = max(visible_layers) if visible_layers else 5
    min_layer = min(visible_layers) if visible_layers else 1

    for layer, nodes in layer_nodes.items():
        y = 1.0 - (layer - min_layer) / max(1, max_layer - min_layer)
        n = len(nodes)
        for i, node in enumerate(sorted(nodes)):
            x = (i + 0.5) / max(n, 1)
            pos[node] = (x, y)

    return pos


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_graph_figure(G: nx.DiGraph, pos: dict, removed_node: str = None,
                         analytics: dict = None) -> go.Figure:
    """Create interactive Plotly figure of the ecosystem graph."""

    # Color scheme by layer
    LAYER_COLORS = {
        1: "#e74c3c",  # Red — governance requirements
        2: "#f39c12",  # Orange — safety domains
        3: "#3498db",  # Blue — benchmarks
        4: "#2ecc71",  # Green — organizations
        5: "#9b59b6",  # Purple — model families
    }

    LAYER_NAMES = {
        1: "Governance Requirement",
        2: "Safety Domain",
        3: "Benchmark",
        4: "Organization",
        5: "Model Family",
    }

    # Edges
    edge_x = []
    edge_y = []
    for u, v, data in G.edges(data=True):
        if u in pos and v in pos and u != removed_node and v != removed_node:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color="#888"),
        hoverinfo="none",
        mode="lines",
        name="Dependencies",
    )

    # Nodes by layer
    node_traces = []
    for layer in sorted(LAYER_COLORS.keys()):
        layer_x = []
        layer_y = []
        layer_text = []
        layer_hover = []
        layer_sizes = []

        for node, data in G.nodes(data=True):
            if data.get("layer") != layer or node not in pos:
                continue
            if node == removed_node:
                continue

            x, y = pos[node]
            layer_x.append(x)
            layer_y.append(y)
            layer_text.append(data.get("label", node)[:30])

            # Hover text
            hover_parts = [f"<b>{data.get('label', node)}</b>"]
            hover_parts.append(f"Type: {LAYER_NAMES.get(layer, 'Unknown')}")

            if layer == 3:  # Benchmark
                hover_parts.append(f"Evaluations: {data.get('n_evaluations', 0)}")
                hover_parts.append(f"Organizations: {data.get('n_organizations', 0)}")
            elif layer == 1:  # Requirement
                hover_parts.append(f"Framework: {data.get('framework_name', '?')}")
                hover_parts.append(f"Type: {data.get('threshold_type', '?')}")
            elif layer == 5:  # Model family
                hover_parts.append(f"Models: {data.get('n_models', 0)}")

            # Add analytics if available
            if analytics:
                spof = analytics.get("spof_analysis", {}).get("spof_nodes", {})
                if node in spof:
                    hover_parts.append(f"<b>SPOF: breaks {spof[node]['requirements_affected']} requirements</b>")

                centrality = analytics.get("betweenness_centrality", {})
                if node in centrality:
                    hover_parts.append(f"Centrality: {centrality[node]['betweenness_centrality']:.4f}")

            layer_hover.append("<br>".join(hover_parts))

            # Size by importance
            if layer == 2:
                size = 20  # Domains are large
            elif layer == 3:
                size = max(8, min(25, data.get("n_evaluations", 0) / 20))
            elif layer == 1:
                size = 12
            else:
                size = 8
            layer_sizes.append(size)

        if layer_x:
            trace = go.Scatter(
                x=layer_x, y=layer_y,
                mode="markers+text" if layer <= 2 else "markers",
                text=layer_text if layer <= 2 else None,
                textposition="top center" if layer <= 2 else None,
                textfont=dict(size=8),
                hovertext=layer_hover,
                hoverinfo="text",
                marker=dict(
                    size=layer_sizes,
                    color=LAYER_COLORS[layer],
                    line=dict(width=1, color="white"),
                    opacity=0.85,
                ),
                name=LAYER_NAMES.get(layer, f"Layer {layer}"),
            )
            node_traces.append(trace)

    fig = go.Figure(
        data=[edge_trace] + node_traces,
        layout=go.Layout(
            showlegend=True,
            hovermode="closest",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=700,
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
        ),
    )

    return fig


# =============================================================================
# MAIN DISPLAY
# =============================================================================

# Compute layout
pos = compute_hierarchical_layout(G, visible_layers, removed_node)

# Create and display graph
col1, col2 = st.columns([3, 1])

with col1:
    fig = create_graph_figure(G, pos, removed_node, analytics)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Graph Summary")
    st.metric("Total Nodes", metadata["node_counts"]["total"])
    st.metric("Total Edges", metadata["edge_counts"]["total"])
    st.metric("Automated Edges", f"{metadata['edge_counts']['automated']}/{metadata['edge_counts']['total']}")
    st.metric("Codebook Edges", metadata["edge_counts"]["codebook"])

    st.markdown("---")
    st.subheader("Layer Counts")
    for layer, count in sorted(metadata["node_counts"]["by_layer"].items(), key=lambda x: int(x[0])):
        name = metadata["node_counts"]["layer_names"].get(int(layer), f"Layer {layer}")
        st.text(f"L{layer} {name}: {count}")

# =============================================================================
# FAILURE SIMULATION RESULTS
# =============================================================================

if removed_node:
    st.markdown("---")
    st.header(f"Failure Simulation: Removing '{G.nodes[removed_node].get('label', removed_node)}'")

    # Compute impact
    spof = analytics["spof_analysis"]["spof_nodes"]
    if removed_node in spof:
        impact_data = spof[removed_node]
        st.error(f"**SPOF DETECTED**: Removing this node breaks "
                 f"**{impact_data['requirements_affected']} governance requirement(s)**")

        st.markdown("**Requirements losing ALL evidence:**")
        for req in impact_data["requirements_losing_all_evidence"]:
            st.markdown(f"- {req}")
    else:
        # Run ad-hoc impact analysis
        G_removed = G.copy()
        G_removed.remove_node(removed_node)
        req_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") == 1]
        bench_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") == 3]

        affected = []
        for req in req_nodes:
            original = sum(1 for b in bench_nodes if nx.has_path(G, req, b))
            remaining = sum(1 for b in bench_nodes
                            if b in G_removed and b != removed_node
                            and req in G_removed
                            and nx.has_path(G_removed, req, b))
            if remaining < original:
                affected.append({
                    "requirement": G.nodes[req].get("label", req),
                    "original_benchmarks": original,
                    "remaining_benchmarks": remaining,
                    "lost": original - remaining,
                })

        if affected:
            st.warning(f"Removing this node affects **{len(affected)} governance requirement(s)**")
            for a in affected:
                st.markdown(f"- **{a['requirement']}**: {a['original_benchmarks']} → "
                            f"{a['remaining_benchmarks']} benchmarks "
                            f"(-{a['lost']})")
        else:
            st.success("No governance requirements affected by removing this node.")


# =============================================================================
# FRAGILITY METRICS
# =============================================================================

st.markdown("---")
st.header("Fragility Analysis")

tab1, tab2, tab3, tab4 = st.tabs([
    "Single Points of Failure",
    "Requirement Redundancy",
    "Failure Impact Ranking",
    "Betweenness Centrality",
])

with tab1:
    st.subheader("Single Points of Failure (SPOF)")
    st.markdown("""
    Nodes whose removal causes one or more governance requirements to lose
    **all** evidence paths. Adapted from Fault Tree Analysis minimal cut sets
    (IEC 61025).
    """)

    spof_data = analytics["spof_analysis"]
    if spof_data["spof_nodes"]:
        for node_id, data in spof_data["spof_nodes"].items():
            with st.expander(f"{data['label']} ({data['node_type']}) — "
                             f"breaks {data['requirements_affected']} requirements"):
                st.markdown("**Requirements that lose all evidence:**")
                for req in data["requirements_losing_all_evidence"]:
                    st.markdown(f"- {req}")
    else:
        st.info("No single points of failure found.")

with tab2:
    st.subheader("Requirement Redundancy")
    st.markdown("""
    How many independent evidence paths does each governance requirement have?
    Lower redundancy = higher fragility. Requirements with 0-1 paths are
    **critically fragile**.
    """)

    redundancy = analytics["redundancy_index"]
    # Sort by fragility
    sorted_reqs = sorted(redundancy.items(),
                          key=lambda x: x[1]["n_paths"])

    for req_id, data in sorted_reqs:
        color = ("red" if data["fragility"] == "critical"
                 else "orange" if data["fragility"] == "moderate"
                 else "green")
        st.markdown(f":{color}[**{data['label']}**] — "
                    f"{data['n_paths']} paths, "
                    f"{data['n_reachable_benchmarks']} benchmarks "
                    f"({data['fragility']})")
        if data["reachable_benchmarks"]:
            st.caption(f"  Benchmarks: {', '.join(data['reachable_benchmarks'][:5])}")

with tab3:
    st.subheader("Failure Impact Ranking")
    st.markdown("""
    **Blast radius**: how many governance requirements are affected (even partially)
    by each node's removal. Ranked by impact.
    """)

    impact = analytics["failure_impact"]
    top_impact = list(impact.items())[:15]
    if top_impact:
        labels = [d["label"][:25] for _, d in top_impact]
        values = [d["requirements_affected"] for _, d in top_impact]

        fig_impact = go.Figure(go.Bar(
            x=values, y=labels,
            orientation="h",
            marker_color=["#e74c3c" if v >= 4 else "#f39c12" if v >= 2 else "#3498db"
                          for v in values],
        ))
        fig_impact.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis_title="Requirements Affected",
            height=400,
            margin=dict(l=200),
        )
        st.plotly_chart(fig_impact, use_container_width=True)

with tab4:
    st.subheader("Betweenness Centrality")
    st.markdown("""
    Identifies **bottleneck nodes** that mediate many governance-requirement-to-evidence
    paths. High centrality = removing this node disrupts many paths.
    """)

    centrality = analytics["betweenness_centrality"]
    top_central = list(centrality.items())[:15]
    if top_central:
        labels = [d["label"][:25] for _, d in top_central]
        values = [d["betweenness_centrality"] for _, d in top_central]

        fig_central = go.Figure(go.Bar(
            x=values, y=labels,
            orientation="h",
            marker_color="#3498db",
        ))
        fig_central.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis_title="Betweenness Centrality",
            height=400,
            margin=dict(l=200),
        )
        st.plotly_chart(fig_central, use_container_width=True)


# =============================================================================
# KEY FINDINGS
# =============================================================================

st.markdown("---")
st.header("Key Findings")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("SPOF Nodes", analytics["spof_analysis"]["n_spof_nodes"])
    st.caption("Nodes whose removal breaks governance requirements entirely")

with col2:
    critical_count = sum(1 for d in analytics["redundancy_index"].values()
                          if d["fragility"] == "critical")
    st.metric("Critically Fragile Requirements", critical_count)
    st.caption("Requirements with 0-1 evidence paths")

with col3:
    zero_evidence = sum(1 for d in analytics["redundancy_index"].values()
                         if d["n_reachable_benchmarks"] == 0)
    st.metric("Requirements with Zero Evidence", zero_evidence)
    st.caption("Active governance requirements with no benchmark evidence")

st.markdown("""
### Interpretation

The evaluation ecosystem exhibits significant structural fragility:

1. **Deception and power-seeking governance requirements have ZERO benchmark evidence** —
   7 active governance requirements (IDAIS, EU AI Act, Seoul, Anthropic ASL, DeepMind FSF)
   depend on domains with no standardized evaluation.

2. **Safety domains are single points of failure** — each domain node is a bottleneck
   between governance requirements and benchmarks, with no redundant pathways.

3. **Most evaluation capacity is concentrated in capability benchmarks** —
   organizations like OpenAI and Epoch AI evaluate capability benchmarks (GPQA, MATH)
   extensively, while safety-specific benchmarks (WMDP, HarmBench) have minimal coverage.

**Recommendation**: Priority investment in (a) deception/power-seeking evaluation,
(b) secondary bio-risk evaluation pathways beyond WMDP, (c) organizational diversity
in safety evaluation.
""")

# Data source transparency
with st.expander("Data Sources & Reproducibility"):
    st.markdown(f"""
    **Graph construction is {metadata['edge_counts']['automated']}/{metadata['edge_counts']['total']}
    automated** from publicly available structured data:

    - `framework_mapping.json` — governance requirements → safety domains
    - `epoch_ai_benchmark_runs.csv` — benchmark evaluations, organizations, models
    - `safety_eval_dataset.json` — unified dataset of 860 evaluation records
    - `benchmark_domain_codebook` — transparent mapping of benchmarks to safety domains
      ({metadata['edge_counts']['codebook']} edges, published with paper)

    The codebook is the ONE layer requiring human judgment. It is version-controlled,
    published with the paper, and can be challenged by anyone. Users can substitute
    their own codebook and re-run the analysis.
    """)
