"""
Trace View - Bidirectional traceability from metric to policy and back.

Two views:
1. FORWARD: Policy → Requirement → Gap → Metric → Status
   "How did we operationalize this policy?"

2. BACKWARD: Status → Metric → Mapping → Requirement → Policy
   "Why does this metric matter?"

This page uses the ChainBuilder to assemble JustificationChains dynamically
from multiple data sources, providing full transparency on every decision.
"""

import streamlit as st
import json
from pathlib import Path
from datetime import datetime
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.chains.chain_builder import ChainBuilder
from src.policy_parser import JustificationChain


# =============================================================================
# CHAIN BUILDER (cached)
# =============================================================================

@st.cache_resource
def get_chain_builder():
    """Get cached chain builder instance."""
    builder = ChainBuilder()
    builder.load_all_sources()
    return builder


@st.cache_data
def load_expanded_metrics():
    """Load metrics definitions and model data."""
    data_path = Path(__file__).parent.parent.parent / "data" / "expanded_metrics.json"
    if data_path.exists():
        with open(data_path) as f:
            return json.load(f)
    return {"metrics_definitions": {}, "model_data": []}


# Helper functions removed - now using ChainBuilder for all chain assembly


# =============================================================================
# UI COMPONENTS
# =============================================================================

def render_uncertainty_breakdown(chain: JustificationChain):
    """Render uncertainty as a visual breakdown from JustificationChain."""
    st.markdown("#### 📊 Uncertainty Breakdown")

    unc = chain.uncertainty_assessment
    cols = st.columns(4)

    components = [
        ("Policy", unc.policy_uncertainty, unc.policy_uncertainty_reason, "📜"),
        ("Mapping", unc.mapping_uncertainty, unc.mapping_uncertainty_reason, "🎯"),
        ("Measurement", unc.measurement_uncertainty, unc.measurement_uncertainty_reason, "📏"),
        ("Temporal", unc.temporal_uncertainty, unc.temporal_uncertainty_reason, "⏰")
    ]

    for col, (name, value, reason, icon) in zip(cols, components):
        with col:
            # Invert for display (show confidence, not uncertainty)
            confidence = 1 - value
            st.markdown(f"**{icon} {name}**")
            st.progress(confidence)
            st.caption(f"{confidence*100:.0f}% confident")
            st.caption(reason)

    # Composite
    composite_confidence = 1 - unc.composite_uncertainty
    st.markdown(f"**Overall Confidence: {composite_confidence*100:.0f}%**")
    st.progress(composite_confidence)


def render_forward_trace(chain: JustificationChain, metric_def: dict):
    """Render forward trace: Policy → Status using JustificationChain."""
    st.markdown("## ➡️ Forward Trace: Policy → Status")
    st.caption("How we operationalize this policy requirement")

    req = chain.policy_requirement
    spec = chain.specification_analysis
    mapping = chain.threshold_mapping

    # Step 1: Policy
    st.markdown("### 1️⃣ Policy Requirement")
    st.info(f"**{req.framework_name}** ({req.section_reference})")
    st.markdown(f"> {req.original_text}")
    st.caption(f"**Intent:** {req.intent_summary}")

    # Step 2: Specification Analysis
    st.markdown("### 2️⃣ Specification Analysis")
    cols = st.columns(2)
    with cols[0]:
        st.metric("Specification Score", f"{spec.specification_score:.0f}/100")
    with cols[1]:
        st.metric("Determinacy", spec.determinacy_level.value.upper())

    if spec.gaps:
        st.warning(f"**{len(spec.gaps)} specification gaps identified:**")
        for gap in spec.gaps:
            st.markdown(f"- **{gap.dimension.value}:** {gap.description}")

    # Step 3: Our Mapping
    st.markdown("### 3️⃣ Our Operationalization")
    metric_name = metric_def.get("name", mapping.metric_id)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Metric:** {metric_name}")
        st.markdown(f"**Threshold:** {mapping.threshold_value} {metric_def.get('unit', '')}")
    with col2:
        jtype = mapping.justification_type.value
        confidence = mapping.confidence.value
        jtype_colors = {
            "legally_specified": "🟢",
            "company_rsp": "🔵",
            "research_empirical": "🟡",
            "llm_interpretation": "🔴"
        }
        st.markdown(f"**Justification:** {jtype_colors.get(jtype, '⚪')} {jtype.upper()}")
        st.markdown(f"**Confidence:** {confidence.upper()}")

    # Step 4: Current Status (if available)
    if chain.current_value is not None:
        st.markdown("### 4️⃣ Current Status")

        status_colors = {"safe": "green", "warning": "orange", "critical": "red"}
        status = chain.status or "unknown"

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Value", f"{chain.current_value} {metric_def.get('unit', '')}")
        with col2:
            st.metric("Distance to Threshold", f"{chain.distance_to_threshold:.0f}%")
        with col3:
            st.markdown(f"**Status:** :{status_colors.get(status, 'gray')}[{status.upper()}]")

        if chain.current_value_source:
            st.caption(f"Source: {chain.current_value_source}")


def render_backward_trace(chain: JustificationChain, metric_def: dict):
    """Render backward trace: Status → Policy using JustificationChain."""
    st.markdown("## ⬅️ Backward Trace: Why Does This Matter?")
    st.caption("Trace from metric back to policy intent")

    req = chain.policy_requirement
    spec = chain.specification_analysis
    mapping = chain.threshold_mapping
    metric_name = metric_def.get("name", mapping.metric_id)

    # Start with current value
    if chain.current_value is not None:
        st.markdown(f"### Current: {chain.current_value} {metric_def.get('unit', '')}")
        st.caption(f"Metric: {metric_name}")
    else:
        st.markdown(f"### Metric: {metric_name}")

    # Why this metric?
    st.markdown("### ❓ Why Track This Metric?")
    st.markdown(f"""
    This metric maps to a **governance requirement** that says:

    > "{req.original_text[:200]}..."

    From **{req.framework_name}** ({req.section_reference})
    """)

    # What's the intent?
    st.markdown("### 🎯 Policy Intent")
    st.info(req.intent_summary)

    # Why this threshold?
    st.markdown("### 📊 Why This Threshold?")
    jtype = mapping.justification_type.value

    if jtype == "legally_specified":
        st.success("✅ **Legally specified** - This threshold comes directly from law/regulation.")
    elif jtype == "company_rsp":
        st.info("🔵 **Company RSP** - This threshold comes from a company's published safety policy.")
    elif jtype == "research_empirical":
        st.info("🟡 **Research-based** - This threshold is based on empirical research findings.")
    else:
        st.warning("🔶 **Interpretation** - This threshold is our operationalization of vague policy text.")

    if mapping.justification_reasoning:
        st.markdown(f"**Reasoning:** {mapping.justification_reasoning}")

    # Uncertainty context - using chain's uncertainty assessment
    render_uncertainty_breakdown(chain)

    # Limitations from specification gaps
    st.markdown("### ⚠️ Important Limitations")
    if spec.gaps:
        for gap in spec.gaps:
            dim = gap.dimension.value
            if dim == "threshold_value":
                st.warning(f"**Threshold Gap:** {gap.description}")
            elif dim == "measurement_method":
                st.warning(f"**Measurement Gap:** {gap.description}")
            else:
                st.info(f"**{dim.replace('_', ' ').title()}:** {gap.description}")

    # Known limitations from mapping
    if mapping.known_limitations:
        for lim in mapping.known_limitations:
            st.caption(f"⚠️ {lim}")


# =============================================================================
# MAIN PAGE
# =============================================================================

def main():
    st.set_page_config(
        page_title="Trace View | AI Safety Tracker",
        page_icon="🔍",
        layout="wide"
    )

    st.title("🔍 Trace View")
    st.markdown("""
    **Bidirectional traceability:** Understand the connection between metrics and policies.
    - **Forward:** How does policy become a threshold?
    - **Backward:** Why does this metric matter?

    *Powered by JustificationChain - full transparency on every decision.*
    """)

    # Get chain builder and metrics data
    builder = get_chain_builder()
    metrics_data = load_expanded_metrics()
    model_data = metrics_data.get("model_data", [])
    metrics_defs = metrics_data.get("metrics_definitions", {})

    # Build all chains to get available metrics
    all_chains = builder.build_all_chains()

    if not all_chains:
        st.warning("No chains found. Check policy requirements and metrics data.")
        return

    # Get unique metrics from chains
    metric_ids = list(set(c.threshold_mapping.metric_id for c in all_chains))

    # Selection
    st.markdown("### Select a Metric")

    col1, col2 = st.columns(2)

    with col1:
        metric_id = st.selectbox(
            "Metric",
            metric_ids,
            format_func=lambda x: metrics_defs.get(x, {}).get("name", x)
        )

    with col2:
        # Get models that have this metric
        models_with_metric = [
            m["name"] for m in model_data
            if metric_id in m.get("metrics", {})
        ]
        if models_with_metric:
            selected_model = st.selectbox("Model (optional)", ["None"] + models_with_metric)
        else:
            selected_model = "None"
            st.caption("No model data available for this metric")

    # Get chain for this metric (with optional model)
    model_name = selected_model if selected_model != "None" else None
    chain = builder.get_chain_for_metric(metric_id, model_name)

    if not chain:
        st.warning(f"No chain found for metric: {metric_id}")
        return

    metric_def = metrics_defs.get(metric_id, {})

    # Show chain stats
    stats = builder.get_summary_stats()
    with st.expander("📊 Chain Assembly Stats"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Chains", stats["total_chains"])
        with col2:
            st.metric("Avg Uncertainty", f"{stats['average_uncertainty']:.0%}")
        with col3:
            st.metric("Critical Status", stats["by_status"].get("critical", 0))
        with col4:
            st.metric("Data Sources", len(stats["data_sources_loaded"]))

    # Tabs for forward/backward
    st.divider()
    tab1, tab2, tab3 = st.tabs(["➡️ Forward Trace", "⬅️ Backward Trace", "📝 Raw Narrative"])

    with tab1:
        render_forward_trace(chain, metric_def)

    with tab2:
        render_backward_trace(chain, metric_def)

    with tab3:
        st.markdown("### Generated Forward Narrative")
        st.text(chain.get_forward_narrative())
        st.markdown("---")
        st.markdown("### Generated Backward Narrative")
        st.text(chain.get_backward_narrative())

    # Show other chains for same metric (multiple policy sources)
    other_chains = [c for c in all_chains if c.threshold_mapping.metric_id == metric_id and c.chain_id != chain.chain_id]
    if other_chains:
        st.divider()
        st.markdown("### 📜 Other Policy Sources for This Metric")
        for i, other_chain in enumerate(other_chains, 2):
            with st.expander(f"{i}. {other_chain.policy_requirement.framework_name}"):
                st.markdown(f"> {other_chain.policy_requirement.original_text[:200]}...")
                st.caption(f"Threshold: {other_chain.threshold_mapping.threshold_value}")
                st.caption(f"Justification: {other_chain.threshold_mapping.justification_type.value}")


if __name__ == "__main__":
    main()
