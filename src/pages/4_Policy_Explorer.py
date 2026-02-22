"""
Policy Explorer - Browse extracted policy requirements and their operationalization.

This page shows:
1. Policy requirements extracted from governance frameworks
2. Specification analysis (what's specified vs. what's missing)
3. How we map requirements to metrics (with justification)
4. Uncertainty levels for each mapping
5. Real-world incident cross-reference from AIID (Experiment 2)
6. Evidence quality from GRADE assessment (Contribution 1)
"""

import streamlit as st
import json
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import load_incident_linkage, load_egm_results


# =============================================================================
# CONSTANTS
# =============================================================================

# Map AIID incident categories to our capability categories
# Source: experiment_2_incident_linkage_results.json -> risk_classification.category_counts
AIID_TO_CAPABILITY = {
    "discrimination": "dangerous_knowledge",  # closest governance domain
    "cyber": "cyberattacks",
    "privacy": "cyberattacks",
    "misinformation": "dangerous_knowledge",
    "manipulation": "dangerous_knowledge",
    "toxicity": "dangerous_knowledge",
    "capability_failure": "autonomous_replication",
    "misuse": "cyberattacks",
    "high_risk": "autonomous_replication",
    "transparency": "autonomous_replication",
}

# Map capability_category to EGM domain names
CAPABILITY_TO_EGM_DOMAIN = {
    "dangerous_knowledge": "cbrn_weapons",
    "cyberattacks": "cyber_exploitation",
    "autonomous_replication": "autonomous_replication",
    "deception": "deception_and_self_preservation",
    "power_seeking": "deception_and_self_preservation",
    "model_autonomy": "autonomous_replication",
}

# Aggregate AIID categories into governance-relevant domains for display
INCIDENT_DOMAIN_MAPPING = {
    "dangerous_knowledge": ["misinformation", "manipulation", "toxicity"],
    "cyberattacks": ["cyber", "privacy", "misuse"],
    "autonomous_replication": ["capability_failure", "high_risk", "transparency"],
    "discrimination": ["discrimination"],
}


# =============================================================================
# DATA LOADING
# =============================================================================

@st.cache_data
def load_policy_requirements():
    """Load extracted policy requirements."""
    data_path = Path(__file__).parent.parent.parent / "data" / "policy_requirements" / "extracted_requirements.json"
    if data_path.exists():
        with open(data_path) as f:
            return json.load(f)
    return {"requirements": [], "metadata": {}, "summary_statistics": {}}


@st.cache_data
def load_expanded_metrics():
    """Load metrics definitions."""
    data_path = Path(__file__).parent.parent.parent / "data" / "expanded_metrics.json"
    if data_path.exists():
        with open(data_path) as f:
            return json.load(f)
    return {"metrics_definitions": {}}


# =============================================================================
# UI COMPONENTS
# =============================================================================

def render_specification_score(score: float):
    """Render specification score as a colored bar."""
    if score >= 75:
        color = "green"
        label = "Well Specified"
    elif score >= 50:
        color = "orange"
        label = "Partially Specified"
    else:
        color = "red"
        label = "Under-Specified"

    st.progress(score / 100)
    st.caption(f"Specification Score: {score:.0f}/100 ({label})")


def render_justification_badge(jtype: str):
    """Render justification type as colored badge."""
    colors = {
        "LEGALLY_SPECIFIED": "🟢",
        "COMPANY_RSP": "🔵",
        "RESEARCH_EMPIRICAL": "🟣",
        "EXPERT_CONSENSUS": "🟡",
        "BENCHMARK_BASELINE": "🟠",
        "LLM_INTERPRETATION": "🔴"
    }
    icon = colors.get(jtype, "⚪")
    return f"{icon} {jtype.replace('_', ' ').title()}"


def render_confidence_badge(confidence: str):
    """Render confidence level."""
    badges = {
        "high": "✅ High Confidence",
        "medium": "⚠️ Medium Confidence",
        "low": "🔶 Low Confidence",
        "speculative": "❓ Speculative"
    }
    return badges.get(confidence, confidence)


def get_incident_count_for_category(category: str, incident_data: dict) -> int:
    """Get total AIID incidents relevant to a capability category."""
    category_counts = incident_data.get("risk_classification", {}).get("category_counts", {})
    aiid_cats = INCIDENT_DOMAIN_MAPPING.get(category, [])
    return sum(category_counts.get(c, 0) for c in aiid_cats)


def get_egm_grade_for_category(category: str, egm_data: dict) -> str:
    """Get best GRADE rating across tiers for a capability category's EGM domain."""
    domain = CAPABILITY_TO_EGM_DOMAIN.get(category)
    if not domain:
        return "NO_DOMAIN"
    graded_matrix = egm_data.get("graded_matrix", {})
    domain_data = graded_matrix.get(domain, {})
    if not domain_data:
        return "EMPTY"
    # Return best (most sufficient) rating across tiers
    priority = {"SUFFICIENT": 0, "LIMITED": 1, "INADEQUATE": 2, "EMPTY": 3}
    best = "EMPTY"
    for tier_data in domain_data.values():
        grade = tier_data.get("sufficiency", "EMPTY")
        if priority.get(grade, 3) < priority.get(best, 3):
            best = grade
    return best


def render_evidence_badges(category: str, incident_data: dict, egm_data: dict):
    """Render incident count and GRADE evidence badge for a requirement."""
    parts = []

    # Incident count badge
    if incident_data:
        n_incidents = get_incident_count_for_category(category, incident_data)
        if n_incidents > 0:
            parts.append(
                f'<span style="background:#30363d;color:#f0883e;padding:2px 8px;'
                f'border-radius:12px;font-size:0.78rem;margin-right:6px;">'
                f'{n_incidents} AIID incidents</span>'
            )
        else:
            parts.append(
                f'<span style="background:#30363d;color:#8b949e;padding:2px 8px;'
                f'border-radius:12px;font-size:0.78rem;margin-right:6px;">'
                f'0 incidents</span>'
            )

    # GRADE evidence badge
    if egm_data:
        grade = get_egm_grade_for_category(category, egm_data)
        grade_styles = {
            "SUFFICIENT": ("background:#238636;color:#fff;", "SUFFICIENT evidence"),
            "LIMITED": ("background:#9e6a03;color:#fff;", "LIMITED evidence"),
            "INADEQUATE": ("background:#da3633;color:#fff;", "INADEQUATE evidence"),
            "EMPTY": ("background:#6e7681;color:#fff;", "NO evidence"),
            "NO_DOMAIN": ("background:#484f58;color:#8b949e;", "Unmapped domain"),
        }
        style, label = grade_styles.get(grade, grade_styles["EMPTY"])
        parts.append(
            f'<span style="{style}padding:2px 8px;border-radius:12px;'
            f'font-size:0.78rem;">{label}</span>'
        )

    if parts:
        st.markdown(" ".join(parts), unsafe_allow_html=True)


def render_requirement_card(req: dict, metrics_data: dict,
                            incident_data: dict = None, egm_data: dict = None):
    """Render a single policy requirement as a card."""
    spec = req.get("specification_analysis", {})
    category = req.get("capability_category", "")

    with st.container():
        # Header
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader(f"📜 {req['framework_name']}")
            st.caption(f"{req['section_reference']} | Category: {category}")
            render_evidence_badges(category, incident_data, egm_data)
        with col2:
            render_specification_score(spec.get("specification_score", 0))

        # Original text
        with st.expander("📖 Original Policy Text", expanded=False):
            st.markdown(f"> {req['original_text']}")
            st.caption(f"**Intent:** {req['intent_summary']}")

        # Specification Analysis
        st.markdown("#### Specification Analysis")

        spec_cols = st.columns(4)
        with spec_cols[0]:
            st.metric("Target Capability", "✅" if spec.get("has_target_capability") else "❌")
        with spec_cols[1]:
            st.metric("Measurement Method", "✅" if spec.get("has_measurement_method") else "❌")
        with spec_cols[2]:
            st.metric("Threshold Value", "✅" if spec.get("has_threshold_value") else "❌")
        with spec_cols[3]:
            st.metric("Verification", "✅" if spec.get("has_verification_procedure") else "❌")

        # Determinacy
        det_level = spec.get("determinacy_level", "unknown")
        det_colors = {"high": "green", "medium": "orange", "low": "red", "indeterminate": "gray"}
        st.markdown(f"**Determinacy:** :{det_colors.get(det_level, 'gray')}[{det_level.upper()}]")
        st.caption(spec.get("determinacy_reasoning", ""))

        # Gaps
        gaps = spec.get("gaps", [])
        if gaps:
            st.markdown("#### 🔍 Specification Gaps")
            for gap in gaps:
                severity_icon = {"critical": "🔴", "significant": "🟠", "minor": "🟡"}.get(gap.get("severity", ""), "⚪")
                with st.expander(f"{severity_icon} {gap['dimension'].replace('_', ' ').title()}: {gap['description'][:50]}..."):
                    st.markdown(f"**Gap:** {gap['description']}")
                    st.markdown(f"**Our Proposed Fill:** {gap.get('proposed_fill', 'None')}")
                    st.caption(f"*Justification:* {gap.get('fill_justification', 'None')}")
        else:
            st.success("✅ No specification gaps - this requirement is fully specified!")

        # Mappings
        mappings = req.get("mappings", [])
        if mappings:
            st.markdown("#### 🎯 Our Operationalization")
            for mapping in mappings:
                metric_id = mapping.get("metric_id", "")
                metric_def = metrics_data.get("metrics_definitions", {}).get(metric_id, {})
                metric_name = metric_def.get("name", metric_id)

                mcol1, mcol2, mcol3 = st.columns([2, 1, 2])
                with mcol1:
                    st.markdown(f"**Metric:** {metric_name}")
                    st.caption(f"`{metric_id}`")
                with mcol2:
                    threshold = mapping.get("threshold_value", "N/A")
                    unit = metric_def.get("unit", "")
                    st.metric("Threshold", f"{threshold}{unit}")
                with mcol3:
                    st.markdown(render_justification_badge(mapping.get("justification_type", "")))
                    st.caption(render_confidence_badge(mapping.get("confidence", "")))
        else:
            st.warning("⚠️ No metric mapping yet - this requirement is not operationalized")

        st.divider()


# =============================================================================
# MAIN PAGE
# =============================================================================

def main():
    st.set_page_config(
        page_title="Policy Explorer | AI Safety Tracker",
        page_icon="📜",
        layout="wide"
    )

    st.title("📜 Policy Explorer")
    st.markdown("""
    Browse policy requirements extracted from governance frameworks.
    See what's specified, what's missing, and how we fill the gaps.
    """)

    # Load data
    policy_data = load_policy_requirements()
    metrics_data = load_expanded_metrics()
    incident_data = load_incident_linkage()
    egm_data = load_egm_results()
    requirements = policy_data.get("requirements", [])
    stats = policy_data.get("summary_statistics", {})

    if not requirements:
        st.warning("No policy requirements loaded. Check data/policy_requirements/extracted_requirements.json")
        return

    # Summary stats
    st.markdown("### 📊 Overview")
    stat_cols = st.columns(4)
    with stat_cols[0]:
        st.metric("Total Requirements", stats.get("total_requirements", len(requirements)))
    with stat_cols[1]:
        by_spec = stats.get("by_specification_score", {})
        st.metric("Well Specified", by_spec.get("high_specification", 0))
    with stat_cols[2]:
        st.metric("Partially Specified", by_spec.get("medium_specification", 0))
    with stat_cols[3]:
        st.metric("Under-Specified", by_spec.get("low_specification", 0))

    # Real-world incident context
    if incident_data:
        st.divider()
        st.markdown("### Real-World Incident Context")
        st.caption("Cross-referenced with AI Incident Database (1,362 incidents, MIT risk classifications)")

        category_counts = incident_data.get("risk_classification", {}).get("category_counts", {})
        if category_counts:
            inc_cols = st.columns(4)
            # Aggregate into governance domains
            dk_count = sum(category_counts.get(c, 0) for c in ["misinformation", "manipulation", "toxicity"])
            cyber_count = sum(category_counts.get(c, 0) for c in ["cyber", "privacy", "misuse"])
            auto_count = sum(category_counts.get(c, 0) for c in ["capability_failure", "high_risk", "transparency"])
            disc_count = category_counts.get("discrimination", 0)

            with inc_cols[0]:
                st.metric("Dangerous Knowledge", dk_count, help="Misinformation + manipulation + toxicity incidents")
            with inc_cols[1]:
                st.metric("Cyber / Privacy", cyber_count, help="Cyber + privacy + misuse incidents")
            with inc_cols[2]:
                st.metric("Autonomy Failures", auto_count, help="Capability failure + high-risk incidents")
            with inc_cols[3]:
                st.metric("Discrimination", disc_count, help="Fairness & discrimination incidents")

            # Key mismatches callout
            st.markdown("""
            <div style="background-color: #21262d; padding: 12px; border-radius: 6px; margin-top: 8px; border-left: 3px solid #f0883e;">
                <strong style="color: #f0883e;">Evidence-Incident Mismatches</strong>
                <ul style="color: #c9d1d9; font-size: 0.85rem; margin: 4px 0 0 0;">
                    <li><strong>Discrimination</strong>: %d real-world incidents but <strong>zero systematic evaluation benchmarks</strong></li>
                    <li><strong>Deception / Power-seeking</strong>: 7 governance requirements, zero benchmarks, AND zero documented incidents</li>
                    <li><strong>CBRN</strong>: 4 governance frameworks require assessment, sole evidence source (WMDP) is 719 days old</li>
                </ul>
            </div>
            """ % disc_count, unsafe_allow_html=True)

    st.divider()

    # Filters
    st.markdown("### 🔎 Filter Requirements")
    filter_cols = st.columns(3)

    with filter_cols[0]:
        frameworks = list(set(r["framework_id"] for r in requirements))
        selected_framework = st.selectbox(
            "Framework",
            ["All"] + frameworks,
            format_func=lambda x: x.replace("_", " ").title() if x != "All" else x
        )

    with filter_cols[1]:
        categories = list(set(r["capability_category"] for r in requirements))
        selected_category = st.selectbox(
            "Capability Category",
            ["All"] + categories,
            format_func=lambda x: x.replace("_", " ").title() if x != "All" else x
        )

    with filter_cols[2]:
        justification_filter = st.selectbox(
            "Justification Type",
            ["All", "LEGALLY_SPECIFIED", "COMPANY_RSP", "LLM_INTERPRETATION"],
            format_func=lambda x: x.replace("_", " ").title() if x != "All" else x
        )

    # Apply filters
    filtered_reqs = requirements
    if selected_framework != "All":
        filtered_reqs = [r for r in filtered_reqs if r["framework_id"] == selected_framework]
    if selected_category != "All":
        filtered_reqs = [r for r in filtered_reqs if r["capability_category"] == selected_category]
    if justification_filter != "All":
        filtered_reqs = [r for r in filtered_reqs if any(
            m.get("justification_type") == justification_filter
            for m in r.get("mappings", [])
        )]

    st.caption(f"Showing {len(filtered_reqs)} of {len(requirements)} requirements")

    st.divider()

    # Render requirements
    st.markdown("### 📋 Policy Requirements")

    for req in filtered_reqs:
        render_requirement_card(req, metrics_data, incident_data, egm_data)

    # Methodology note
    st.divider()
    st.markdown("### 📚 Methodology")
    with st.expander("How We Extract and Analyze Requirements"):
        st.markdown("""
        **Extraction Process:**
        1. Source governance documents (IDAIS, EU AI Act, company RSPs)
        2. Identify capability-relevant requirements
        3. Extract original text and section references
        4. Summarize intent

        **Specification Analysis:**
        - **Target Capability:** Does the requirement specify WHAT capability?
        - **Measurement Method:** Does it specify HOW to measure?
        - **Threshold Value:** Does it specify WHAT VALUE triggers concern?
        - **Verification Procedure:** Does it specify HOW to verify compliance?

        **Determinacy Assessment:**
        - HIGH: Two experts would reach the same conclusion
        - MEDIUM: Some edge cases unclear
        - LOW: Substantial interpretation required
        - INDETERMINATE: Fundamentally ambiguous

        **Specification Score:**
        - Completeness (50%): 12.5 points each for target, method, threshold, procedure
        - Determinacy (50%): HIGH=50, MEDIUM=35, LOW=20, INDETERMINATE=5
        """)

    with st.expander("Justification Type Hierarchy"):
        st.markdown("""
        Our operationalizations are ranked by authority:

        | Type | Authority | Example |
        |------|-----------|---------|
        | 🟢 LEGALLY_SPECIFIED | Highest | EU AI Act: 10^25 FLOP |
        | 🔵 COMPANY_RSP | High | Anthropic: 2x CBRN uplift |
        | 🟣 RESEARCH_EMPIRICAL | Medium | Published benchmark validation |
        | 🟡 EXPERT_CONSENSUS | Medium | Survey of AI safety researchers |
        | 🟠 BENCHMARK_BASELINE | Low | Derived from benchmark baselines |
        | 🔴 LLM_INTERPRETATION | Lowest | Our interpretation of vague text |

        **Key Insight:** Most governance frameworks are under-specified.
        Our value is making the interpretation process transparent.
        """)


if __name__ == "__main__":
    main()
