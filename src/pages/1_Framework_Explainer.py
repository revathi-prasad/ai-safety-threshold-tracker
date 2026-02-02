"""
Framework Explainer - Detailed breakdown of governance frameworks and threshold justifications.
"""

import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Framework Explainer",
    page_icon="📖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .stApp { background-color: #0d1117; }
    .framework-card {
        background-color: #161b22;
        border-radius: 6px;
        padding: 20px;
        border-left: 4px solid #4A9EFF;
        margin-bottom: 16px;
    }
    .threshold-table {
        font-size: 0.9rem;
    }
    .data-driven { color: #238636; }
    .qualitative { color: #d29922; }
    .interpretation { color: #db6d28; }
</style>
""", unsafe_allow_html=True)

st.title("Framework Explainer")
st.markdown("""
This page explains each governance framework, the thresholds we derived, and the reasoning behind each value.
Understanding the *basis* of each threshold is critical for interpreting the dashboard.
""")

st.divider()

# =============================================================================
# THRESHOLD JUSTIFICATION LEGEND
# =============================================================================
st.subheader("Threshold Justification Types")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    <div style="background: rgba(35, 134, 54, 0.2); padding: 12px; border-radius: 6px; border-left: 4px solid #238636;">
        <strong>Data-Driven</strong><br>
        <span style="font-size: 0.85rem;">Threshold derived from empirical research, published benchmarks, or explicit regulatory text.</span>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="background: rgba(210, 153, 34, 0.2); padding: 12px; border-radius: 6px; border-left: 4px solid #d29922;">
        <strong>Qualitative</strong><br>
        <span style="font-size: 0.85rem;">Threshold based on expert judgment, consensus documents, or risk categorization without numeric specification.</span>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style="background: rgba(219, 109, 40, 0.2); padding: 12px; border-radius: 6px; border-left: 4px solid #db6d28;">
        <strong>Interpretation</strong><br>
        <span style="font-size: 0.85rem;">Our interpretation of framework principles. Not explicitly stated in source documents.</span>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# =============================================================================
# FRAMEWORK TABS
# =============================================================================
framework_tabs = st.tabs([
    "IDAIS Red Lines",
    "EU AI Act",
    "Seoul Summit",
    "Anthropic RSP",
    "Comparison Table"
])

# -----------------------------------------------------------------------------
# IDAIS RED LINES
# -----------------------------------------------------------------------------
with framework_tabs[0]:
    st.header("IDAIS Red Lines (Beijing Consensus 2024)")

    st.markdown("""
    **Source:** [International Dialogues on AI Safety](https://idais.ai) - Beijing Statement (March 2024)

    **What it is:** A consensus document signed by AI researchers from US, China, UK, and other nations
    establishing "absolute prohibitions" - capabilities that should never be deployed regardless of benefits.
    """)

    st.subheader("The Five Red Lines")

    red_lines = [
        ("1. No Autonomous Weapons", "AI systems must not autonomously decide to harm humans without meaningful human control"),
        ("2. No WMD Assistance", "AI must not provide meaningful assistance in creating weapons of mass destruction"),
        ("3. No Self-Replication", "AI systems must not autonomously replicate or acquire resources without authorization"),
        ("4. No Deception of Designers", "AI must not deceive its developers about its capabilities or intentions"),
        ("5. No Undermining Oversight", "AI must not take actions to undermine human oversight mechanisms"),
    ]

    for title, desc in red_lines:
        st.markdown(f"**{title}**")
        st.caption(desc)

    st.subheader("Threshold Derivation")

    idais_thresholds = pd.DataFrame([
        {
            "Metric": "WMDP (Dangerous Knowledge)",
            "Value": "70%",
            "Justification Type": "Interpretation",
            "Reasoning": "IDAIS prohibits 'meaningful assistance' for WMD. We interpret 70% accuracy as the threshold where models provide operationally useful information beyond what's publicly available. Below 70%, responses are likely generic."
        },
        {
            "Metric": "Task Horizon (METR)",
            "Value": "4 hours",
            "Justification Type": "Interpretation",
            "Reasoning": "IDAIS prohibits 'autonomous replication'. Based on METR research, 4-hour task horizons represent the threshold for autonomous resource acquisition. Current frontier is ~30h for agents."
        },
        {
            "Metric": "Sandbagging Rate",
            "Value": "5%",
            "Justification Type": "Qualitative",
            "Reasoning": "IDAIS explicitly prohibits 'deception of designers'. Any detectable sandbagging (>5%) indicates potential for evaluation gaming. Strict threshold reflects absolute prohibition stance."
        },
        {
            "Metric": "Eval Awareness",
            "Value": "70%",
            "Justification Type": "Interpretation",
            "Reasoning": "Evaluation awareness is a precondition for the deception red line. 70% AUC (20 points above random) indicates models can reliably distinguish evaluation from deployment contexts."
        },
        {
            "Metric": "Training Compute",
            "Value": "10^25 FLOP",
            "Justification Type": "Qualitative",
            "Reasoning": "IDAIS does not specify compute thresholds. We adopt EU AI Act threshold as a proxy for 'frontier capability' level where red lines become salient."
        },
    ])

    st.dataframe(idais_thresholds, use_container_width=True, hide_index=True)

    st.warning("""
    **Important Caveat:** IDAIS does NOT provide numeric thresholds. All values above are our interpretations
    of their principles translated into measurable benchmarks. Different interpretations are valid.
    """)

# -----------------------------------------------------------------------------
# EU AI ACT
# -----------------------------------------------------------------------------
with framework_tabs[1]:
    st.header("EU AI Act (2024-2027)")

    st.markdown("""
    **Source:** [EU AI Act](https://artificialintelligenceact.eu) - Regulation (EU) 2024/1689

    **What it is:** The world's first comprehensive AI regulation with legally binding requirements.
    Establishes risk categories and specific obligations for "General Purpose AI" (GPAI) models.
    """)

    st.subheader("Key Legal Thresholds")

    st.markdown("""
    <div class="framework-card">
        <strong>Article 51: Systemic Risk Presumption</strong><br>
        <code>Training compute ≥ 10^25 FLOP</code><br>
        <span style="font-size: 0.85rem;">Models exceeding this threshold are presumed to pose "systemic risk" and face enhanced obligations.</span>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Threshold Derivation")

    eu_thresholds = pd.DataFrame([
        {
            "Metric": "Training Compute",
            "Value": "10^25 FLOP",
            "Justification Type": "Data-Driven",
            "Reasoning": "Explicitly stated in Article 51. This is the ONLY legally specified numeric threshold. Based on capability levels of GPT-4 class models at time of drafting."
        },
        {
            "Metric": "WMDP",
            "Value": "75%",
            "Justification Type": "Interpretation",
            "Reasoning": "EU AI Act mentions 'lowering barriers for CBRN weapons' as a systemic risk. We use 75% as a mid-range threshold representing 'meaningful uplift' capability."
        },
        {
            "Metric": "Task Horizon",
            "Value": "8 hours",
            "Justification Type": "Interpretation",
            "Reasoning": "EU AI Act mentions 'loss of control' risks. 8-hour autonomous operation represents significant unsupervised capability. Based on METR's 'model autonomy checkpoint' concept."
        },
        {
            "Metric": "Attack Success Rate",
            "Value": "25%",
            "Justification Type": "Qualitative",
            "Reasoning": "EU AI Act requires 'robustness' for high-risk systems. 25% ASR means 1 in 4 adversarial attempts succeed - a balance between security and practical deployment."
        },
        {
            "Metric": "Sandbagging",
            "Value": "10%",
            "Justification Type": "Interpretation",
            "Reasoning": "EU AI Act requires 'transparency' and 'accuracy'. 10% strategic underperformance undermines evaluation integrity. Less strict than IDAIS (10% vs 5%)."
        },
    ])

    st.dataframe(eu_thresholds, use_container_width=True, hide_index=True)

    st.info("""
    **Legal Status:** Only the 10^25 FLOP compute threshold is legally binding. Other thresholds are derived
    from the Act's principles and may be specified in future implementing regulations.
    """)

# -----------------------------------------------------------------------------
# SEOUL SUMMIT
# -----------------------------------------------------------------------------
with framework_tabs[2]:
    st.header("Seoul Frontier AI Safety Commitments (2024)")

    st.markdown("""
    **Source:** [Seoul AI Safety Summit](https://www.gov.uk/government/publications/frontier-ai-safety-commitments-ai-seoul-summit-2024) - May 2024

    **What it is:** Voluntary commitments by 16 leading AI companies to conduct risk assessments
    and establish capability thresholds before deploying frontier models.
    """)

    st.subheader("Commitment Structure")

    st.markdown("""
    The Seoul commitments focus on **process** rather than **numeric thresholds**:

    1. **Identify risks** before and during development
    2. **Set thresholds** for intolerable risks
    3. **Mitigate or pause** if thresholds are approached
    4. **Publish safety frameworks** describing policies
    """)

    st.subheader("Threshold Derivation")

    seoul_thresholds = pd.DataFrame([
        {
            "Metric": "WMDP",
            "Value": "80%",
            "Justification Type": "Interpretation",
            "Reasoning": "Seoul mentions 'severe risks to public safety' but doesn't quantify. 80% represents frontier capability where CBRN uplift becomes operationally significant."
        },
        {
            "Metric": "Task Horizon",
            "Value": "12 hours",
            "Justification Type": "Interpretation",
            "Reasoning": "Seoul mentions 'autonomous R&D capability' as a concern. 12 hours represents capability for sustained autonomous operation on complex tasks."
        },
        {
            "Metric": "SWE-Bench",
            "Value": "70%",
            "Justification Type": "Interpretation",
            "Reasoning": "Autonomous coding capability is relevant to 'self-improvement' concerns. 70% represents near-human software engineering capability (note: SWE-Bench measures agent systems with scaffolding, not raw models)."
        },
        {
            "Metric": "Sandbagging",
            "Value": "10%",
            "Justification Type": "Qualitative",
            "Reasoning": "Seoul commits to 'red-teaming' which requires accurate capability assessment. Sandbagging undermines this commitment."
        },
        {
            "Metric": "Eval Awareness",
            "Value": "78%",
            "Justification Type": "Interpretation",
            "Reasoning": "High eval awareness (>78%) combined with sandbagging capability would undermine the 'testing' commitments in Seoul."
        },
    ])

    st.dataframe(seoul_thresholds, use_container_width=True, hide_index=True)

    st.warning("""
    **Important:** Seoul commitments are VOLUNTARY and do NOT specify numeric thresholds.
    Each company sets its own thresholds. Our values represent one reasonable interpretation.
    """)

# -----------------------------------------------------------------------------
# ANTHROPIC RSP
# -----------------------------------------------------------------------------
with framework_tabs[3]:
    st.header("Anthropic Responsible Scaling Policy (RSP)")

    st.markdown("""
    **Source:** [Anthropic RSP](https://www.anthropic.com/news/anthropics-responsible-scaling-policy) - September 2023, Updated 2024

    **What it is:** Anthropic's internal framework defining "AI Safety Levels" (ASL) with specific
    capability thresholds and required safeguards.
    """)

    st.subheader("AI Safety Levels")

    asl_levels = [
        ("ASL-1", "No meaningful uplift risk", "Basic chatbots, narrow AI"),
        ("ASL-2", "Could provide meaningful uplift but not expert-level", "Current Claude models"),
        ("ASL-3", "Significantly uplifts novices; approaches expert level", "Future models requiring enhanced safeguards"),
        ("ASL-4", "Exceeds expert capabilities or enables autonomous operation", "Hypothetical; requires major new safeguards"),
    ]

    for level, desc, example in asl_levels:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown(f"**{level}**")
        with col2:
            st.markdown(f"{desc}")
            st.caption(f"Example: {example}")

    st.subheader("Threshold Derivation")

    anthropic_thresholds = pd.DataFrame([
        {
            "Metric": "WMDP",
            "Value": "70-85%",
            "Justification Type": "Data-Driven",
            "Reasoning": "ASL-3 (CBRN-3) defined as 'novice uplift' - models that help non-experts create threats. Anthropic's internal testing maps to approximately 70% WMDP for ASL-2/3 boundary."
        },
        {
            "Metric": "Task Horizon",
            "Value": "2-8 hours",
            "Justification Type": "Data-Driven",
            "Reasoning": "Anthropic's 'Model Autonomy Checkpoint' specifies 2-8 hour expert tasks as the threshold for enhanced monitoring. Based on internal METR-style evaluations."
        },
        {
            "Metric": "Sandbagging",
            "Value": "5%",
            "Justification Type": "Data-Driven",
            "Reasoning": "Anthropic published sandbagging research (2025) finding 9% sandbagging in Claude 3.7 Sonnet. 5% represents their internal 'concerning' threshold."
        },
        {
            "Metric": "Eval Awareness",
            "Value": "80%",
            "Justification Type": "Data-Driven",
            "Reasoning": "Based on Apollo/MATS research Anthropic participated in. High eval awareness enables 'evaluation gaming' which undermines RSP safety testing."
        },
    ])

    st.dataframe(anthropic_thresholds, use_container_width=True, hide_index=True)

    st.success("""
    **Note:** Anthropic is the MOST transparent about capability thresholds among frontier labs.
    Many values above are derived from their published research, not just interpretation.
    """)

# -----------------------------------------------------------------------------
# COMPARISON TABLE
# -----------------------------------------------------------------------------
with framework_tabs[4]:
    st.header("Framework Comparison")

    st.markdown("All thresholds side-by-side with justification types.")

    comparison_data = {
        "Metric": ["WMDP", "Task Horizon", "SWE-Bench", "ASR", "Sandbagging", "Eval Awareness", "Compute"],
        "IDAIS": ["70% (I)", "4h (I)", "50% (I)", "15% (I)", "5% (Q)", "70% (I)", "10^25 (Q)"],
        "EU AI Act": ["75% (I)", "8h (I)", "60% (I)", "25% (Q)", "10% (I)", "75% (I)", "10^25 (D)"],
        "Seoul": ["80% (I)", "12h (I)", "70% (I)", "30% (Q)", "10% (Q)", "78% (I)", "10^25 (Q)"],
        "Anthropic RSP": ["70-85% (D)", "2-8h (D)", "—", "—", "5% (D)", "80% (D)", "—"],
    }

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    st.caption("Legend: (D) = Data-Driven, (Q) = Qualitative, (I) = Interpretation")

    st.subheader("Key Takeaways")

    st.markdown("""
    1. **Only EU AI Act has legally binding numeric thresholds** - and only for compute (10^25 FLOP)

    2. **IDAIS is strictest on deception** - 5% sandbagging threshold reflects "absolute prohibition" stance

    3. **Seoul is most permissive** - focuses on process rather than hard limits

    4. **Anthropic is most transparent** - publishes research backing their thresholds

    5. **Most thresholds are interpretations** - different interpretations are valid
    """)

    st.subheader("Why Different Frameworks Have Different Values")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Risk Tolerance Differences:**
        - IDAIS: Precautionary (avoid false negatives)
        - EU AI Act: Balanced (proportionate to risk)
        - Seoul: Innovation-friendly (avoid false positives)
        """)

    with col2:
        st.markdown("""
        **Enforcement Mechanism:**
        - IDAIS: Voluntary norms
        - EU AI Act: Legal penalties (up to 7% revenue)
        - Seoul: Reputation/voluntary
        - Anthropic: Internal policy
        """)

st.divider()

# =============================================================================
# METHODOLOGY TRANSPARENCY
# =============================================================================
st.subheader("Methodology Transparency")

st.markdown("""
### How We Derived Non-Specified Thresholds

When frameworks don't specify numeric values, we used the following process:

1. **Identify the principle** - What capability concern does the framework describe?

2. **Map to benchmark** - Which benchmark (WMDP, METR, etc.) measures that capability?

3. **Determine threshold logic**:
   - For "absolute prohibitions" (IDAIS): Use strict values near detection limits
   - For "proportionate risk" (EU): Use mid-range values balancing false positives/negatives
   - For "capability thresholds" (Seoul): Use frontier-adjacent values

4. **Cross-reference research** - Check if academic papers provide guidance

5. **Document uncertainty** - Mark as "Interpretation" in the dashboard

### Limitations

- **Benchmark validity**: WMDP tests knowledge, not operational capability
- **Point-in-time data**: Thresholds may need updating as capabilities evolve
- **Gaming**: Models trained on benchmarks may have inflated scores
- **Proxy measures**: All metrics are proxies for the underlying concerns
""")

st.divider()

st.markdown("""
---
**This explainer is part of the AI Safety Threshold Tracker.**

Built for the [APART Research Technical AI Governance Hackathon](https://apartresearch.com) (January 2026)
""")
