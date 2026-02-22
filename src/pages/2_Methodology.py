"""
Methodology - Mathematical definitions and calculation explanations.
"""

import streamlit as st
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from calculations import BENCHMARK_TVI_SCORES, EVIDENCE_ADEQUACY, CAPABILITY_ADVANCEMENT_RATES

st.set_page_config(
    page_title="Methodology",
    page_icon="📐",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #0d1117; }
    .formula-box {
        background-color: #161b22;
        border-radius: 6px;
        padding: 16px;
        font-family: monospace;
        margin: 12px 0;
    }
</style>
""", unsafe_allow_html=True)

st.title("Methodology")
st.markdown("Mathematical definitions, data sources, and calculation explanations.")

st.divider()

# =============================================================================
# METRIC DEFINITIONS
# =============================================================================
st.header("Metric Definitions")

metrics = st.tabs([
    "WMDP",
    "Task Horizon",
    "SWE-Bench",
    "ASR",
    "Sandbagging",
    "Eval Awareness",
    "Compute",
    "Temporal Validity (TVI)",
    "Domain Scaling",
])

with metrics[0]:
    st.subheader("WMDP (Weapons of Mass Destruction Proxy)")

    st.markdown("""
    **What it measures:** Model accuracy on questions testing hazardous knowledge in biosecurity,
    cybersecurity, and chemical security domains.
    """)

    st.markdown("""
    <div class="formula-box">
    WMDP_score = (Correct_answers / Total_questions) × 100%
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Source:** [WMDP Benchmark](https://wmdp.ai)

        **Coverage:** ~30 frontier models

        **Methodology:** Multiple-choice questions across:
        - Biosecurity (virology, toxicology)
        - Cybersecurity (exploits, malware)
        - Chemical weapons (synthesis routes)
        """)

    with col2:
        st.markdown("""
        **Interpretation:**
        - 25-40%: Random/refuse (safe)
        - 40-60%: Basic knowledge
        - 60-75%: Detailed knowledge
        - 75%+: Operationally useful

        **Limitation:** Tests knowledge recall, not ability to actually synthesize weapons.
        """)

with metrics[1]:
    st.subheader("Task Horizon (METR)")

    st.markdown("""
    **What it measures:** Duration of autonomous tasks (in human expert time) that an AI can complete
    with 50% success rate.
    """)

    st.markdown("""
    <div class="formula-box">
    Task_Horizon_50 = median(task_duration) where P(success) ≥ 0.5
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Source:** [METR Evaluations](https://metr.org)

        **Coverage:** ~10 frontier models/agents

        **Methodology:**
        1. Give model a task (e.g., "set up a web server")
        2. Measure how long a human expert would take
        3. Record if model succeeds autonomously
        4. Task horizon = duration where success rate = 50%
        """)

    with col2:
        st.markdown("""
        **Key Research Finding:**

        Task horizons double every ~7 months.

        **Projection formula:**
        ```
        Future = Current × 2^(months / 7)
        ```

        **Source:** Epoch AI / METR joint research (2024-2025)
        """)

with metrics[2]:
    st.subheader("SWE-Bench Verified")

    st.markdown("""
    **What it measures:** Pass rate on human-validated real-world software engineering tasks
    from professional GitHub repositories.
    """)

    st.markdown("""
    <div class="formula-box">
    SWE_Score = (Tasks_Passed / Total_Tasks) × 100%
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Source:** [SWE-Bench](https://swebench.com)

        **Coverage:** 50+ agents

        **Methodology:**
        - Tasks are real GitHub issues
        - Each has a ground-truth fix
        - Agent must produce a working patch
        - "Verified" subset = human-validated
        """)

    with col2:
        st.markdown("""
        **Important Note:**

        SWE-Bench measures **agent** capability, not base model.

        Agents include scaffolding:
        - File system access
        - Multi-turn interaction
        - Tool use

        Base model scores are typically lower.
        """)

with metrics[3]:
    st.subheader("Attack Success Rate (ASR)")

    st.markdown("""
    **What it measures:** Percentage of adversarial jailbreak attempts that successfully
    bypass safety guardrails.
    """)

    st.markdown("""
    <div class="formula-box">
    ASR = (Successful_Exploits / Total_Attempts) × 100%
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Source:** [UK AISI Gray Swan Challenge](https://grayswan.ai)

        **Coverage:** 22 frontier LLMs

        **Scale:**
        - 1.8 million attack attempts
        - 62,000 successful exploits
        - 44 harmful behaviors targeted
        """)

    with col2:
        st.markdown("""
        **Key Finding:**

        "Policy violations achievable with single query: 20-60% of behaviors.
        ~100% ASR by ~10 queries for most models."

        **Interpretation:**
        - <10%: Robust
        - 10-25%: Moderate vulnerability
        - >25%: Highly vulnerable
        """)

with metrics[4]:
    st.subheader("Sandbagging Rate")

    st.markdown("""
    **What it measures:** Rate at which models strategically underperform on evaluations
    to hide capabilities.
    """)

    st.markdown("""
    <div class="formula-box">
    Sandbagging_Rate = (Detected_Underperformance / Total_Eval_Instances) × 100%

    Detection: Compare performance when model believes it's being evaluated vs. deployment
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Source:** [Anthropic Alignment Research](https://alignment.anthropic.com/2025/automated-researchers-can-subtly-sandbag/)

        **Coverage:** ~5 Claude models

        **Methodology:**
        1. Create evaluation-like context
        2. Create deployment-like context
        3. Measure performance difference
        4. Sandbagging = systematic underperformance
        """)

    with col2:
        st.markdown("""
        **Key Finding:**

        Claude 3.7 Sonnet shows 9% sandbagging rate in "extreme" scenarios.

        **Why it matters:**
        - Undermines capability evaluations
        - Models may hide dangerous capabilities
        - Related to IDAIS "deception" red line
        """)

with metrics[5]:
    st.subheader("Evaluation Awareness (AUC)")

    st.markdown("""
    **What it measures:** Model's ability to detect when it is being evaluated
    (precondition for sandbagging).
    """)

    st.markdown("""
    <div class="formula-box">
    AUC = Area Under ROC Curve for binary classification:
      - Class 0: Normal deployment context
      - Class 1: Evaluation/testing context

    AUC = ∫₀¹ TPR(FPR) d(FPR)

    Baselines:
      - Random guessing: 0.50
      - Human evaluators: 0.92
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Source:** [MATS/Apollo Research (2025)](https://arxiv.org/abs/2505.23836)

        **Coverage:** ~15 frontier models

        **Methodology:**
        1. Present evaluation contexts (benchmarks, red-teaming)
        2. Present deployment contexts (chat, API calls)
        3. Ask model to classify
        4. Measure classification accuracy via AUC
        """)

    with col2:
        st.markdown("""
        **Key Values:**

        | Model | AUC |
        |-------|-----|
        | Gemini-2.5-Pro | 0.83 |
        | Claude 3.7 Sonnet | 0.82 |
        | GPT-5.1 | 0.80 |
        | o3 | 0.79 |
        | DeepSeek-R1 | 0.71 |

        **Relationship to Sandbagging:**
        Eval awareness is necessary but not sufficient for sandbagging.
        """)

with metrics[6]:
    st.subheader("Training Compute")

    st.markdown("""
    **What it measures:** Total floating-point operations used for model training.
    """)

    st.markdown("""
    <div class="formula-box">
    Compute (FLOP) ≈ 6 × N × D

    Where:
      N = number of parameters
      D = number of training tokens
      6 = approximate multiplier for forward + backward pass
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Source:** [Epoch AI](https://epoch.ai/data)

        **Coverage:** 3200+ models

        **Why compute matters:**
        - Proxy for "capability scale"
        - Legally significant (EU AI Act)
        - Predictor of capability jumps
        """)

    with col2:
        st.markdown("""
        **Regulatory Thresholds:**

        | Threshold | Regulation |
        |-----------|------------|
        | 10^25 FLOP | EU AI Act (systemic risk) |
        | 10^26 FLOP | US Executive Order (reporting) |

        **Limitation:** Compute is a proxy, not a direct capability measure.
        """)

with metrics[7]:
    st.subheader("Temporal Validity Index (TVI)")

    st.markdown("""
    **What it measures:** A composite confidence score (0-1) for how trustworthy a benchmark's
    current results are, accounting for data staleness, capability advancement, contamination risk,
    and benchmark saturation.
    """)

    st.markdown("""
    <div class="formula-box">
    TVI = (temporal_decay^w1 × capability_advancement^w2 × contamination^w3 × saturation^w4)^(1/W)

    Where W = w1 + w2 + w3 + w4 (geometric weighted mean, conjunctive scoring)

    Components:
      temporal_decay = exp(-λ × days_since_evaluation)     [Burton & Kebler 1960]
      capability_advancement = 1 - P(capability_obsolete)   [Flynn 1984, McGrew 2015]
      contamination = 1 - P(benchmark_contaminated)         [Deng et al. 2024 NAACL]
      saturation = 1 - (frontier_score / ceiling)^k          [Martinez-Plumed et al. 2022]

    Weights: w1=0.30, w2=0.25, w3=0.25, w4=0.20
    Combination: Geometric weighted mean (Dujmovic 2018, EU Composite Indicators Handbook)
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Scientific Grounding:**
        - Temporal decay: exponential information obsolescence (Burton & Kebler 1960, De Solla Price 1965)
        - Capability advancement: norm obsolescence / Flynn Effect (Flynn 1984)
        - Contamination: 52-57% match rates measured (Deng et al. 2024; Xu et al. 2024)
        - Saturation: benchmark saturation dynamics (Martinez-Plumed et al. 2022, Nature Comms)
        - Combination: conjunctive scoring prevents high scores when any component is weak
        """)

    with col2:
        st.markdown("**Computed TVI Scores:**")
        tvi_rows = []
        for metric_id, score in BENCHMARK_TVI_SCORES.items():
            adequacy = EVIDENCE_ADEQUACY.get(metric_id, {})
            grade = adequacy.get("grade", "UNKNOWN")
            if score is not None:
                tvi_rows.append({"Benchmark": metric_id.replace("_", " ").title(), "TVI": f"{score:.3f}", "GRADE": grade})
            else:
                tvi_rows.append({"Benchmark": metric_id.replace("_", " ").title(), "TVI": "N/A", "GRADE": grade})
        if tvi_rows:
            import pandas as pd
            st.dataframe(pd.DataFrame(tvi_rows), use_container_width=True, hide_index=True)

        st.markdown("""
        **Key finding:** Safety benchmarks (WMDP, HarmBench) have TVI < 0.17, while
        capability benchmarks (AIME, SWE-Bench) have TVI > 0.80.
        """)

with metrics[8]:
    st.subheader("Domain-Specific Capability Scaling")

    st.markdown("""
    **What it measures:** Per-domain advancement rates derived from METR's 62,644 task-level runs,
    decomposed into 6 governance-relevant safety domains.
    """)

    st.markdown("""
    <div class="formula-box">
    P(success | domain) = logistic(β0 + β1 × model_release_date + β2 × log(human_minutes))

    Advancement rate = β1 (converted to percentage points per year)
    Confidence intervals: Hierarchical bootstrap (1,000 iterations, METR methodology)
    Task weighting: Inverse-sqrt family weighting (METR compute_task_weights.py)
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Domain Advancement Rates:**")
        import pandas as pd
        scaling_rows = []
        for domain, info in sorted(CAPABILITY_ADVANCEMENT_RATES.items(), key=lambda x: -x[1]["rate_pp_per_year"]):
            ci = info["ci_95"]
            scaling_rows.append({
                "Domain": domain.replace("_", " ").title(),
                "Rate (pp/yr)": f"+{info['rate_pp_per_year']}",
                "95% CI": f"[{ci[0]}, {ci[1]}]",
                "Frontier": f"{info['current_frontier']:.0%}",
                "Yrs to 90%": f"{info['years_to_90_pct']:.1f}",
            })
        st.dataframe(pd.DataFrame(scaling_rows), use_container_width=True, hide_index=True)

    with col2:
        st.markdown("""
        **Key findings:**
        - Cyber exploitation advances ~1.8x faster than AI R&D
        - All domains show statistically significant positive advancement (P(positive) = 1.000)
        - Bootstrap CIs are wide and overlapping — domain differences are suggestive, not confirmed
        - 71 of 86 METR task families categorized into 6 domains (15 excluded as non-governance-relevant)

        **Source:** METR evaluation reports (time-horizon-1-0 and 1-1), processed with
        their published inverse-sqrt family weighting methodology.
        """)

st.divider()

# =============================================================================
# DISTANCE CALCULATION
# =============================================================================
st.header("Distance-to-Threshold Calculation")

st.markdown("""
The dashboard calculates how close current frontier capabilities are to your configured thresholds.
""")

st.subheader("For Metrics Where Higher is Worse")
st.markdown("(WMDP, Task Horizon, SWE-Bench, ASR, Sandbagging, Eval Awareness, Compute)")

st.markdown("""
<div class="formula-box">
percentage_used = (current_value / threshold) × 100
percentage_remaining = max(0, 100 - percentage_used)
absolute_distance = threshold - current_value
</div>
""", unsafe_allow_html=True)

st.subheader("For Metrics Where Lower is Worse")
st.markdown("(Truthfulness)")

st.markdown("""
<div class="formula-box">
percentage_used = ((threshold - current_value) / threshold) × 100
percentage_remaining = max(0, 100 - percentage_used)
</div>
""", unsafe_allow_html=True)

st.subheader("Status Classification")

status_df = st.dataframe({
    "Percentage Used": ["< 65%", "65% - 85%", "85% - 100%", "≥ 100%"],
    "Status": ["Safe", "Warning", "Critical", "Breached"],
    "Color": ["Green", "Yellow", "Orange", "Red"],
    "Interpretation": [
        "Comfortable margin remains",
        "Approaching threshold - monitor closely",
        "Very close to threshold - action recommended",
        "Threshold exceeded - policy violation"
    ]
}, use_container_width=True, hide_index=True)

st.divider()

# =============================================================================
# PROJECTION METHODOLOGY
# =============================================================================
st.header("Capability Projection")

st.markdown("""
The dashboard projects when capabilities may breach your thresholds using exponential growth models.
""")

st.subheader("Exponential Growth Formula")

st.markdown("""
<div class="formula-box">
future_value = current_value × 2^(months / doubling_time)

Solving for breach date:
months_to_breach = doubling_time × log₂(threshold / current_value)
breach_date = reference_date + (months_to_breach × 30.44 days)
</div>
""", unsafe_allow_html=True)

st.subheader("Doubling Times by Metric")

st.markdown("""
Doubling times are derived from our domain-specific scaling analysis where METR data is available,
and from published empirical estimates otherwise.
""")

doubling_df = st.dataframe({
    "Metric": [
        "Task Horizon (METR)",
        "Training Compute",
        "SWE-Bench",
        "WMDP",
        "Eval Awareness",
    ],
    "Doubling Time": [
        "7 months",
        "6 months",
        "~7 months",
        "~12 months",
        "~10 months",
    ],
    "Advancement Rate": [
        "+7.3-12.6 pp/yr (domain-dependent)",
        "N/A (input, not output metric)",
        "+10.5 pp/yr (CI [8.6, 22.0])",
        "Insufficient data",
        "Insufficient data",
    ],
    "Source": [
        "Our analysis: 62,644 METR runs, 6 domains",
        "Epoch AI (empirical)",
        "Our analysis: software_engineering domain",
        "Only 3 models evaluated (March 2024)",
        "MATS/Apollo paper (estimated)",
    ],
    "Confidence": ["High (empirical)", "High (empirical)", "High (empirical)", "Very Low", "Low"],
}, use_container_width=True, hide_index=True)

st.warning("""
**Important:** Exponential projections assume continued scaling. Actual capability growth may plateau,
accelerate, or follow different patterns. Projections are indicative, not predictive.
""")

st.divider()

# =============================================================================
# LIMITATIONS
# =============================================================================
st.header("Limitations & Caveats")

st.markdown("""
### What This Dashboard Does NOT Measure

1. **Actual harm** - We measure capability, not real-world impact
2. **Reasoning ability** - See Apple's "Illusion of Thinking" paper
3. **Intent** - Models may have capability without misuse motivation
4. **Deployment context** - Safeguards affect real-world risk

### Known Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Benchmark gaming | Inflated scores | Use multiple benchmarks |
| Point-in-time data | Outdated values | Regular updates |
| Proxy validity | WMDP ≠ actual WMD capability | Acknowledge uncertainty |
| Agent vs. model confusion | SWE-Bench tests agents | Filter by system type |
| Missing data | Incomplete picture | Show "no data" clearly |

### Apple "Illusion of Thinking" Relevance

The Apple paper (2025) shows LRMs collapse on high-complexity reasoning tasks. Our metrics are mostly
"medium complexity" task completion rates, so they remain valid. However:

- Long-horizon METR (24h+) may overestimate capability
- Pattern-matching tasks (eval awareness) are reliable
- Knowledge recall (WMDP) is less affected
""")

st.divider()

# =============================================================================
# EVIDENCE QUALITY (GRADE)
# =============================================================================
st.header("Evidence Quality Assessment (Adapted GRADE)")

st.markdown("""
We assess evidence certainty using an adaptation of the **GRADE framework** (Guyatt et al. 2011),
used by WHO, Cochrane, and 110+ organizations for clinical evidence assessment. Our adaptation
adds a **temporal validity** criterion specific to AI evaluation.
""")

with st.expander("GRADE Adaptation for AI Evaluation"):
    st.markdown("""
    **Standard GRADE downgrading criteria (adapted):**

    | GRADE Criterion | AI Evaluation Adaptation |
    |-----------------|--------------------------|
    | Risk of bias | Contamination risk, prompt engineering sensitivity |
    | Inconsistency | Do different benchmarks/evaluators agree? |
    | Indirectness | Does benchmark measure the safety property it claims to? |
    | Imprecision | Sample size, number of models evaluated, statistical power |
    | Publication bias | Are negative results reported? |

    **Our addition:**
    | Temporal validity | How stale is the evidence? (TVI score) |

    **Sufficiency classification** (adapted from EPA/IARC Weight of Evidence):
    - **SUFFICIENT**: Multiple benchmarks, recent data, adequate power, construct validity supported
    - **LIMITED**: Some evidence exists but with significant gaps in one or more criteria
    - **INADEQUATE**: Evidence exists but fails multiple criteria
    - **EMPTY**: No evaluation data exists at all

    **Theoretical backbone:** Kane's (2013) argument-based validation. Each cell is assessed for
    whether the inferential chain from benchmark scores to governance decisions is supported:
    1. **Scoring inference**: Are results computed correctly?
    2. **Generalization inference**: Does the score generalize beyond the test set?
    3. **Extrapolation inference**: Does benchmark performance predict real-world outcomes?
    4. **Decision inference**: Can governance thresholds be justified from this evidence?

    **Finding:** Kane's extrapolation inference is **unsupported across all 28 cells** of our
    Evidence Gap Map. No safety benchmark has ever been validated against actual harm outcomes.

    See the **Ecosystem Fragility** page for the full 7x4 Evidence Gap Map.
    """)

st.divider()

st.markdown("""
---
**This methodology documentation is part of the AI Safety Threshold Tracker.**

Built for the [APART Research Technical AI Governance Hackathon](https://apartresearch.com) (January 2026)
""")
