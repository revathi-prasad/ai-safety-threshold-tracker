"""
Methodology - Mathematical definitions and calculation explanations.
"""

import streamlit as st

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
    "Compute"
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

doubling_df = st.dataframe({
    "Metric": ["Task Horizon (METR)", "Training Compute", "SWE-Bench", "WMDP", "Eval Awareness"],
    "Doubling Time": ["7 months", "6 months", "~8 months", "~12 months", "~10 months"],
    "Source": [
        "METR/Epoch research (empirical)",
        "Epoch AI (empirical)",
        "Leaderboard analysis (estimated)",
        "Limited data (estimated)",
        "MATS/Apollo paper (estimated)"
    ],
    "Confidence": ["High", "High", "Medium", "Low", "Low"]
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

st.markdown("""
---
**This methodology documentation is part of the AI Safety Threshold Tracker.**

Built for the [APART Research Technical AI Governance Hackathon](https://apartresearch.com) (January 2026)
""")
