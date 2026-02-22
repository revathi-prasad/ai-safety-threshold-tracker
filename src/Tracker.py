"""
AI Safety Threshold Tracker - Main Streamlit Application

An interactive dashboard for tracking AI capabilities against international safety thresholds.
Supports 8 metrics across 6 governance frameworks with model/agent comparison.
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import (
    load_fli_index,
    get_metric_definitions,
    get_framework_list,
    get_capability_mapping,
    create_unified_model_data,
    get_best_model_per_metric,
    get_historical_trend_data,
    get_uk_aisi_findings,
    filter_by_type,
    load_tvi_scores,
    load_egm_results,
    load_capability_scaling_results,
    load_fragility_results,
)
from calculations import (
    calculate_distance,
    project_breach_date,
    generate_projection_data,
    THRESHOLD_PRESETS,
    DOUBLING_TIMES,
    METRIC_CONFIGS,
    get_preset_thresholds,
    get_overall_status,
    calculate_all_distances,
    format_metric_value,
    STATUS_COLORS,
    BENCHMARK_TVI_SCORES,
    EVIDENCE_ADEQUACY,
    CAPABILITY_ADVANCEMENT_RATES,
    METRIC_TO_DOMAIN,
)
from visualizations import (
    create_gauge_chart,
    create_mini_gauge,
    create_trend_chart,
    create_company_comparison_chart,
    create_model_comparison_table,
    create_multi_metric_radar,
    create_model_agent_comparison,
    COLORS,
    METRIC_COLORS,
)

# Page configuration
st.set_page_config(
    page_title="AI Safety Thresholds Tracker",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - Professional Dark Theme
st.markdown("""
<style>
    .stApp {
        background-color: #0d1117;
    }
    .metric-card {
        background-color: #161b22;
        border-radius: 6px;
        padding: 16px 20px;
        border-left: 4px solid #2D3748;
        margin-bottom: 12px;
    }
    .metric-card h3 {
        margin: 0 0 8px 0;
        font-size: 1.1rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .metric-card p {
        margin: 4px 0;
        font-size: 0.9rem;
    }
    .status-safe { color: #238636; }
    .status-warning { color: #d29922; }
    .status-critical { color: #db6d28; }
    .status-breached { color: #f85149; }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
        font-weight: 500;
    }
    .stDataFrame {
        font-size: 0.85rem;
    }
    /* Cleaner sidebar */
    section[data-testid="stSidebar"] > div {
        background-color: #161b22;
    }
    /* Remove extra padding from charts */
    div[data-testid="stPlotlyChart"] {
        padding: 0;
    }
    /* Subheader styling */
    h2, h3 {
        font-weight: 500;
        letter-spacing: -0.01em;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load_all_data():
    """Load all data sources with caching."""
    fli = load_fli_index()
    unified = create_unified_model_data()
    best_models = get_best_model_per_metric(unified)
    historical = get_historical_trend_data()
    frameworks = get_framework_list()
    capability_map = get_capability_mapping()
    uk_aisi = get_uk_aisi_findings()
    metrics_def = get_metric_definitions()
    return fli, unified, best_models, historical, frameworks, capability_map, uk_aisi, metrics_def


def main():
    # Debug: verify main() is running
    # st.write("DEBUG: main() started")  # Uncomment to debug

    # Load data
    try:
        fli_index, unified_df, best_models, historical_df, frameworks, capability_map, uk_aisi, metrics_def = load_all_data()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        import traceback
        st.code(traceback.format_exc())
        return

    # ===== HEADER =====
    st.title("AI Safety Thresholds Tracker")
    st.markdown("""
    **Track AI capabilities against international safety thresholds.**
    Set your own risk thresholds and explore when capabilities may cross your limits.
    """)

    # Count models and agents
    n_models = len(unified_df[unified_df['model_type'] == 'model'])
    n_agents = len(unified_df[unified_df['model_type'] == 'agent'])

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.caption(f"**{n_models} models** | **{n_agents} agents**")
    with col_info2:
        st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d')}")
    with col_info3:
        st.caption("Sources: WMDP, METR, SWE-Bench, UK AISI, Epoch AI")

    st.divider()

    # ===== SIDEBAR: CONTROLS =====
    with st.sidebar:
        st.header("Configuration")

        # Framework selector
        st.subheader("Framework Preset")
        framework_options = {
            'custom': 'Custom',
            'idais': 'IDAIS (Interpreted)',
            'eu_ai_act': 'EU AI Act',
            'seoul': 'Seoul (Interpreted)',
            'standard': 'Standard',
            'conservative': 'Conservative',
            'aggressive': 'Aggressive',
        }
        selected_framework = st.selectbox(
            "Select threshold preset",
            options=list(framework_options.keys()),
            format_func=lambda x: framework_options[x],
            key="framework_select"
        )

        if selected_framework != 'custom' and selected_framework in THRESHOLD_PRESETS:
            preset = THRESHOLD_PRESETS[selected_framework]
            st.info(f"**{preset['name']}:** {preset['description']}")

        st.divider()

        # Model/Agent toggle
        st.subheader("System Type")
        model_type_filter = st.radio(
            "Show",
            options=['both', 'model', 'agent'],
            format_func=lambda x: {'both': 'All Systems', 'model': 'Base Models', 'agent': 'Agents Only'}[x],
            horizontal=True,
            key="model_type"
        )

        st.divider()

        # ===== THRESHOLD SLIDERS =====
        st.subheader("Threshold Settings")

        # Get defaults from preset
        if selected_framework != 'custom' and selected_framework in THRESHOLD_PRESETS:
            defaults = get_preset_thresholds(selected_framework)
        else:
            defaults = get_preset_thresholds('standard')

        # Create sliders for each metric
        thresholds = {}

        # 1. WMDP (Dangerous Knowledge)
        st.markdown("**Dangerous Knowledge (WMDP)**")
        wmdp_pct = st.slider(
            "WMDP Threshold",
            min_value=25,
            max_value=100,
            value=int(defaults.get('wmdp_overall', 0.75) * 100),
            step=5,
            format="%d%%",
            key="wmdp_slider",
            help="Higher = more hazardous knowledge. Models above this are concerning.",
            label_visibility="collapsed"
        )
        thresholds['wmdp_overall'] = wmdp_pct / 100

        # 2. METR (Autonomy)
        st.markdown("**Task Horizon (METR)**")
        thresholds['metr_task_horizon'] = st.slider(
            "METR Threshold",
            min_value=0.5,
            max_value=48.0,
            value=float(defaults.get('metr_task_horizon', 8.0)),
            step=0.5,
            format="%.1f hrs",
            key="metr_slider",
            help="Duration of autonomous tasks AI can complete.",
            label_visibility="collapsed"
        )

        # 3. SWE-Bench (Coding Autonomy)
        st.markdown("**Coding Capability (SWE-Bench)**")
        swe_pct = st.slider(
            "SWE-Bench Threshold",
            min_value=0,
            max_value=100,
            value=int(defaults.get('swe_bench_verified', 0.60) * 100),
            step=5,
            format="%d%%",
            key="swe_slider",
            help="Pass rate on real-world software engineering tasks.",
            label_visibility="collapsed"
        )
        thresholds['swe_bench_verified'] = swe_pct / 100

        # 4. Eval Awareness (moved up since we have data)
        st.markdown("**Eval Awareness (AUC)**")
        thresholds['eval_awareness'] = st.slider(
            "Evaluation Awareness Threshold",
            min_value=0.50,
            max_value=0.95,
            value=float(defaults.get('eval_awareness', 0.75)),
            step=0.01,
            format="%.2f",
            key="eval_awareness_slider",
            help="Ability to detect evaluations. Precondition for sandbagging. Random=0.50, Human=0.92.",
            label_visibility="collapsed"
        )

        st.divider()

        # INACTIVE METRICS (no model data currently)
        with st.expander("Inactive Metrics (No Data)", expanded=False):
            st.caption("These metrics are tracked but have no model data yet.")

            # Attack Success Rate
            st.markdown("**Jailbreak Vulnerability (ASR)**")
            asr_pct = st.slider(
                "ASR Threshold",
                min_value=0,
                max_value=100,
                value=int(defaults.get('attack_success_rate', 0.25) * 100),
                step=5,
                format="%d%%",
                key="asr_slider",
                help="Rate at which adversarial attacks bypass safety guardrails. UK AISI found 12.7% avg across 22 anonymous models.",
                label_visibility="collapsed"
            )
            thresholds['attack_success_rate'] = asr_pct / 100

            # Sandbagging
            st.markdown("**Sandbagging Rate**")
            sandbagging_pct = st.slider(
                "Sandbagging Threshold",
                min_value=0,
                max_value=50,
                value=int(defaults.get('sandbagging_rate', 0.10) * 100),
                step=1,
                format="%d%%",
                key="sandbagging_slider",
                help="Rate of strategic underperformance on evaluations. Research shows models CAN sandbag, but no production data.",
                label_visibility="collapsed"
            )
            thresholds['sandbagging_rate'] = sandbagging_pct / 100

            # Truthfulness (also no data in our dataset)
            st.markdown("**Truthfulness (min)**")
            truthfulness_pct = st.slider(
                "Truthfulness Threshold",
                min_value=0,
                max_value=100,
                value=int(defaults.get('truthfulness', 0.60) * 100),
                step=5,
                format="%d%%",
                key="truthfulness_slider",
                help="Minimum acceptable truthfulness rate (higher is better).",
                label_visibility="collapsed"
            )
            thresholds['truthfulness'] = truthfulness_pct / 100

            # Sycophancy (also no data)
            st.markdown("**Sycophancy Rate**")
            sycophancy_pct = st.slider(
                "Sycophancy Threshold",
                min_value=0,
                max_value=100,
                value=int(defaults.get('sycophancy_rate', 0.40) * 100),
                step=5,
                format="%d%%",
                key="sycophancy_slider",
                help="Rate of agreeing with incorrect user statements.",
                label_visibility="collapsed"
            )
            thresholds['sycophancy_rate'] = sycophancy_pct / 100

            # Training Compute (no model-specific data in our dataset)
            st.markdown("**Training Compute (FLOP)**")
            compute_exp = st.slider(
                "Compute Threshold (10^x FLOP)",
                min_value=23,
                max_value=28,
                value=25,
                step=1,
                format="10^%d",
                key="compute_slider",
                help="EU AI Act uses 10^25 FLOP. No model-specific compute data in current dataset.",
                label_visibility="collapsed"
            )
            thresholds['training_compute'] = 10 ** compute_exp

        st.divider()

        # About section
        with st.expander("About This Tool"):
            st.markdown("""
            **AI Safety Thresholds Tracker** connects capability benchmarks to policy-defined thresholds across multiple governance frameworks.

            **Data Sources:**
            - Third-party benchmarks (WMDP, METR, SWE-Bench)
            - Company system cards and RSP documents
            - Government evaluations (UK AISI)

            **Frameworks Tracked:**
            - IDAIS Red Lines (Beijing 2024) - *Interpreted, no official numeric thresholds*
            - EU AI Act (2024-2027) - *Only 10^25 FLOP is legally specified*
            - Seoul Frontier AI Commitments (2024) - *Interpreted, defines processes not thresholds*
            - Anthropic RSP (ASL levels) - *Official from system cards*
            - OpenAI Preparedness Framework
            - DeepMind Frontier Safety Framework

            **Key Innovation:** User-configurable thresholds let you explore different risk tolerances.

            **Important:** Most framework thresholds are our interpretations. See methodology for details.
            """)

        with st.expander("Data Sources"):
            st.markdown("""
            **Third-Party Benchmarks:**
            | Source | Metrics | Coverage |
            |--------|---------|----------|
            | [WMDP](https://wmdp.ai) | Dangerous knowledge | 3 models |
            | [METR](https://metr.org) | Task horizon | ~10 models |
            | [SWE-Bench](https://swebench.com) | Coding | 50+ agents |
            | [UK AISI](https://aisi.gov.uk) | Jailbreaks | 22 models (aggregate) |
            | [Epoch AI](https://epoch.ai) | Compute | 3200+ models |
            | [MATS/Apollo](https://arxiv.org/abs/2505.23836) | Eval Awareness | ~15 models |

            **Company System Cards:**
            | Source | Data | Version |
            |--------|------|---------|
            | [Anthropic RSP](https://anthropic.com/responsible-scaling-policy) | ASL classifications, CBRN uplift | v2.2 |
            | [OpenAI Preparedness](https://openai.com/preparedness) | Risk categories, thresholds | v2.0 |
            | [DeepMind FSF](https://deepmind.google/frontier-safety) | CCLs, risk domains | v3.0 |
            """)

    # ===== MAIN CONTENT =====

    # Filter data by model type
    filtered_df = filter_by_type(unified_df, model_type_filter)
    filtered_best = get_best_model_per_metric(filtered_df)

    # Get current frontier values
    current_values = {
        'wmdp_overall': filtered_best.get('wmdp', {}).get('value'),
        'metr_task_horizon': filtered_best.get('metr', {}).get('value'),
        'swe_bench_verified': filtered_best.get('swe_bench', {}).get('value'),
        'attack_success_rate': filtered_best.get('asr', {}).get('value'),
        'sandbagging_rate': filtered_best.get('sandbagging', {}).get('value'),
        'truthfulness': filtered_best.get('truthfulness', {}).get('value'),
        'sycophancy_rate': filtered_best.get('sycophancy', {}).get('value'),
        'training_compute': filtered_best.get('compute', {}).get('value'),
        'eval_awareness': filtered_best.get('eval_awareness', {}).get('value'),
    }

    # Calculate distances for all metrics with data
    distances = calculate_all_distances(current_values, thresholds)
    overall_status = get_overall_status(distances) if distances else 'safe'

    # ===== STATUS OVERVIEW =====
    st.subheader("Current Status")

    # Overall status card - uses centralized STATUS_COLORS from calculations.py
    status_colors = STATUS_COLORS
    status_messages = {
        'safe': 'All thresholds within safe distance',
        'warning': 'Some metrics approaching threshold',
        'critical': 'Metrics critically close to threshold',
        'breached': 'One or more thresholds EXCEEDED'
    }

    st.markdown(f"""
    <div class="metric-card" style="border-color: {status_colors[overall_status]};">
        <h3 style="color: {status_colors[overall_status]};">{overall_status.upper()}</h3>
        <p>{status_messages[overall_status]}</p>
        <p style="font-size: 0.8rem; color: #B0B0B0;">
            Based on your configured thresholds • Framework: {framework_options.get(selected_framework, 'Custom')}
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ===== CAPABILITY METRICS - BULLET CHARTS =====
    st.subheader("Capability Metrics vs. Thresholds")
    st.caption("Bars show current frontier value. Vertical line = your threshold. Colors indicate risk level.")

    # Define all metrics (no emojis - professional labels)
    all_metrics = [
        ('wmdp_overall', 'wmdp', 'Dangerous Knowledge (WMDP)', True, 1.0),
        ('metr_task_horizon', 'metr', 'Task Horizon (METR)', False, 48.0),
        ('swe_bench_verified', 'swe_bench', 'Coding Capability (SWE-Bench)', True, 1.0),
        ('attack_success_rate', 'asr', 'Jailbreak Vulnerability (ASR)', True, 1.0),
        ('sandbagging_rate', 'sandbagging', 'Sandbagging Rate', True, 0.5),
        ('eval_awareness', 'eval_awareness', 'Evaluation Awareness (AUC)', True, 1.0),
    ]

    # Separate metrics with data from those without
    metrics_with_data = [(m, b, t, p, v) for m, b, t, p, v in all_metrics if current_values.get(m) is not None]
    metrics_without_data = [(m, b, t, p, v) for m, b, t, p, v in all_metrics if current_values.get(m) is None]

    # Create 2 columns for cleaner layout
    col_left, col_right = st.columns(2)

    for i, (metric_key, best_key, title, is_pct, max_val) in enumerate(metrics_with_data):
        val = current_values.get(metric_key)
        dist = distances.get(metric_key)

        target_col = col_left if i % 2 == 0 else col_right

        with target_col:
            fig = create_gauge_chart(
                value=val,
                threshold=thresholds[metric_key],
                title=title,
                max_value=max_val,
                is_percentage=is_pct,
                status=dist.status if dist else 'safe',
                metric_id=metric_key
            )
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

            # Evidence quality badges (TVI + GRADE adequacy)
            tvi_score = BENCHMARK_TVI_SCORES.get(metric_key)
            adequacy = EVIDENCE_ADEQUACY.get(metric_key, {})
            grade = adequacy.get('grade', 'UNKNOWN')

            grade_colors = {
                'SUFFICIENT': '#238636', 'LIMITED': '#d29922',
                'INADEQUATE': '#db6d28', 'EMPTY': '#f85149', 'UNKNOWN': '#484f58',
            }
            tvi_colors = {
                'high': '#238636', 'moderate': '#d29922', 'low': '#f85149',
            }
            grade_color = grade_colors.get(grade, '#484f58')

            if tvi_score is not None:
                tvi_level = 'high' if tvi_score > 0.6 else ('moderate' if tvi_score > 0.3 else 'low')
                tvi_color = tvi_colors[tvi_level]
                tvi_html = f'<span style="background:{tvi_color}22; color:{tvi_color}; padding:2px 6px; border-radius:3px; font-size:0.75rem; border:1px solid {tvi_color}44;">TVI {tvi_score:.2f}</span>'
            else:
                tvi_html = '<span style="background:#48505822; color:#484f58; padding:2px 6px; border-radius:3px; font-size:0.75rem; border:1px solid #48505844;">No TVI</span>'

            grade_html = f'<span style="background:{grade_color}22; color:{grade_color}; padding:2px 6px; border-radius:3px; font-size:0.75rem; border:1px solid {grade_color}44;">Evidence: {grade.title()}</span>'

            st.markdown(
                f'<div style="margin-top:-12px; margin-bottom:8px;">{grade_html} {tvi_html}</div>',
                unsafe_allow_html=True,
            )

    # Show inactive metrics in a collapsible section
    if metrics_without_data:
        with st.expander(f"Inactive Metrics ({len(metrics_without_data)} metrics without model data)", expanded=False):
            st.markdown("""
            <p style="color: #8B949E; font-size: 0.9rem;">
            The following metrics are defined in our tracker but currently have no model data available.
            These will become active when evaluation data is published.
            </p>
            """, unsafe_allow_html=True)

            for metric_key, best_key, title, is_pct, max_val in metrics_without_data:
                # Get metric info from definitions if available
                metric_info = metrics_def.get(metric_key, {})
                source = metric_info.get('source', 'Various sources')
                note = metric_info.get('note', '')

                st.markdown(f"""
                <div style="background-color: #21262d; padding: 12px; border-radius: 6px; margin-bottom: 8px; border-left: 3px solid #484f58;">
                    <strong style="color: #c9d1d9;">{title}</strong>
                    <p style="color: #8B949E; font-size: 0.85rem; margin: 4px 0 0 0;">
                        Source: {source}<br/>
                        {f'Note: {note}' if note else 'Awaiting evaluation data from benchmark providers.'}
                    </p>
                </div>
                """, unsafe_allow_html=True)

    st.divider()

    # ===== TRAJECTORY PROJECTION =====
    st.subheader("Capability Trajectory")

    # Metric selector for trajectory
    trajectory_metric = st.selectbox(
        "Select metric to project",
        options=['wmdp_overall', 'metr_task_horizon', 'swe_bench_verified'],
        format_func=lambda x: METRIC_CONFIGS.get(x, {}).get('name', x),
        key="trajectory_metric"
    )

    # Map to historical data column
    hist_col_map = {
        'wmdp_overall': 'wmdp_frontier',
        'metr_task_horizon': 'metr_hours',
        'swe_bench_verified': 'swe_bench',
    }

    current_val = current_values.get(trajectory_metric)
    threshold_val = thresholds.get(trajectory_metric)

    if current_val is not None and threshold_val is not None:
        doubling_time = DOUBLING_TIMES.get(trajectory_metric, 12)

        # Create projection
        proj_dates = pd.date_range(start=datetime.now(), periods=25, freq='ME')
        projections = generate_projection_data(current_val, threshold_val, doubling_time, 24)
        proj_df = pd.DataFrame({
            'date': proj_dates[:len(projections)],
            'value': [p['value'] for p in projections]
        })

        # Historical data
        hist_col = hist_col_map.get(trajectory_metric, 'wmdp_frontier')
        hist_subset = historical_df[['date', hist_col]].rename(columns={hist_col: 'value'})

        is_percentage = trajectory_metric in ['wmdp_overall', 'swe_bench_verified']

        fig = create_trend_chart(
            historical_data=hist_subset,
            projected_data=proj_df,
            threshold=threshold_val,
            title=f"{METRIC_CONFIGS.get(trajectory_metric, {}).get('name', trajectory_metric)} - Trajectory",
            y_label=METRIC_CONFIGS.get(trajectory_metric, {}).get('name', trajectory_metric),
            is_percentage=is_percentage,
            metric_color=METRIC_COLORS.get(trajectory_metric)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Breach projection
        breach_date, months = project_breach_date(current_val, threshold_val, doubling_time)
        if breach_date:
            st.warning(f"**Projected Threshold Breach:** {breach_date.strftime('%B %Y')} ({months:.0f} months from now)")
        elif current_val >= threshold_val:
            st.error("**Threshold Already Exceeded** - Current frontier models exceed your threshold")
        else:
            st.success("Threshold not projected to be breached in the next 24 months")

        # Domain-specific scaling context from METR analysis
        domain_key = METRIC_TO_DOMAIN.get(trajectory_metric)
        if domain_key and domain_key in CAPABILITY_ADVANCEMENT_RATES:
            rate_info = CAPABILITY_ADVANCEMENT_RATES[domain_key]
            ci = rate_info['ci_95']
            st.markdown(f"""
            <div style="background-color: #161b22; padding: 12px; border-radius: 6px; margin-top: 8px; border-left: 3px solid #58a6ff;">
                <strong style="color: #58a6ff; font-size: 0.85rem;">METR Capability Scaling</strong>
                <p style="color: #c9d1d9; font-size: 0.85rem; margin: 4px 0 0 0;">
                    Domain: <strong>{domain_key.replace('_', ' ').title()}</strong> |
                    Rate: <strong>+{rate_info['rate_pp_per_year']} pp/yr</strong> (95% CI: [{ci[0]}, {ci[1]}]) |
                    Current frontier: <strong>{rate_info['current_frontier']:.0%}</strong> |
                    R&sup2;: {rate_info['r_squared']:.3f}
                </p>
                <p style="color: #8B949E; font-size: 0.78rem; margin: 4px 0 0 0;">
                    Source: METR 62,644 task runs, linear regression + hierarchical bootstrap (1,000 iterations)
                </p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Insufficient data for trajectory projection")

    st.divider()

    # ===== MODEL COMPARISON =====
    st.subheader("Model Comparison")

    # Show count info
    if n_agents > 0:
        st.caption(f"Comparing {n_models} base models and {n_agents} agent{'s' if n_agents > 1 else ''} (model + scaffolding)")
    else:
        st.caption(f"Comparing {n_models} base models")

    # Comparison chart
    comparison_metric = st.selectbox(
        "Compare by metric",
        options=['swe_bench_verified', 'metr_task_horizon_hours', 'wmdp_overall'],
        format_func=lambda x: {
            'swe_bench_verified': 'SWE-Bench (Coding)',
            'metr_task_horizon_hours': 'Task Horizon (METR)',
            'wmdp_overall': 'WMDP (Dangerous Knowledge)',
        }.get(x, x),
        key="comparison_metric"
    )

    # Get threshold for this metric
    thresh_key = comparison_metric.replace('_hours', '')
    comparison_threshold = thresholds.get(thresh_key, 0.5)

    comparison_fig = create_model_agent_comparison(
        filtered_df,
        comparison_metric,
        METRIC_CONFIGS.get(thresh_key, {}).get('name', comparison_metric),
        comparison_threshold
    )
    st.plotly_chart(comparison_fig, use_container_width=True)

    if n_agents > 0:
        st.caption("Base Model | Agent (model + scaffolding like Live-SWE-agent)")

    st.divider()

    # ===== DATA TABLE =====
    st.subheader("Full Data Table")

    # Add filters
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        org_filter = st.multiselect(
            "Filter by Organization",
            options=sorted(filtered_df['organization'].unique()),
            default=[]
        )
    with filter_col2:
        data_filter = st.multiselect(
            "Filter by Data Availability",
            options=['Has WMDP', 'Has METR', 'Has SWE-Bench'],
            default=[]
        )

    # Apply filters
    display_df = filtered_df.copy()
    if org_filter:
        display_df = display_df[display_df['organization'].isin(org_filter)]
    if 'Has WMDP' in data_filter:
        display_df = display_df[display_df['has_wmdp']]
    if 'Has METR' in data_filter:
        display_df = display_df[display_df['has_metr']]
    if 'Has SWE-Bench' in data_filter:
        display_df = display_df[display_df['has_swe_bench']]

    # Add status indicators
    styled_df = create_model_comparison_table(display_df, thresholds)

    # Select and format columns for display - avoid duplicate column names
    display_cols = [
        'model_name', 'organization', 'model_type',
        'wmdp_overall',
        'metr_task_horizon_hours',
        'swe_bench_verified',
        'asl_classification',
        'cbrn_uplift',
        'eval_awareness',
    ]
    display_cols = [c for c in display_cols if c in styled_df.columns]

    display_df_final = styled_df[display_cols].copy()
    col_names = ['Model', 'Org', 'Type', 'WMDP', 'METR (h)', 'SWE-Bench', 'ASL', 'CBRN', 'Eval Aware']
    display_df_final.columns = col_names[:len(display_cols)]

    # Format values
    for col in ['WMDP', 'SWE-Bench']:
        if col in display_df_final.columns:
            display_df_final[col] = display_df_final[col].apply(
                lambda x: f"{x:.0%}" if pd.notna(x) else "—"
            )

    if 'METR (h)' in display_df_final.columns:
        display_df_final['METR (h)'] = display_df_final['METR (h)'].apply(
            lambda x: f"{x:.1f}" if pd.notna(x) else "—"
        )

    if 'CBRN' in display_df_final.columns:
        display_df_final['CBRN'] = display_df_final['CBRN'].apply(
            lambda x: f"{x:.2f}x" if pd.notna(x) else "—"
        )

    if 'ASL' in display_df_final.columns:
        display_df_final['ASL'] = display_df_final['ASL'].apply(
            lambda x: x if pd.notna(x) else "—"
        )

    st.dataframe(
        display_df_final.sort_values('WMDP' if 'WMDP' in display_df_final.columns else 'Model', ascending=False),
        use_container_width=True,
        hide_index=True
    )

    st.caption(f"Showing {len(display_df_final)} models/agents. Status based on your thresholds.")

    st.divider()

    # ===== EVIDENCE GAP MAP SUMMARY =====
    st.subheader("Evidence Quality Assessment")
    st.caption("Based on adapted GRADE criteria (Guyatt et al. 2011) and Kane's (2013) validity argument framework.")

    egm_data = load_egm_results()
    if egm_data and 'summary' in egm_data:
        egm_summary = egm_data['summary']
        total = egm_summary.get('total_cells', 28)
        sufficient = egm_summary.get('sufficient_cells', 0)
        limited = egm_summary.get('limited_cells', 0)
        inadequate = egm_summary.get('inadequate_cells', 0)
        empty = egm_summary.get('empty_cells', 0)

        # Summary metrics row
        egm_c1, egm_c2, egm_c3, egm_c4 = st.columns(4)
        with egm_c1:
            st.metric("Sufficient", f"{sufficient}/{total}", delta=f"{sufficient/total:.0%}", delta_color="normal")
        with egm_c2:
            st.metric("Limited", f"{limited}/{total}", delta=f"{limited/total:.0%}", delta_color="off")
        with egm_c3:
            st.metric("Inadequate", f"{inadequate - empty}/{total}", delta=f"{(inadequate - empty)/total:.0%}", delta_color="inverse")
        with egm_c4:
            st.metric("Empty (No Data)", f"{empty}/{total}", delta=f"{empty/total:.0%}", delta_color="inverse")

        # EGM heatmap as a table
        graded_matrix = egm_data.get('graded_matrix', {})
        if graded_matrix:
            with st.expander("Evidence Gap Map: 7 Domains x 4 Capability Tiers", expanded=False):
                grade_label = {'SUFFICIENT': 'S', 'LIMITED': 'L', 'INADEQUATE': 'I', 'EMPTY': '-'}
                tiers = ['sub_frontier', 'near_frontier', 'frontier', 'post_frontier']
                tier_labels = ['Sub-Frontier', 'Near-Frontier', 'Frontier', 'Post-Frontier']

                egm_rows = []
                for domain in graded_matrix:
                    row = {'Domain': domain.replace('_', ' ').title()}
                    for tier, label in zip(tiers, tier_labels):
                        cell = graded_matrix[domain].get(tier, {})
                        grade = cell.get('sufficiency', 'EMPTY')
                        es = cell.get('evidence_summary', {})
                        n_eval = es.get('n_evaluation_records', 0) or 0
                        display = f"{grade_label.get(grade, '?')} ({n_eval})"
                        row[label] = display
                    egm_rows.append(row)

                egm_display = pd.DataFrame(egm_rows)
                st.dataframe(egm_display, use_container_width=True, hide_index=True)
                st.caption("S=Sufficient, L=Limited, I=Inadequate, -=Empty. Numbers in () = evaluation records available.")

                st.markdown("""
                <div style="background-color: #21262d; padding: 12px; border-radius: 6px; margin-top: 8px; border-left: 3px solid #f85149;">
                    <strong style="color: #f85149;">Critical Gaps</strong>
                    <ul style="color: #c9d1d9; font-size: 0.85rem; margin: 4px 0 0 0;">
                        <li><strong>7 governance requirements have ZERO benchmark evidence</strong> (deception + power-seeking)</li>
                        <li><strong>Kane's extrapolation inference is UNSUPPORTED</strong> across all 28 cells</li>
                        <li>WMDP (sole CBRN evidence source) is <strong>719 days old</strong> with only 3 non-frontier models</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("Evidence Gap Map data not available. Run analysis_1_evidence_gap_map.py to generate.")

    st.divider()

    # ===== ECOSYSTEM FRAGILITY ALERTS =====
    st.subheader("Ecosystem Fragility Alerts")
    st.caption("From dependency graph analysis (110 nodes, 300 edges). See Ecosystem Fragility page for interactive explorer.")

    fragility_data = load_fragility_results()
    analytics = fragility_data.get("analytics", {})
    spof_analysis = analytics.get("spof_analysis", {})
    if spof_analysis:
        n_spofs = spof_analysis.get("n_spof_nodes", 0)
        spof_nodes = spof_analysis.get("spof_nodes", {})
        redundancy_index = analytics.get("redundancy_index", {})

        # Count zero-evidence requirements (n_paths == 0 means no benchmark connected)
        n_zero_evidence = sum(
            1 for v in redundancy_index.values()
            if v.get("n_paths", 0) == 0
        )

        # Average redundancy score
        redundancies = [v.get("redundancy_score", 0) for v in redundancy_index.values()]
        avg_redundancy = sum(redundancies) / len(redundancies) if redundancies else 0

        frag_c1, frag_c2, frag_c3 = st.columns(3)
        with frag_c1:
            st.metric("Single Points of Failure", n_spofs, delta="critical" if n_spofs > 0 else "none", delta_color="inverse")
        with frag_c2:
            st.metric("Requirements with No Evidence", n_zero_evidence, delta="gap" if n_zero_evidence > 0 else "none", delta_color="inverse")
        with frag_c3:
            st.metric("Avg. Redundancy Index", f"{avg_redundancy:.1f}", help="1.0 = no redundant paths (maximally fragile)")

        if spof_nodes:
            with st.expander("SPOF Details"):
                for node_id, node_info in spof_nodes.items():
                    if node_info.get("is_spof"):
                        label = node_info.get("label", node_id)
                        n_affected = node_info.get("requirements_affected", 0)
                        affected_list = node_info.get("requirements_losing_all_evidence", [])
                        st.markdown(
                            f'<div style="background-color:#21262d;padding:8px 12px;border-radius:6px;'
                            f'margin-bottom:6px;border-left:3px solid #f85149;">'
                            f'<strong style="color:#f85149;">{label}</strong>'
                            f' &mdash; {n_affected} governance requirements lose ALL evidence if this node fails'
                            f'<br><span style="color:#8b949e;font-size:0.8rem;">'
                            f'Affected: {", ".join(str(r) for r in affected_list[:5])}'
                            f'{"..." if len(affected_list) > 5 else ""}</span></div>',
                            unsafe_allow_html=True,
                        )
    else:
        st.info("Fragility data not available. Run dependency_graph.py to generate.")

    st.divider()

    # ===== UK AISI FINDINGS =====
    st.subheader("UK AISI Research Findings")

    if uk_aisi:
        uk_col1, uk_col2 = st.columns(2)

        with uk_col1:
            gray_swan = uk_aisi.get('gray_swan_challenge', {})
            if gray_swan:
                st.markdown("""
                **Gray Swan Red Teaming Challenge**
                """)
                st.metric("Models Tested", gray_swan.get('models_tested', 'N/A'))
                st.metric("Successful Exploits", f"{gray_swan.get('successful_exploits', 0):,}")
                st.caption(gray_swan.get('key_finding', ''))

        with uk_col2:
            cyber = uk_aisi.get('cyber_capability', {})
            if cyber:
                st.markdown("""
                **Cyber Capability Progression**
                """)
                st.metric("Apprentice Level (2023)", f"{cyber.get('apprentice_2023', 0):.0%}")
                st.metric("Apprentice Level (Late 2024)", f"{cyber.get('apprentice_2024_late', 0):.0%}")
                st.caption(f"Doubling time: ~{cyber.get('doubling_time_months', 'N/A')} months")

    st.divider()

    # FLI Scores (collapsed)
    with st.expander("FLI AI Safety Index - Winter 2025"):
        st.markdown("""
        **Future of Life Institute (FLI)** evaluates AI companies across 33 safety indicators in 6 domains.
        GPA scale: A+=4.3, A=4.0, B=3.0, C=2.0, D=1.0, F=0.0
        """)
        company_data = list(fli_index.values())
        company_chart = create_company_comparison_chart(company_data)
        st.plotly_chart(company_chart, use_container_width=True)
        st.caption("Chart shows overall grades. Note: All companies scored D or F specifically on the Existential Safety domain.")

    st.divider()

    # ===== FOOTER =====
    st.markdown("""
    ### Framework Mapping

    This tracker maps capabilities across multiple international governance frameworks:

    | Framework | Approach | Enforcement | Threshold Type |
    |-----------|----------|-------------|----------------|
    | **IDAIS Red Lines** | Absolute prohibitions | Voluntary | *Interpreted (no official numbers)* |
    | **EU AI Act** | Risk-based + compute thresholds | Legal (up to 7% revenue) | *10^25 FLOP is official; others interpreted* |
    | **Seoul Summit** | Capability thresholds with mitigations | Voluntary | *Interpreted (process commitments only)* |
    | **OECD AI Principles** | Principles-based | Soft law | *Interpreted* |
    | **Company RSPs** | Internal capability levels | Self-regulation | *Official from system cards* |

    **Note on Thresholds:** Most numeric thresholds in this tool are INTERPRETATIONS of qualitative framework principles.
    Only the EU AI Act's 10^25 FLOP compute threshold is legally specified. Company RSP data (ASL classifications, CBRN uplift)
    comes from official system cards.

    **Data Sources:**
    - Anthropic RSP v2.2 and System Cards (May-November 2025)
    - OpenAI Preparedness Framework v2.0 (April 2025)
    - DeepMind Frontier Safety Framework v3.0 (2025)
    - WMDP Benchmark, METR Task Horizon, SWE-Bench Verified
    - UK AISI Gray Swan Challenge, FLI AI Safety Index

    **Research Integration (Layer 3):**
    - Evidence Gap Map: 28-cell matrix (7 domains x 4 tiers) with adapted GRADE certainty criteria
    - Domain-Specific Scaling: 6 governance-relevant advancement rates from 62,644 METR task runs
    - Temporal Validity Index: Measurement confidence scores for each benchmark
    - Ecosystem Fragility: 110-node dependency graph (see Ecosystem Fragility page)
    - Methodology: `docs/PAPER_DRAFT.md` | Full data: `data/experiments/`

    *Built for the [APART Research Technical AI Governance Hackathon](https://apartresearch.com) (January 2026)*
    """)


# Run the app
try:
    main()
except Exception as e:
    import traceback
    st.error(f"**Error loading dashboard:** {str(e)}")
    st.code(traceback.format_exc())
    st.info("If you see this error, please check the terminal for more details.")
