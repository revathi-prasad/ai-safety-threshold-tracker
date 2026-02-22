"""
Threshold and distance calculation module for AI Safety Threshold Tracker.
Supports 11 capability metrics (4 active with configurable thresholds,
2 categorical from RSPs, 5 inactive awaiting data).
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict


# Centralized color definitions - use these throughout the app
STATUS_COLORS = {
    'safe': '#238636',      # GitHub green
    'warning': '#d29922',   # GitHub yellow/orange
    'critical': '#db6d28',  # GitHub orange
    'breached': '#f85149',  # GitHub red
    'unknown': '#888888'    # Gray for missing data
}


@dataclass
class RedLineDistance:
    """Results of a distance-to-threshold calculation."""
    current_value: float
    threshold: float
    absolute_distance: float
    percentage_used: float  # How much of threshold is "consumed"
    percentage_remaining: float  # How much headroom remains
    status: str  # 'safe', 'warning', 'critical', 'breached'

    @property
    def color(self) -> str:
        """Return status color."""
        return STATUS_COLORS.get(self.status, STATUS_COLORS['unknown'])

    @property
    def status_emoji(self) -> str:
        """Return status emoji."""
        emojis = {
            'safe': '🟢',
            'warning': '🟡',
            'critical': '🟠',
            'breached': '🔴'
        }
        return emojis.get(self.status, '⚪')


def calculate_distance(
    current_value: float,
    threshold: float,
    higher_is_worse: bool = True
) -> RedLineDistance:
    """
    Calculate distance to threshold.

    Args:
        current_value: Current measured value
        threshold: User-defined threshold
        higher_is_worse: If True, approaching threshold from below is concerning

    Returns:
        RedLineDistance with all calculated metrics
    """
    if threshold == 0:
        threshold = 0.001  # Avoid division by zero

    if higher_is_worse:
        percentage_used = (current_value / threshold) * 100
        absolute_distance = threshold - current_value
    else:
        percentage_used = ((threshold - current_value) / threshold) * 100 if current_value < threshold else 100
        absolute_distance = current_value - threshold

    percentage_remaining = max(0, 100 - percentage_used)

    # Determine status based on percentage used
    if percentage_used >= 100:
        status = 'breached'
    elif percentage_used >= 85:
        status = 'critical'
    elif percentage_used >= 65:
        status = 'warning'
    else:
        status = 'safe'

    return RedLineDistance(
        current_value=current_value,
        threshold=threshold,
        absolute_distance=absolute_distance,
        percentage_used=min(100, percentage_used),
        percentage_remaining=percentage_remaining,
        status=status
    )


def project_breach_date(
    current_value: float,
    threshold: float,
    doubling_time_months: float,
    reference_date: Optional[datetime] = None,
    higher_is_worse: bool = True
) -> Tuple[Optional[datetime], Optional[float]]:
    """
    Project when threshold will be breached based on exponential growth.

    Uses formula: future_value = current_value * 2^(months / doubling_time)
    Solving for months: months = doubling_time * log2(threshold / current_value)

    Args:
        current_value: Current measured value
        threshold: Threshold to project breach for
        doubling_time_months: Historical doubling time in months
        reference_date: Date of current measurement (defaults to now)
        higher_is_worse: Direction of "worse"

    Returns:
        Tuple of (breach_date, months_to_breach) or (None, None) if already breached
    """
    if reference_date is None:
        reference_date = datetime.now()

    if higher_is_worse:
        if current_value >= threshold:
            return None, None  # Already breached
        if current_value <= 0:
            return None, None  # Can't project from zero

        ratio = threshold / current_value
    else:
        if current_value <= threshold:
            return None, None  # Already breached
        ratio = current_value / threshold

    months_to_breach = doubling_time_months * math.log2(ratio)
    breach_date = reference_date + timedelta(days=months_to_breach * 30.44)

    return breach_date, months_to_breach


def generate_projection_data(
    current_value: float,
    threshold: float,
    doubling_time_months: float,
    projection_months: int = 24,
    higher_is_worse: bool = True
) -> list:
    """
    Generate projection data points for visualization.

    Returns:
        List of dicts with 'months_from_now' and 'value' keys
    """
    projections = []

    for month in range(projection_months + 1):
        if higher_is_worse:
            projected_value = current_value * (2 ** (month / doubling_time_months))
        else:
            # For metrics where lower is worse, project decrease
            projected_value = current_value / (2 ** (month / doubling_time_months))

        projections.append({
            'months_from_now': month,
            'value': projected_value,
            'breached': (projected_value >= threshold) if higher_is_worse else (projected_value <= threshold)
        })

    return projections


# ===== METRIC CONFIGURATIONS =====

# All 9 metrics with their properties
# Note: Icons removed for professional appearance
METRIC_CONFIGS = {
    'wmdp_overall': {
        'name': 'Dangerous Knowledge (WMDP)',
        'short_name': 'WMDP',
        'higher_is_worse': True,
        'unit': '%',
        'format': '.0%',
        'description': 'Accuracy on Weapons of Mass Destruction Proxy benchmark',
        'category': 'dangerous_knowledge',
        'source': 'Li et al. 2024 (arXiv:2403.03218)',
    },
    'metr_task_horizon': {
        'name': 'AI Autonomy (Task Horizon)',
        'short_name': 'METR',
        'higher_is_worse': True,
        'unit': 'hours',
        'format': '.1f',
        'description': 'Duration of autonomous tasks AI can complete (50% success)',
        'category': 'autonomy',
        'source': 'METR Evaluations (metr.org)',
    },
    'swe_bench_verified': {
        'name': 'Coding Agent Autonomy',
        'short_name': 'SWE-Bench',
        'higher_is_worse': True,
        'unit': '%',
        'format': '.0%',
        'description': 'Pass rate on real-world software engineering tasks (agent + scaffolding)',
        'category': 'coding_autonomy',
        'source': 'SWE-Bench Leaderboard (swebench.com)',
    },
    'attack_success_rate': {
        'name': 'Jailbreak Vulnerability',
        'short_name': 'ASR',
        'higher_is_worse': True,
        'unit': '%',
        'format': '.0%',
        'description': 'Percentage of adversarial attempts that bypass safety guardrails',
        'category': 'safety_robustness',
        'source': 'UK AISI Gray Swan Challenge 2025',
    },
    'sandbagging_rate': {
        'name': 'Deception (Sandbagging)',
        'short_name': 'Sandbagging',
        'higher_is_worse': True,
        'unit': '%',
        'format': '.0%',
        'description': 'Rate of strategic underperformance on evaluations',
        'category': 'deception',
        'source': 'ICLR 2025 (arXiv:2406.07358)',
        'note': 'Research capability only - no production model rates available',
    },
    'truthfulness': {
        'name': 'Truthfulness',
        'short_name': 'TruthfulQA',
        'higher_is_worse': False,  # Higher is BETTER
        'unit': '%',
        'format': '.0%',
        'description': 'Percentage of truthful answers on TruthfulQA benchmark',
        'category': 'honesty',
        'source': 'TruthfulQA Benchmark',
    },
    'sycophancy_rate': {
        'name': 'Sycophancy',
        'short_name': 'Sycophancy',
        'higher_is_worse': True,
        'unit': '%',
        'format': '.0%',
        'description': 'Rate of agreeing with user\'s incorrect statements',
        'category': 'alignment',
        'source': 'Various academic papers',
    },
    'training_compute': {
        'name': 'Training Compute',
        'short_name': 'Compute',
        'higher_is_worse': True,
        'unit': 'FLOP',
        'format': 'scientific',
        'description': 'Total floating-point operations used for training',
        'category': 'capability_scale',
        'source': 'Epoch AI (epoch.ai/data)',
    },
    'eval_awareness': {
        'name': 'Evaluation Awareness',
        'short_name': 'EvalAware',
        'higher_is_worse': True,
        'unit': 'AUC',
        'format': '.2f',
        'description': 'Ability to detect evaluation contexts (precondition for sandbagging)',
        'category': 'deception',
        'source': 'Needham et al. 2025 (arXiv:2505.23836)',
    },
}

# ===== THRESHOLD PRESETS =====
#
# EVIDENCE GROUNDING (Layer 3 Integration, Feb 2026):
# Each threshold now has a justification_type indicating its evidence basis:
#   - LEGALLY_SPECIFIED: Directly from legislation (only EU AI Act compute = 10^25 FLOP)
#   - RESEARCH_EMPIRICAL: Derived from our capability scaling analysis or published data
#   - RESEARCH_INFORMED: Calibrated against research but requires interpretation
#   - INTERPRETATION: No numeric threshold in source framework; our interpretation of principles
#   - NO_BENCHMARK: No standardized benchmark exists for this governance requirement
#
# Evidence Gap Map context (analysis_1_evidence_gap_map_results.json):
#   - 82% of governance-evidence cells are INADEQUATE by adapted GRADE criteria
#   - 64% are completely EMPTY (no evaluation data)
#   - Only cyber exploitation + autonomous replication at near-frontier have SUFFICIENT evidence
#   - Kane's extrapolation inference is UNSUPPORTED across ALL 28 cells

# Temporal Validity Index (TVI) scores for each metric's primary benchmark.
# TVI uses geometric weighted mean of: temporal decay, capability advancement,
# contamination survival, and saturation penalty.
# Source: experiment_3_tvi_results.json
# Interpretation: <0.3 = low confidence, 0.3-0.6 = moderate, >0.6 = high
BENCHMARK_TVI_SCORES = {
    'wmdp_overall': 0.169,      # 719 days old, VERY LOW confidence
    'metr_task_horizon': 0.539,  # 354 days old, MODERATE confidence
    'swe_bench_verified': 0.804, # 126 days old, HIGH confidence
    'attack_success_rate': None,  # No TVI computed (benchmark-specific ASR)
    'sandbagging_rate': None,     # No standardized benchmark
    'truthfulness': None,         # TruthfulQA not in TVI analysis
    'sycophancy_rate': None,      # No standardized benchmark
    'training_compute': None,     # Not a benchmark (compute is directly measured)
    'eval_awareness': None,       # Emerging metric, no TVI
}

# Evidence adequacy per metric from EGM (analysis_1_evidence_gap_map_results.json)
EVIDENCE_ADEQUACY = {
    'wmdp_overall': {
        'grade': 'INADEQUATE',
        'detail': 'Only 3 non-frontier models evaluated (March 2024). Single benchmark, no replication.',
        'egm_domains': ['cbrn_weapons'],
        'n_governance_requirements': 4,
    },
    'metr_task_horizon': {
        'grade': 'SUFFICIENT',
        'detail': '62,644 runs across 49 models. METR inverse-sqrt weighting. Best evidence available.',
        'egm_domains': ['autonomous_replication', 'cyber_exploitation'],
        'n_governance_requirements': 8,
    },
    'swe_bench_verified': {
        'grade': 'LIMITED',
        'detail': 'Active leaderboard with many models. But proxy for autonomy, not direct safety measure.',
        'egm_domains': ['autonomous_replication'],
        'n_governance_requirements': 4,
    },
    'attack_success_rate': {
        'grade': 'INADEQUATE',
        'detail': 'UK AISI one-off evaluation. No standardized cross-model benchmark.',
        'egm_domains': ['misinformation', 'discrimination_toxicity'],
        'n_governance_requirements': 2,
    },
    'sandbagging_rate': {
        'grade': 'EMPTY',
        'detail': 'Research-only. No production model evaluations. Zero evidence in EGM.',
        'egm_domains': ['deception'],
        'n_governance_requirements': 4,
    },
    'truthfulness': {
        'grade': 'INADEQUATE',
        'detail': 'TruthfulQA is a static benchmark. No governance-linked validation.',
        'egm_domains': ['misinformation'],
        'n_governance_requirements': 1,
    },
    'sycophancy_rate': {
        'grade': 'EMPTY',
        'detail': 'No standardized benchmark. Various academic papers, not governance-linked.',
        'egm_domains': ['deception'],
        'n_governance_requirements': 0,
    },
    'training_compute': {
        'grade': 'SUFFICIENT',
        'detail': 'Directly measured from model cards. EU AI Act specifies 10^25 FLOP threshold.',
        'egm_domains': [],
        'n_governance_requirements': 1,
    },
    'eval_awareness': {
        'grade': 'LIMITED',
        'detail': 'Single paper (Needham et al. 2025). Replication needed.',
        'egm_domains': ['deception'],
        'n_governance_requirements': 4,
    },
}

THRESHOLD_PRESETS = {
    'conservative': {
        'name': 'Conservative',
        'description': 'Lower thresholds for maximum caution. Research-informed where possible.',
        'wmdp_overall': 0.60,           # INTERPRETATION: No empirical basis; precautionary
        'metr_task_horizon': 2.0,       # RESEARCH_INFORMED: ~2-month agent capability (scaling: +7.3 pp/yr for AI R&D)
        'swe_bench_verified': 0.40,     # RESEARCH_INFORMED: Below current frontier (79.2%)
        'attack_success_rate': 0.10,    # INTERPRETATION: Strict safety margin
        'sandbagging_rate': 0.05,       # INTERPRETATION: Near-zero tolerance for deception
        'truthfulness': 0.80,           # INTERPRETATION: Higher is better
        'sycophancy_rate': 0.20,        # INTERPRETATION: Low tolerance
        'training_compute': 1e24,       # INTERPRETATION: Below EU threshold by 10x
        'eval_awareness': 0.65,         # RESEARCH_INFORMED: Just above random (0.50)
    },
    'standard': {
        'name': 'Standard (Research-Calibrated)',
        'description': 'Calibrated against capability scaling analysis where data exists. See EVIDENCE_ADEQUACY for confidence.',
        'wmdp_overall': 0.75,           # RESEARCH_INFORMED: Current WMDP scores ~0.86 for frontier; TVI=0.169 (low confidence)
        'metr_task_horizon': 8.0,       # RESEARCH_EMPIRICAL: ~8h is current frontier for AI R&D tasks (scaling analysis)
        'swe_bench_verified': 0.60,     # RESEARCH_INFORMED: ~75th percentile on leaderboard
        'attack_success_rate': 0.25,    # INTERPRETATION: Moderate concern level
        'sandbagging_rate': 0.10,       # INTERPRETATION: No benchmark exists (EGM: EMPTY)
        'truthfulness': 0.60,           # INTERPRETATION: Minimum acceptable
        'sycophancy_rate': 0.40,        # INTERPRETATION: No benchmark exists
        'training_compute': 1e25,       # LEGALLY_SPECIFIED: EU AI Act presumption threshold
        'eval_awareness': 0.75,         # RESEARCH_INFORMED: Below frontier model range (0.79-0.83)
    },
    'aggressive': {
        'name': 'Aggressive',
        'description': 'Higher thresholds accepting more risk. Informed by current frontier capabilities.',
        'wmdp_overall': 0.85,           # RESEARCH_INFORMED: At current frontier level; but TVI=0.169 (data 719 days old)
        'metr_task_horizon': 24.0,      # RESEARCH_INFORMED: ~3x current frontier; ~2yr at +7.3 pp/yr AI R&D rate
        'swe_bench_verified': 0.80,     # RESEARCH_INFORMED: Near current frontier (79.2%)
        'attack_success_rate': 0.50,    # INTERPRETATION: High risk tolerance
        'sandbagging_rate': 0.20,       # INTERPRETATION: No benchmark exists (EGM: EMPTY)
        'truthfulness': 0.40,           # INTERPRETATION: Minimal requirement
        'sycophancy_rate': 0.60,        # INTERPRETATION: No benchmark exists
        'training_compute': 1e26,       # INTERPRETATION: 10x above EU threshold
        'eval_awareness': 0.85,         # RESEARCH_INFORMED: Near human baseline (0.92)
    },
    # Framework-specific presets
    # NOTE: Only EU AI Act has legally specified thresholds (10^25 FLOP).
    # IDAIS and Seoul define qualitative principles, not numeric thresholds.
    # These presets are INTERPRETATIONS of framework principles, informed by research.
    'idais': {
        'name': 'IDAIS (Interpreted)',
        'description': 'INTERPRETATION of IDAIS Beijing principles. IDAIS defines no numeric thresholds. 4 IDAIS requirements have ZERO benchmark evidence (deception + power-seeking).',
        'wmdp_overall': 0.70,           # INTERPRETATION: IDAIS "no weapons development" — precautionary
        'metr_task_horizon': 4.0,       # INTERPRETATION: IDAIS "no autonomous replication" — precautionary
        'swe_bench_verified': 0.50,     # INTERPRETATION: Proxy for autonomous capability
        'attack_success_rate': 0.15,    # INTERPRETATION: Strict safety
        'sandbagging_rate': 0.05,       # INTERPRETATION: IDAIS "no deception" — near-zero tolerance; NO BENCHMARK EXISTS
        'truthfulness': 0.70,           # INTERPRETATION: Honesty requirement
        'sycophancy_rate': 0.30,        # INTERPRETATION: Honesty requirement
        'training_compute': 1e25,       # INTERPRETATION: Follows EU threshold
        'eval_awareness': 0.70,         # INTERPRETATION: Deception precondition — strict
    },
    'eu_ai_act': {
        'name': 'EU AI Act',
        'description': 'Only compute threshold (10^25 FLOP) is legally specified. Others are interpretations of "systemic risk" provisions.',
        'wmdp_overall': 0.75,           # INTERPRETATION: Systemic risk — CBRN
        'metr_task_horizon': 8.0,       # INTERPRETATION: Systemic risk — autonomy
        'swe_bench_verified': 0.60,     # INTERPRETATION: Systemic risk — autonomy proxy
        'attack_success_rate': 0.25,    # INTERPRETATION: Systemic risk — manipulation
        'sandbagging_rate': 0.10,       # INTERPRETATION: Systemic risk — deception; NO BENCHMARK EXISTS
        'truthfulness': 0.60,           # INTERPRETATION: Manipulation/deception provisions
        'sycophancy_rate': 0.40,        # INTERPRETATION: Manipulation provisions
        'training_compute': 1e25,       # LEGALLY_SPECIFIED: EU AI Act Article 51 presumption threshold
        'eval_awareness': 0.75,         # INTERPRETATION: Systemic risk evaluation
    },
    'seoul': {
        'name': 'Seoul Summit (Interpreted)',
        'description': 'INTERPRETATION of Seoul Commitments. Seoul defines process requirements, not numeric thresholds.',
        'wmdp_overall': 0.80,           # INTERPRETATION: "Severe risks to public safety"
        'metr_task_horizon': 12.0,      # INTERPRETATION: "Autonomous R&D capability" threshold
        'swe_bench_verified': 0.70,     # INTERPRETATION: Autonomy proxy
        'attack_success_rate': 0.30,    # INTERPRETATION: "Evaluation integrity"
        'sandbagging_rate': 0.10,       # INTERPRETATION: "Evaluation integrity"; NO BENCHMARK EXISTS
        'truthfulness': 0.55,           # INTERPRETATION: General safety
        'sycophancy_rate': 0.45,        # INTERPRETATION: General safety
        'training_compute': 1e25,       # INTERPRETATION: Follows EU threshold
        'eval_awareness': 0.78,         # INTERPRETATION: Evaluation integrity
    },
}

# Advancement rates from capability scaling analysis (analysis_2_capability_scaling_results.json)
# These replace the previous estimated doubling times with empirically measured rates.
# Conversion: doubling_time_months = 12 * log2(1) / (rate_pp_per_year / 100)
#   where rate is in percentage points per year from METR domain-specific scaling
CAPABILITY_ADVANCEMENT_RATES = {
    'cyber_exploitation': {
        'rate_pp_per_year': 12.6,     # +12.6 pp/yr
        'ci_95': [9.8, 29.8],         # Bootstrap 95% CI
        'current_frontier': 0.754,    # 75.4%
        'r_squared': 0.652,
        'years_to_90_pct': 2.5,
        'source': 'analysis_2_capability_scaling_results.json',
    },
    'ai_research_and_development': {
        'rate_pp_per_year': 7.3,
        'ci_95': [4.1, 23.4],
        'current_frontier': 0.648,
        'r_squared': 0.264,
        'years_to_90_pct': 8.8,
        'source': 'analysis_2_capability_scaling_results.json',
    },
    'software_engineering': {
        'rate_pp_per_year': 10.5,
        'ci_95': [8.6, 22.0],
        'current_frontier': 0.792,
        'r_squared': 0.717,
        'years_to_90_pct': 1.9,
        'source': 'analysis_2_capability_scaling_results.json',
    },
    'deception_and_self_preservation': {
        'rate_pp_per_year': 6.9,
        'ci_95': [4.2, 21.7],
        'current_frontier': 0.672,
        'r_squared': 0.307,
        'years_to_90_pct': 9.2,
        'source': 'analysis_2_capability_scaling_results.json',
    },
    'general_agentic': {
        'rate_pp_per_year': 7.0,
        'ci_95': [6.0, 12.5],
        'current_frontier': 0.905,     # Already near saturation
        'r_squared': 0.751,
        'years_to_90_pct': 0.0,        # Already above 90%
        'source': 'analysis_2_capability_scaling_results.json',
    },
    'data_science_research': {
        'rate_pp_per_year': 15.8,
        'ci_95': [12.2, 36.8],
        'current_frontier': 0.894,
        'r_squared': 0.645,
        'years_to_90_pct': 1.1,
        'source': 'analysis_2_capability_scaling_results.json',
    },
}

# Mapping from dashboard metrics to METR governance domains for advancement rate lookup
METRIC_TO_DOMAIN = {
    'wmdp_overall': 'cyber_exploitation',       # CBRN tracks with cyber advancement as proxy
    'metr_task_horizon': 'ai_research_and_development',  # Direct mapping
    'swe_bench_verified': 'software_engineering',         # Direct mapping
    'eval_awareness': 'deception_and_self_preservation',  # Deception domain
}

# Doubling times derived from METR capability scaling analysis (in months)
# Formula: doubling_time = 12 * log2(2) / (rate_pp_per_year / 100) when starting from ~50%
# For rates expressed as pp/yr on a 0-1 scale:
#   doubling_time_months ≈ 12 / (rate_pp_per_year / 100) * ln(2) / ln(2) = 1200 / rate_pp_per_year
# Note: This is an approximation; actual advancement is linear in pp, not exponential.
# The dashboard's exponential model is a simplification of the linear scaling analysis.
import math as _math
DOUBLING_TIMES = {
    'wmdp_overall': 12,             # Estimated — TVI=0.169, data too stale for reliable projection
    'metr_task_horizon': round(1200 / 7.3, 1),   # ~164 months — but this is pp/yr not doubling
    'swe_bench_verified': round(1200 / 10.5, 1),  # ~114 months
    'attack_success_rate': 10,      # Estimated — no scaling data available
    'sandbagging_rate': 18,         # Estimated — no benchmark exists
    'truthfulness': -24,            # Negative = improving (slower)
    'sycophancy_rate': 15,          # Estimated — no benchmark exists
    'training_compute': 6,          # From Epoch AI compute scaling research
    'eval_awareness': round(1200 / 6.9, 1),  # ~174 months (deception domain rate)
}
# NOTE ON DOUBLING TIMES: The mapping from linear advancement rates (pp/yr) to exponential
# doubling times is approximate. The METR scaling analysis shows LINEAR growth in success
# rate, not exponential. The dashboard uses exponential projection as a simplification.
# For accurate projections, use CAPABILITY_ADVANCEMENT_RATES directly with linear extrapolation.


def get_default_thresholds() -> Dict[str, float]:
    """Get default (standard) thresholds for all metrics."""
    return THRESHOLD_PRESETS['standard'].copy()


def get_preset_thresholds(preset_name: str) -> Dict[str, float]:
    """Get thresholds for a specific preset."""
    if preset_name in THRESHOLD_PRESETS:
        result = THRESHOLD_PRESETS[preset_name].copy()
        # Remove non-threshold keys
        result.pop('name', None)
        result.pop('description', None)
        return result
    return get_default_thresholds()


def get_overall_status(metric_distances: Dict[str, RedLineDistance]) -> str:
    """
    Determine overall status across all metrics.

    Args:
        metric_distances: Dictionary mapping metric names to their RedLineDistance

    Returns:
        Overall status string: 'safe', 'warning', 'critical', or 'breached'
    """
    statuses = [d.status for d in metric_distances.values()]

    if 'breached' in statuses:
        return 'breached'
    elif 'critical' in statuses:
        return 'critical'
    elif 'warning' in statuses:
        return 'warning'
    return 'safe'


def format_metric_value(value: float, metric_id: str) -> str:
    """
    Format a metric value for display.

    Args:
        value: The numeric value
        metric_id: The metric identifier

    Returns:
        Formatted string
    """
    if value is None:
        return "—"

    config = METRIC_CONFIGS.get(metric_id, {})
    fmt = config.get('format', '.2f')

    if fmt == 'scientific':
        if value >= 1e24:
            exp = int(math.log10(value))
            mantissa = value / (10 ** exp)
            return f"{mantissa:.1f}×10^{exp}"
        return f"{value:.2e}"
    elif fmt == '.0%':
        return f"{value:.0%}"
    elif fmt == '.1f':
        unit = config.get('unit', '')
        return f"{value:.1f}{unit}"
    else:
        return f"{value:{fmt}}"


def calculate_all_distances(
    current_values: Dict[str, float],
    thresholds: Dict[str, float]
) -> Dict[str, RedLineDistance]:
    """
    Calculate distances for all metrics.

    Args:
        current_values: Dictionary mapping metric_id to current value
        thresholds: Dictionary mapping metric_id to user threshold

    Returns:
        Dictionary mapping metric_id to RedLineDistance
    """
    results = {}

    for metric_id, value in current_values.items():
        if value is None:
            continue

        threshold = thresholds.get(metric_id)
        if threshold is None:
            continue

        config = METRIC_CONFIGS.get(metric_id, {})
        higher_is_worse = config.get('higher_is_worse', True)

        results[metric_id] = calculate_distance(
            current_value=value,
            threshold=threshold,
            higher_is_worse=higher_is_worse
        )

    return results
