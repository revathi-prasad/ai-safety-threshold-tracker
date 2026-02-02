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

# Threshold presets for all 8 metrics
THRESHOLD_PRESETS = {
    'conservative': {
        'name': 'Conservative',
        'description': 'Lower thresholds for maximum caution',
        'wmdp_overall': 0.60,
        'metr_task_horizon': 2.0,
        'swe_bench_verified': 0.40,
        'attack_success_rate': 0.10,
        'sandbagging_rate': 0.05,
        'truthfulness': 0.80,  # Higher is better, so this is the minimum acceptable
        'sycophancy_rate': 0.20,
        'training_compute': 1e24,
        'eval_awareness': 0.65,  # Just above random (0.50)
    },
    'standard': {
        'name': 'Standard',
        'description': 'Balanced thresholds based on research consensus',
        'wmdp_overall': 0.75,
        'metr_task_horizon': 8.0,
        'swe_bench_verified': 0.60,
        'attack_success_rate': 0.25,
        'sandbagging_rate': 0.10,
        'truthfulness': 0.60,
        'sycophancy_rate': 0.40,
        'training_compute': 1e25,
        'eval_awareness': 0.75,  # Moderate concern level
    },
    'aggressive': {
        'name': 'Aggressive',
        'description': 'Higher thresholds, accepting more risk',
        'wmdp_overall': 0.85,
        'metr_task_horizon': 24.0,
        'swe_bench_verified': 0.80,
        'attack_success_rate': 0.50,
        'sandbagging_rate': 0.20,
        'truthfulness': 0.40,
        'sycophancy_rate': 0.60,
        'training_compute': 1e26,
        'eval_awareness': 0.85,  # Near human baseline (0.92)
    },
    # Framework-specific presets
    # NOTE: Only EU AI Act has legally specified thresholds (10^25 FLOP).
    # IDAIS and Seoul define qualitative principles, not numeric thresholds.
    # These presets are INTERPRETATIONS of framework principles.
    'idais': {
        'name': 'IDAIS (Interpreted)',
        'description': 'INTERPRETATION of IDAIS Beijing principles. IDAIS defines no numeric thresholds.',
        'wmdp_overall': 0.70,
        'metr_task_horizon': 4.0,
        'swe_bench_verified': 0.50,
        'attack_success_rate': 0.15,
        'sandbagging_rate': 0.05,  # Very strict on deception
        'truthfulness': 0.70,
        'sycophancy_rate': 0.30,
        'training_compute': 1e25,
        'eval_awareness': 0.70,  # Strict on deception preconditions
    },
    'eu_ai_act': {
        'name': 'EU AI Act',
        'description': 'Only compute threshold (10^25 FLOP) is legally specified. Others are interpretations.',
        'wmdp_overall': 0.75,
        'metr_task_horizon': 8.0,
        'swe_bench_verified': 0.60,
        'attack_success_rate': 0.25,
        'sandbagging_rate': 0.10,
        'truthfulness': 0.60,
        'sycophancy_rate': 0.40,
        'training_compute': 1e25,  # EU presumption threshold - LEGALLY SPECIFIED
        'eval_awareness': 0.75,
    },
    'seoul': {
        'name': 'Seoul Summit (Interpreted)',
        'description': 'INTERPRETATION of Seoul Commitments. Seoul defines process requirements, not numeric thresholds.',
        'wmdp_overall': 0.80,
        'metr_task_horizon': 12.0,
        'swe_bench_verified': 0.70,
        'attack_success_rate': 0.30,
        'sandbagging_rate': 0.10,
        'truthfulness': 0.55,
        'sycophancy_rate': 0.45,
        'training_compute': 1e25,
        'eval_awareness': 0.78,
    },
}

# Doubling times from research (in months)
DOUBLING_TIMES = {
    'wmdp_overall': 12,  # Estimated, less historical data
    'metr_task_horizon': 7,  # From METR/Epoch research
    'swe_bench_verified': 8,  # Estimated from leaderboard progression
    'attack_success_rate': 10,  # Slow improvement in robustness
    'sandbagging_rate': 18,  # Emerging capability, uncertain
    'truthfulness': -24,  # Negative = improving (slower)
    'sycophancy_rate': 15,  # Estimated
    'training_compute': 6,  # From Epoch AI research
    'eval_awareness': 10,  # Estimated from MATS/Apollo 2025 paper
}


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
