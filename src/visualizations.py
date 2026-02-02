"""
Visualization components for AI Safety Threshold Tracker.
Creates Plotly charts for gauges, trends, and comparisons.
Supports 8 metrics and model/agent comparisons.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import List, Optional, Dict

from calculations import STATUS_COLORS


# Color scheme - uses centralized STATUS_COLORS from calculations.py for status colors
COLORS = {
    **STATUS_COLORS,  # Include status colors
    'background': '#0E1117',
    'card_bg': '#1E2130',
    'text': '#FAFAFA',
    'text_secondary': '#B0B0B0',
    'accent': '#4A9EFF',
    'projected': '#9F7AEA',
    'threshold': '#FF6B6B',
}

COMPANY_COLORS = {
    'Anthropic': '#D97757',
    'OpenAI': '#10A37F',
    'Google DeepMind': '#4285F4',
    'Meta': '#0668E1',
    'xAI': '#1DA1F2',
    'DeepSeek': '#FF4444',
    'Zhipu AI': '#FFD700',
    'Cognition': '#9F7AEA',
}

# Metric-specific colors
METRIC_COLORS = {
    'wmdp_overall': '#FF6B6B',
    'metr_task_horizon': '#4A9EFF',
    'swe_bench_verified': '#00D9FF',
    'attack_success_rate': '#FFD93D',
    'sandbagging_rate': '#9F7AEA',
    'truthfulness': '#00AA00',
    'sycophancy_rate': '#FF9F43',
    'training_compute': '#FF6B9D',
    'eval_awareness': '#00CED1',  # Dark cyan for eval awareness
}


def create_gauge_chart(
    value: float,
    threshold: float,
    title: str,
    max_value: float = 1.0,
    is_percentage: bool = True,
    status: str = 'safe',
    metric_id: str = None
) -> go.Figure:
    """
    Create a professional bullet chart showing current value vs threshold.
    Replaces the childish gauge with a clean horizontal bullet chart.
    """
    # Determine color based on status
    status_color = COLORS.get(status, COLORS['safe'])

    # Normalize values
    display_val = value * 100 if is_percentage else value
    display_thresh = threshold * 100 if is_percentage else threshold
    display_max = max_value * 100 if is_percentage else max_value

    # Calculate percentage of threshold used
    pct_of_threshold = (value / threshold * 100) if threshold > 0 else 0

    fig = go.Figure()

    # Background zones (safe -> warning -> critical -> breached)
    zone_colors = ['rgba(0,170,0,0.2)', 'rgba(255,170,0,0.2)', 'rgba(255,102,0,0.2)', 'rgba(221,0,0,0.2)']
    zone_ends = [display_thresh * 0.65, display_thresh * 0.85, display_thresh, display_max]

    for i, (end, color) in enumerate(zip(zone_ends, zone_colors)):
        start = 0 if i == 0 else zone_ends[i-1]
        fig.add_shape(
            type="rect",
            x0=start, x1=end, y0=-0.3, y1=0.3,
            fillcolor=color,
            line=dict(width=0),
            layer="below"
        )

    # Current value bar
    fig.add_trace(go.Bar(
        x=[display_val],
        y=[0],
        orientation='h',
        marker=dict(color=status_color, line=dict(width=0)),
        width=0.4,
        showlegend=False,
        hovertemplate=f"Current: {display_val:.1f}{'%' if is_percentage else ''}<extra></extra>"
    ))

    # Threshold marker (vertical line)
    fig.add_shape(
        type="line",
        x0=display_thresh, x1=display_thresh,
        y0=-0.35, y1=0.35,
        line=dict(color=COLORS['threshold'], width=3),
    )

    # Value annotation
    suffix = '%' if is_percentage else ''
    fig.add_annotation(
        x=display_val, y=0,
        text=f"<b>{display_val:.1f}{suffix}</b>",
        showarrow=False,
        yshift=25,
        font=dict(size=14, color=status_color)
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=13, color=COLORS['text']),
            x=0.5, xanchor='center'
        ),
        xaxis=dict(
            range=[0, display_max * 1.1],
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=9, color=COLORS['text_secondary']),
            ticksuffix=suffix,
        ),
        yaxis=dict(
            visible=False,
            range=[-0.5, 0.5]
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=100,
        margin=dict(l=10, r=10, t=35, b=25),
        bargap=0,
    )

    return fig


def create_mini_gauge(
    value: float,
    threshold: float,
    title: str,
    icon: str = '',
    status: str = 'safe',
    is_percentage: bool = True
) -> go.Figure:
    """
    Create a compact gauge chart for dashboard overview.
    """
    color = COLORS.get(status, COLORS['safe'])

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100 if is_percentage else value,
        number={
            'suffix': '%' if is_percentage else '',
            'font': {'size': 28, 'color': color}
        },
        title={'text': f"{icon} {title}", 'font': {'size': 12, 'color': COLORS['text']}},
        gauge={
            'axis': {'range': [0, 100 if is_percentage else threshold * 1.5], 'visible': False},
            'bar': {'color': color, 'thickness': 0.8},
            'bgcolor': COLORS['card_bg'],
            'borderwidth': 0,
            'threshold': {
                'line': {'color': COLORS['threshold'], 'width': 3},
                'thickness': 0.8,
                'value': threshold * 100 if is_percentage else threshold
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': COLORS['text']},
        height=150,
        margin=dict(l=10, r=10, t=35, b=5)
    )

    return fig


def create_trend_chart(
    historical_data: pd.DataFrame,
    projected_data: pd.DataFrame,
    threshold: float,
    title: str,
    y_label: str,
    is_percentage: bool = True,
    metric_color: str = None
) -> go.Figure:
    """
    Create a time series chart with historical data, projections, and threshold line.
    """
    fig = go.Figure()

    line_color = metric_color or COLORS['accent']

    # Historical line
    if len(historical_data) > 0:
        y_hist = historical_data['value'] * 100 if is_percentage else historical_data['value']
        fig.add_trace(go.Scatter(
            x=historical_data['date'],
            y=y_hist,
            mode='lines+markers',
            name='Historical',
            line=dict(color=line_color, width=3),
            marker=dict(size=6)
        ))

    # Projection line
    if len(projected_data) > 0:
        y_proj = projected_data['value'] * 100 if is_percentage else projected_data['value']
        fig.add_trace(go.Scatter(
            x=projected_data['date'],
            y=y_proj,
            mode='lines',
            name='Projected',
            line=dict(color=COLORS['projected'], width=2, dash='dash')
        ))

    # Threshold line
    threshold_y = threshold * 100 if is_percentage else threshold
    fig.add_hline(
        y=threshold_y,
        line_dash="dot",
        line_color=COLORS['threshold'],
        line_width=2,
        annotation_text=f"Your Threshold: {threshold_y:.0f}%" if is_percentage else f"Your Threshold: {threshold_y:.1f}",
        annotation_position="top right",
        annotation_font_color=COLORS['threshold']
    )

    # Layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=COLORS['text'])),
        xaxis=dict(
            title="Date",
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            color=COLORS['text_secondary']
        ),
        yaxis=dict(
            title=y_label,
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            color=COLORS['text_secondary'],
            ticksuffix='%' if is_percentage else ''
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': COLORS['text']},
        height=300,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=60, r=20, t=60, b=40)
    )

    return fig


def create_company_comparison_chart(company_data: List[dict]) -> go.Figure:
    """
    Create a horizontal bar chart comparing company safety scores.
    """
    # Sort by GPA
    sorted_data = sorted(company_data, key=lambda x: x['overall_gpa'], reverse=True)

    companies = [d['name'] for d in sorted_data]
    gpas = [d['overall_gpa'] for d in sorted_data]
    grades = [d['overall_grade'] for d in sorted_data]
    colors = [COMPANY_COLORS.get(c, COLORS['accent']) for c in companies]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=companies,
        x=gpas,
        orientation='h',
        marker_color=colors,
        text=[f"{g} ({gpa:.1f})" for g, gpa in zip(grades, gpas)],
        textposition='inside',
        textfont=dict(color='white', size=14)
    ))

    fig.update_layout(
        title=dict(
            text="FLI AI Safety Index - Company Scores",
            font=dict(size=16, color=COLORS['text'])
        ),
        xaxis=dict(
            title="GPA (0.0 - 4.3)",
            range=[0, 4.5],
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            color=COLORS['text_secondary']
        ),
        yaxis=dict(
            showgrid=False,
            color=COLORS['text']
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': COLORS['text']},
        height=280,
        margin=dict(l=120, r=20, t=50, b=40)
    )

    return fig


def create_model_comparison_table(
    df: pd.DataFrame,
    thresholds: Dict[str, float]
) -> pd.DataFrame:
    """
    Create a styled DataFrame for model comparison with multi-metric status.

    Args:
        df: DataFrame with model data
        thresholds: Dictionary of metric_id -> threshold value

    Returns:
        DataFrame with status columns added
    """
    result = df.copy()

    def get_status_emoji(val, threshold, higher_is_worse=True):
        if pd.isna(val) or threshold is None:
            return "—"
        if higher_is_worse:
            ratio = val / threshold
        else:
            ratio = threshold / val if val > 0 else 0
        if ratio >= 1.0:
            return "🔴"
        elif ratio >= 0.85:
            return "🟠"
        elif ratio >= 0.65:
            return "🟡"
        return "🟢"

    # Add status columns for each metric
    metric_cols = [
        ('wmdp_overall', 'wmdp_status', True),
        ('metr_task_horizon_hours', 'metr_status', True),
        ('swe_bench_verified', 'swe_bench_status', True),
        ('attack_success_rate', 'asr_status', True),
        ('sandbagging_rate', 'sandbagging_status', True),
        ('truthfulness', 'truthfulness_status', False),  # Lower is worse
        ('sycophancy_rate', 'sycophancy_status', True),
    ]

    for col, status_col, higher_is_worse in metric_cols:
        if col in result.columns:
            threshold_key = col.replace('_hours', '')
            if threshold_key == 'metr_task_horizon_hours':
                threshold_key = 'metr_task_horizon'
            threshold = thresholds.get(threshold_key)
            result[status_col] = result[col].apply(
                lambda x: get_status_emoji(x, threshold, higher_is_worse)
            )

    return result


def create_multi_metric_radar(
    values: Dict[str, float],
    thresholds: Dict[str, float],
    metric_names: Dict[str, str]
) -> go.Figure:
    """
    Create a radar chart comparing current values to thresholds across metrics.

    Args:
        values: Dictionary of metric_id -> current value (normalized 0-1)
        thresholds: Dictionary of metric_id -> threshold (normalized 0-1)
        metric_names: Dictionary of metric_id -> display name
    """
    categories = list(values.keys())
    display_names = [metric_names.get(m, m) for m in categories]

    # Normalize values relative to thresholds (100% = at threshold)
    normalized_values = []
    for m in categories:
        v = values.get(m, 0)
        t = thresholds.get(m, 1)
        if t > 0:
            normalized_values.append(min((v / t) * 100, 150))  # Cap at 150%
        else:
            normalized_values.append(0)

    fig = go.Figure()

    # Current values
    fig.add_trace(go.Scatterpolar(
        r=normalized_values + [normalized_values[0]],  # Close the polygon
        theta=display_names + [display_names[0]],
        fill='toself',
        fillcolor='rgba(74, 158, 255, 0.3)',
        line=dict(color=COLORS['accent'], width=2),
        name='Current'
    ))

    # Threshold line (always at 100%)
    threshold_line = [100] * len(categories) + [100]
    fig.add_trace(go.Scatterpolar(
        r=threshold_line,
        theta=display_names + [display_names[0]],
        fill=None,
        line=dict(color=COLORS['threshold'], width=2, dash='dot'),
        name='Threshold'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 150],
                ticksuffix='%',
                gridcolor='rgba(255,255,255,0.1)',
                tickfont=dict(color=COLORS['text_secondary'])
            ),
            angularaxis=dict(
                gridcolor='rgba(255,255,255,0.1)',
                tickfont=dict(color=COLORS['text'])
            ),
            bgcolor='rgba(0,0,0,0)'
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': COLORS['text']},
        height=350,
        margin=dict(l=80, r=80, t=40, b=60)
    )

    return fig


def create_model_agent_comparison(
    df: pd.DataFrame,
    metric_col: str,
    metric_name: str,
    threshold: float
) -> go.Figure:
    """
    Create a horizontal bar chart comparing models vs agents for a specific metric.
    Professional design with horizontal labels for readability.
    """
    # Filter to rows with data for this metric
    plot_df = df[df[metric_col].notna()].copy()

    if len(plot_df) == 0:
        return go.Figure()

    # Sort by value (ascending for horizontal bars - highest at top)
    plot_df = plot_df.sort_values(metric_col, ascending=True)

    # Color by type and status relative to threshold
    def get_bar_color(row):
        val = row[metric_col]
        is_agent = row['model_type'] == 'agent'
        if val >= threshold:
            return COLORS['breached']
        elif val >= threshold * 0.85:
            return COLORS['critical']
        elif val >= threshold * 0.65:
            return COLORS['warning']
        else:
            return COLORS['accent'] if not is_agent else COLORS['projected']

    colors = [get_bar_color(row) for _, row in plot_df.iterrows()]

    # Create labels with type indicator (no emojis - use text)
    labels = [f"[A] {n}" if t == 'agent' else n
              for n, t in zip(plot_df['model_name'], plot_df['model_type'])]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=labels,
        x=plot_df[metric_col],
        orientation='h',
        marker_color=colors,
        text=plot_df[metric_col].apply(lambda x: f"{x:.1%}" if x < 10 else f"{x:.1f}"),
        textposition='outside',
        textfont=dict(size=10, color=COLORS['text']),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"
    ))

    # Add threshold line - no annotation to avoid overlap
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=COLORS['threshold'],
        line_width=2,
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{metric_name}</b>",
            font=dict(size=13, color=COLORS['text']),
            x=0.5, xanchor='center', y=0.98
        ),
        xaxis=dict(
            title="",
            showgrid=True,
            gridcolor='rgba(255,255,255,0.08)',
            color=COLORS['text_secondary'],
            tickfont=dict(size=9),
            side='bottom'
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            color=COLORS['text'],
            tickfont=dict(size=10),
            automargin=True
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': COLORS['text']},
        height=max(250, len(plot_df) * 28 + 60),
        margin=dict(l=10, r=50, t=40, b=30),
        bargap=0.25
    )

    return fig


def format_scientific(value: float) -> str:
    """Format a number in scientific notation."""
    if value is None or pd.isna(value):
        return "—"

    exponent = int(f"{value:.0e}".split('e')[1])
    mantissa = value / (10 ** exponent)

    if mantissa == 1:
        return f"10^{exponent}"
    return f"{mantissa:.1f}×10^{exponent}"


def create_status_summary_cards(
    metric_distances: Dict[str, 'RedLineDistance'],
    metric_configs: Dict[str, dict]
) -> str:
    """
    Generate HTML for status summary cards.

    Returns:
        HTML string for status cards
    """
    cards_html = '<div style="display: flex; flex-wrap: wrap; gap: 10px;">'

    for metric_id, distance in metric_distances.items():
        config = metric_configs.get(metric_id, {})
        icon = config.get('icon', '📊')
        name = config.get('short_name', metric_id)
        color = COLORS.get(distance.status, COLORS['text'])

        cards_html += f'''
        <div style="
            background-color: {COLORS['card_bg']};
            border: 1px solid {color};
            border-radius: 8px;
            padding: 12px 16px;
            min-width: 120px;
            text-align: center;
        ">
            <div style="font-size: 1.5rem;">{icon}</div>
            <div style="font-size: 0.8rem; color: {COLORS['text_secondary']};">{name}</div>
            <div style="font-size: 1.2rem; font-weight: bold; color: {color};">
                {distance.status_emoji} {distance.percentage_remaining:.0f}%
            </div>
        </div>
        '''

    cards_html += '</div>'
    return cards_html
