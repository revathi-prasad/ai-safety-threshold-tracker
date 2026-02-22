"""
Learning Mode - Interactive AI Governance Education

This page provides interactive scenarios for learning about AI capability thresholds,
governance frameworks, and safety assessment decision-making.

Inspired by:
- Flint K-12 (adaptive learning)
- Google Immergo (scenario roleplay)
- Forio Policy Simulations (decision-making)
"""

import streamlit as st
import json
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from education.scenario_engine import (
    ScenarioEngine,
    ScenarioType,
    DifficultyLevel,
    UserRole,
    Scenario,
    explore_threshold_impact,
)

st.set_page_config(
    page_title="Learning Mode - AI Safety Education",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .stApp { background-color: #0d1117; }

    .scenario-card {
        background-color: #161b22;
        border-radius: 8px;
        padding: 24px;
        margin-bottom: 16px;
        border: 1px solid #30363d;
    }

    .context-box {
        background-color: #1c2128;
        border-radius: 6px;
        padding: 16px;
        border-left: 4px solid #4A9EFF;
        margin-bottom: 20px;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .question-box {
        background-color: #21262d;
        border-radius: 6px;
        padding: 20px;
        border-left: 4px solid #f0883e;
        margin: 20px 0;
        font-size: 1.1rem;
    }

    .feedback-correct {
        background-color: rgba(35, 134, 54, 0.2);
        border-left: 4px solid #238636;
        border-radius: 6px;
        padding: 16px;
        margin-top: 16px;
    }

    .feedback-incorrect {
        background-color: rgba(248, 81, 73, 0.2);
        border-left: 4px solid #f85149;
        border-radius: 6px;
        padding: 16px;
        margin-top: 16px;
    }

    .feedback-partial {
        background-color: rgba(210, 153, 34, 0.2);
        border-left: 4px solid #d29922;
        border-radius: 6px;
        padding: 16px;
        margin-top: 16px;
    }

    .progress-card {
        background-color: #161b22;
        border-radius: 8px;
        padding: 16px;
        border: 1px solid #30363d;
    }

    .difficulty-intro { color: #58a6ff; }
    .difficulty-intermediate { color: #d29922; }
    .difficulty-advanced { color: #f85149; }

    .type-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 0.8rem;
        margin-right: 8px;
    }

    .type-assessment { background-color: rgba(88, 166, 255, 0.2); color: #58a6ff; }
    .type-exploration { background-color: rgba(163, 113, 247, 0.2); color: #a371f7; }
    .type-comparison { background-color: rgba(35, 134, 54, 0.2); color: #238636; }
    .type-roleplay { background-color: rgba(248, 81, 73, 0.2); color: #f85149; }
    .type-quiz { background-color: rgba(210, 153, 34, 0.2); color: #d29922; }

    .streak-display {
        font-size: 1.5rem;
        text-align: center;
        padding: 8px;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if "learning_engine" not in st.session_state:
    scenarios_dir = Path(__file__).parent.parent / "education" / "scenarios"
    st.session_state.learning_engine = ScenarioEngine(scenarios_dir)

if "current_scenario" not in st.session_state:
    st.session_state.current_scenario = None

if "submitted_answer" not in st.session_state:
    st.session_state.submitted_answer = None

if "feedback" not in st.session_state:
    st.session_state.feedback = None

if "user_role" not in st.session_state:
    st.session_state.user_role = UserRole.GENERAL


def get_type_badge(scenario_type: ScenarioType) -> str:
    """Get HTML badge for scenario type"""
    badges = {
        ScenarioType.ASSESSMENT: ("Assessment", "assessment"),
        ScenarioType.THRESHOLD_EXPLORATION: ("Exploration", "exploration"),
        ScenarioType.POLICY_COMPARISON: ("Comparison", "comparison"),
        ScenarioType.DECISION_ROLEPLAY: ("Roleplay", "roleplay"),
        ScenarioType.QUIZ: ("Quiz", "quiz"),
    }
    label, css_class = badges.get(scenario_type, ("Quiz", "quiz"))
    return f'<span class="type-badge type-{css_class}">{label}</span>'


def get_difficulty_badge(difficulty: DifficultyLevel) -> str:
    """Get HTML badge for difficulty level"""
    colors = {
        DifficultyLevel.INTRO: ("Intro", "intro"),
        DifficultyLevel.INTERMEDIATE: ("Intermediate", "intermediate"),
        DifficultyLevel.ADVANCED: ("Advanced", "advanced"),
    }
    label, css_class = colors.get(difficulty, ("Intro", "intro"))
    return f'<span class="difficulty-{css_class}">{label}</span>'


def load_expanded_metrics():
    """Load the expanded metrics data for exploration scenarios"""
    data_path = Path(__file__).parent.parent.parent / "data" / "expanded_metrics.json"
    if data_path.exists():
        with open(data_path, "r") as f:
            return json.load(f)
    return None


def render_scenario(scenario: Scenario):
    """Render a scenario for interaction"""

    # Header with badges
    st.markdown(f"""
    <div>
        {get_type_badge(scenario.scenario_type)}
        {get_difficulty_badge(scenario.difficulty)}
        <span style="color: #8b949e; margin-left: 8px;">⏱️ ~{scenario.time_estimate_minutes} min</span>
    </div>
    """, unsafe_allow_html=True)

    st.title(scenario.title)

    # Context
    st.markdown(f"""
    <div class="context-box">
        {scenario.context.replace(chr(10), '<br>')}
    </div>
    """, unsafe_allow_html=True)

    # Question
    st.markdown(f"""
    <div class="question-box">
        <strong>❓ {scenario.question}</strong>
    </div>
    """, unsafe_allow_html=True)

    # Threshold exploration mode
    if scenario.scenario_type == ScenarioType.THRESHOLD_EXPLORATION and scenario.threshold_config:
        render_threshold_exploration(scenario)
    else:
        render_choice_question(scenario)


def render_threshold_exploration(scenario: Scenario):
    """Render threshold exploration with interactive slider"""

    config = scenario.threshold_config
    data = load_expanded_metrics()

    if data is None:
        st.error("Could not load metrics data for exploration")
        return

    metric_id = config.get("metric_id")
    current_thresholds = config.get("current_thresholds", {})
    adjustable = config.get("adjustable_threshold", "safe")

    current_value = current_thresholds.get(adjustable, 2.0)

    st.subheader("🎚️ Interactive Threshold Explorer")

    col1, col2 = st.columns([2, 1])

    with col1:
        new_threshold = st.slider(
            f"Adjust {adjustable.upper()} threshold (currently {current_value})",
            min_value=float(config.get("slider_min", 0.5)),
            max_value=float(config.get("slider_max", 4.0)),
            value=float(current_value),
            step=float(config.get("slider_step", 0.5)),
            key=f"threshold_slider_{scenario.id}"
        )

        # Calculate impact
        models = data.get("model_data", [])
        metric_def = data.get("metrics_definitions", {}).get(metric_id, {})
        higher_is_worse = metric_def.get("higher_is_worse", True)

        impact = explore_threshold_impact(
            models=models,
            metric_id=metric_id,
            original_threshold=current_value,
            new_threshold=new_threshold,
            higher_is_worse=higher_is_worse
        )

        st.markdown("### Impact Analysis")
        st.markdown(impact["analysis"])

        if impact["models_affected"]:
            st.markdown("**Models that would change status:**")
            for m in impact["models_affected"]:
                emoji = "⬆️" if "critical" in m["new_status"] or "warning" in m["new_status"] else "⬇️"
                st.markdown(f"- {emoji} **{m['name']}**: {m['value']} hours - {m['original_status']} → {m['new_status']}")

    with col2:
        st.markdown("### Current Model Data")
        for model in models:
            if metric_id in model.get("metrics", {}):
                value = model["metrics"][metric_id]
                st.markdown(f"- **{model['name']}**: {value}h")

    st.divider()
    st.markdown("### Now answer the question:")
    render_choice_question(scenario)


def render_choice_question(scenario: Scenario):
    """Render multiple choice options"""

    # If already submitted, show feedback
    if st.session_state.submitted_answer and st.session_state.current_scenario == scenario.id:
        render_feedback()
        return

    # Choice selection
    selected = st.radio(
        "Select your answer:",
        options=[c.id for c in scenario.choices],
        format_func=lambda x: next(c.text for c in scenario.choices if c.id == x),
        key=f"choice_{scenario.id}"
    )

    col1, col2 = st.columns([1, 4])

    with col1:
        if st.button("Submit Answer", type="primary", key=f"submit_{scenario.id}"):
            engine = st.session_state.learning_engine
            feedback = engine.evaluate_answer(scenario.id, selected)

            st.session_state.submitted_answer = selected
            st.session_state.feedback = feedback
            st.session_state.current_scenario = scenario.id
            st.rerun()


def render_feedback():
    """Render feedback after answer submission"""

    feedback = st.session_state.feedback

    if feedback.is_correct:
        css_class = "feedback-correct"
        emoji = "✅"
        header = "Correct!"
    elif feedback.score > 0:
        css_class = "feedback-partial"
        emoji = "🔶"
        header = f"Partially Correct ({int(feedback.score * 100)}%)"
    else:
        css_class = "feedback-incorrect"
        emoji = "❌"
        header = "Not quite..."

    st.markdown(f"""
    <div class="{css_class}">
        <strong>{emoji} {header}</strong><br><br>
        {feedback.explanation}
    </div>
    """, unsafe_allow_html=True)

    if feedback.correct_answer and not feedback.is_correct:
        st.info(f"**Correct answer:** {feedback.correct_answer}")

    # Progress update
    progress = st.session_state.learning_engine.get_user_progress()
    st.markdown(f"""
    <div style="margin-top: 16px; color: #8b949e;">
        🔥 Current streak: {progress.current_streak} |
        📊 Average score: {int(progress.get_average_score() * 100)}% |
        ✅ Completed: {len(progress.completed_scenarios)} scenarios
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔄 Try Another Scenario", type="primary"):
            st.session_state.submitted_answer = None
            st.session_state.feedback = None
            st.session_state.current_scenario = None
            st.rerun()

    with col2:
        if feedback.related_scenarios:
            st.markdown("**Related scenarios:** " + ", ".join(feedback.related_scenarios[:3]))


def render_progress_sidebar():
    """Render progress information in sidebar"""

    engine = st.session_state.learning_engine
    progress = engine.get_user_progress()
    path_progress = engine.get_learning_path_progress()

    st.sidebar.markdown("### 📊 Your Progress")

    # Streak display
    st.sidebar.markdown(f"""
    <div class="streak-display">
        🔥 {progress.current_streak}
    </div>
    <div style="text-align: center; color: #8b949e; font-size: 0.9rem;">
        Current Streak
    </div>
    """, unsafe_allow_html=True)

    # Stats
    st.sidebar.metric("Scenarios Completed", len(progress.completed_scenarios))
    st.sidebar.metric("Average Score", f"{int(progress.get_average_score() * 100)}%")
    st.sidebar.metric("Total Time", f"{progress.total_time_minutes} min")

    # Role selection
    st.sidebar.divider()
    st.sidebar.markdown("### 🎯 Learning Path")

    role_options = {
        "General": UserRole.GENERAL,
        "Policy Analyst": UserRole.POLICY_ANALYST,
        "Researcher": UserRole.RESEARCHER,
        "Journalist": UserRole.JOURNALIST,
        "Educator": UserRole.EDUCATOR,
    }

    selected_role = st.sidebar.selectbox(
        "Select your role:",
        options=list(role_options.keys()),
        index=0
    )

    if role_options[selected_role] != st.session_state.user_role:
        st.session_state.user_role = role_options[selected_role]
        engine.set_user_role("default", st.session_state.user_role)


def render_scenario_browser():
    """Render scenario browsing interface"""

    engine = st.session_state.learning_engine

    st.subheader("📚 Browse Scenarios")

    # Filter options
    col1, col2, col3 = st.columns(3)

    with col1:
        type_filter = st.selectbox(
            "Type",
            ["All"] + [t.value.title() for t in ScenarioType],
            key="type_filter"
        )

    with col2:
        difficulty_filter = st.selectbox(
            "Difficulty",
            ["All", "Intro", "Intermediate", "Advanced"],
            key="difficulty_filter"
        )

    with col3:
        status_filter = st.selectbox(
            "Status",
            ["All", "Not Started", "Completed"],
            key="status_filter"
        )

    # Get scenarios
    scenarios = list(engine.scenarios.values())
    progress = engine.get_user_progress()

    # Apply filters
    if type_filter != "All":
        scenarios = [s for s in scenarios if s.scenario_type.value == type_filter.lower()]

    if difficulty_filter != "All":
        scenarios = [s for s in scenarios if s.difficulty.value == difficulty_filter.lower()]

    if status_filter == "Not Started":
        scenarios = [s for s in scenarios if s.id not in progress.completed_scenarios]
    elif status_filter == "Completed":
        scenarios = [s for s in scenarios if s.id in progress.completed_scenarios]

    # Display scenarios
    if not scenarios:
        st.info("No scenarios match your filters. Try adjusting the filters above.")
    else:
        for scenario in scenarios:
            completed = scenario.id in progress.completed_scenarios
            score = progress.scenario_scores.get(scenario.id)

            with st.container():
                col1, col2 = st.columns([4, 1])

                with col1:
                    status_icon = "✅" if completed else "📝"
                    st.markdown(f"""
                    <div class="scenario-card">
                        {status_icon} <strong>{scenario.title}</strong>
                        <br>
                        {get_type_badge(scenario.scenario_type)}
                        {get_difficulty_badge(scenario.difficulty)}
                        <span style="color: #8b949e;">⏱️ {scenario.time_estimate_minutes} min</span>
                        {f'<span style="color: #238636; margin-left: 8px;">Score: {int(score * 100)}%</span>' if score is not None else ''}
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    if st.button("Start" if not completed else "Retry", key=f"start_{scenario.id}"):
                        st.session_state.current_scenario = scenario.id
                        st.session_state.submitted_answer = None
                        st.session_state.feedback = None
                        st.rerun()


# Main page content
def main():
    render_progress_sidebar()

    st.title("🎓 Learning Mode")
    st.markdown("""
    Interactive scenarios to help you understand AI capability thresholds, governance frameworks,
    and safety assessment decision-making.

    **Choose a scenario** to practice classifying models, explore threshold tradeoffs,
    compare policy frameworks, or roleplay as a safety evaluator.
    """)

    st.divider()

    engine = st.session_state.learning_engine

    # If a scenario is selected, show it
    if st.session_state.current_scenario and st.session_state.current_scenario in engine.scenarios:
        scenario = engine.get_scenario(st.session_state.current_scenario)

        # Back button
        if st.button("← Back to Scenario Browser"):
            st.session_state.current_scenario = None
            st.session_state.submitted_answer = None
            st.session_state.feedback = None
            st.rerun()

        render_scenario(scenario)

    else:
        # Show recommended scenario
        recommended = engine.get_next_recommended(role=st.session_state.user_role)

        if recommended:
            st.subheader("🎯 Recommended Next")

            with st.container():
                st.markdown(f"""
                <div class="scenario-card" style="border-left: 4px solid #238636;">
                    {get_type_badge(recommended.scenario_type)}
                    {get_difficulty_badge(recommended.difficulty)}
                    <br><br>
                    <strong style="font-size: 1.2rem;">{recommended.title}</strong>
                    <br>
                    <span style="color: #8b949e;">⏱️ {recommended.time_estimate_minutes} min</span>
                </div>
                """, unsafe_allow_html=True)

                if st.button("Start Recommended Scenario", type="primary"):
                    st.session_state.current_scenario = recommended.id
                    st.rerun()

        st.divider()

        # Scenario browser
        render_scenario_browser()


if __name__ == "__main__":
    main()
