"""
Scenario Engine for Interactive AI Governance Education

This module provides the core logic for interactive learning scenarios that help
users understand AI capability thresholds, policy frameworks, and safety assessment.

Inspired by:
- Flint K-12 (adaptive learning paths)
- Google Immergo (scenario-based roleplay)
- Forio Policy Simulations (decision-consequence modeling)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable
import json
from pathlib import Path
from datetime import datetime


class ScenarioType(Enum):
    """Types of interactive scenarios"""
    ASSESSMENT = "assessment"           # "Classify this model against thresholds"
    THRESHOLD_EXPLORATION = "exploration"  # "What if we changed this threshold?"
    POLICY_COMPARISON = "comparison"     # "Same model, different frameworks"
    DECISION_ROLEPLAY = "roleplay"       # "You're at UK AISI, make a call"
    QUIZ = "quiz"                        # Simple knowledge check


class DifficultyLevel(Enum):
    """Difficulty levels for adaptive learning"""
    INTRO = "intro"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class UserRole(Enum):
    """Learning paths optimized for different user types"""
    POLICY_ANALYST = "policy_analyst"
    RESEARCHER = "researcher"
    JOURNALIST = "journalist"
    EDUCATOR = "educator"
    GENERAL = "general"


@dataclass
class Choice:
    """A single choice option in a scenario"""
    id: str
    text: str
    is_correct: bool = False
    explanation: str = ""
    partial_credit: float = 0.0  # 0-1, for nuanced answers


@dataclass
class Feedback:
    """Feedback provided after a user makes a choice"""
    is_correct: bool
    score: float  # 0-1
    explanation: str
    correct_answer: Optional[str] = None
    learn_more_links: list[str] = field(default_factory=list)
    related_scenarios: list[str] = field(default_factory=list)


@dataclass
class Scenario:
    """A single interactive learning scenario"""
    id: str
    title: str
    scenario_type: ScenarioType
    difficulty: DifficultyLevel
    target_roles: list[UserRole]

    # Content
    context: str                    # Background information
    question: str                   # The main question/challenge
    choices: list[Choice]           # Available options (for choice-based)

    # For exploration scenarios
    threshold_config: Optional[dict] = None  # Which thresholds can be adjusted

    # For roleplay scenarios
    roleplay_context: Optional[dict] = None  # Stakeholders, constraints, etc.

    # Metadata
    tags: list[str] = field(default_factory=list)
    time_estimate_minutes: int = 5
    prerequisite_scenarios: list[str] = field(default_factory=list)

    # Real data integration
    uses_real_data: bool = True
    data_metrics: list[str] = field(default_factory=list)  # Which metrics from tracker
    data_models: list[str] = field(default_factory=list)   # Which models from tracker

    def get_correct_choice(self) -> Optional[Choice]:
        """Get the correct choice for this scenario"""
        for choice in self.choices:
            if choice.is_correct:
                return choice
        return None


@dataclass
class UserProgress:
    """Track user's learning progress"""
    user_id: str = "default"
    role: UserRole = UserRole.GENERAL
    completed_scenarios: list[str] = field(default_factory=list)
    scenario_scores: dict[str, float] = field(default_factory=dict)
    current_streak: int = 0
    total_time_minutes: int = 0
    started_at: str = ""
    last_activity: str = ""

    def record_completion(self, scenario_id: str, score: float, time_minutes: int):
        """Record completion of a scenario"""
        self.completed_scenarios.append(scenario_id)
        self.scenario_scores[scenario_id] = score
        self.total_time_minutes += time_minutes
        self.last_activity = datetime.now().isoformat()

        if score >= 0.7:
            self.current_streak += 1
        else:
            self.current_streak = 0

    def get_average_score(self) -> float:
        """Calculate average score across all completed scenarios"""
        if not self.scenario_scores:
            return 0.0
        return sum(self.scenario_scores.values()) / len(self.scenario_scores)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            "user_id": self.user_id,
            "role": self.role.value,
            "completed_scenarios": self.completed_scenarios,
            "scenario_scores": self.scenario_scores,
            "current_streak": self.current_streak,
            "total_time_minutes": self.total_time_minutes,
            "started_at": self.started_at,
            "last_activity": self.last_activity,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "UserProgress":
        """Create from dictionary"""
        return cls(
            user_id=data.get("user_id", "default"),
            role=UserRole(data.get("role", "general")),
            completed_scenarios=data.get("completed_scenarios", []),
            scenario_scores=data.get("scenario_scores", {}),
            current_streak=data.get("current_streak", 0),
            total_time_minutes=data.get("total_time_minutes", 0),
            started_at=data.get("started_at", ""),
            last_activity=data.get("last_activity", ""),
        )


class ScenarioEngine:
    """
    Core engine for managing and presenting interactive scenarios.

    The engine loads scenarios from JSON files, tracks user progress,
    and provides methods for presenting scenarios and evaluating answers.
    """

    def __init__(self, scenarios_dir: Optional[Path] = None):
        """Initialize the scenario engine"""
        if scenarios_dir is None:
            # Default to scenarios directory relative to this file
            self.scenarios_dir = Path(__file__).parent / "scenarios"
        else:
            self.scenarios_dir = Path(scenarios_dir)

        self.scenarios: dict[str, Scenario] = {}
        self.user_progress: dict[str, UserProgress] = {}
        self._load_scenarios()

    def _load_scenarios(self):
        """Load all scenarios from JSON files in the scenarios directory"""
        if not self.scenarios_dir.exists():
            return

        for scenario_file in self.scenarios_dir.glob("*.json"):
            try:
                with open(scenario_file, "r") as f:
                    data = json.load(f)
                    scenario = self._parse_scenario(data)
                    self.scenarios[scenario.id] = scenario
            except Exception as e:
                print(f"Error loading scenario {scenario_file}: {e}")

    def _parse_scenario(self, data: dict) -> Scenario:
        """Parse a scenario from JSON data"""
        choices = [
            Choice(
                id=c.get("id", str(i)),
                text=c["text"],
                is_correct=c.get("is_correct", False),
                explanation=c.get("explanation", ""),
                partial_credit=c.get("partial_credit", 0.0),
            )
            for i, c in enumerate(data.get("choices", []))
        ]

        return Scenario(
            id=data["id"],
            title=data["title"],
            scenario_type=ScenarioType(data.get("scenario_type", "quiz")),
            difficulty=DifficultyLevel(data.get("difficulty", "intro")),
            target_roles=[UserRole(r) for r in data.get("target_roles", ["general"])],
            context=data.get("context", ""),
            question=data["question"],
            choices=choices,
            threshold_config=data.get("threshold_config"),
            roleplay_context=data.get("roleplay_context"),
            tags=data.get("tags", []),
            time_estimate_minutes=data.get("time_estimate_minutes", 5),
            prerequisite_scenarios=data.get("prerequisite_scenarios", []),
            uses_real_data=data.get("uses_real_data", True),
            data_metrics=data.get("data_metrics", []),
            data_models=data.get("data_models", []),
        )

    def get_scenario(self, scenario_id: str) -> Optional[Scenario]:
        """Get a specific scenario by ID"""
        return self.scenarios.get(scenario_id)

    def get_scenarios_by_type(self, scenario_type: ScenarioType) -> list[Scenario]:
        """Get all scenarios of a specific type"""
        return [s for s in self.scenarios.values() if s.scenario_type == scenario_type]

    def get_scenarios_for_role(self, role: UserRole) -> list[Scenario]:
        """Get scenarios appropriate for a user role"""
        return [
            s for s in self.scenarios.values()
            if role in s.target_roles or UserRole.GENERAL in s.target_roles
        ]

    def get_next_recommended(
        self,
        user_id: str = "default",
        role: Optional[UserRole] = None
    ) -> Optional[Scenario]:
        """Get the next recommended scenario based on user progress"""
        progress = self.get_user_progress(user_id)

        if role is None:
            role = progress.role

        # Get available scenarios for this role
        available = self.get_scenarios_for_role(role)

        # Filter out completed scenarios
        uncompleted = [s for s in available if s.id not in progress.completed_scenarios]

        # Check prerequisites
        eligible = []
        for scenario in uncompleted:
            prereqs_met = all(
                p in progress.completed_scenarios
                for p in scenario.prerequisite_scenarios
            )
            if prereqs_met:
                eligible.append(scenario)

        if not eligible:
            return None

        # Sort by difficulty (intro first)
        difficulty_order = {
            DifficultyLevel.INTRO: 0,
            DifficultyLevel.INTERMEDIATE: 1,
            DifficultyLevel.ADVANCED: 2,
        }
        eligible.sort(key=lambda s: difficulty_order[s.difficulty])

        return eligible[0]

    def evaluate_answer(
        self,
        scenario_id: str,
        choice_id: str,
        user_id: str = "default",
        time_taken_minutes: int = 5
    ) -> Feedback:
        """Evaluate a user's answer to a scenario"""
        scenario = self.get_scenario(scenario_id)
        if scenario is None:
            return Feedback(
                is_correct=False,
                score=0.0,
                explanation="Scenario not found",
            )

        # Find the selected choice
        selected = None
        for choice in scenario.choices:
            if choice.id == choice_id:
                selected = choice
                break

        if selected is None:
            return Feedback(
                is_correct=False,
                score=0.0,
                explanation="Invalid choice",
            )

        # Calculate score
        if selected.is_correct:
            score = 1.0
        elif selected.partial_credit > 0:
            score = selected.partial_credit
        else:
            score = 0.0

        # Get correct answer for feedback
        correct = scenario.get_correct_choice()
        correct_text = correct.text if correct else None

        # Record progress
        progress = self.get_user_progress(user_id)
        progress.record_completion(scenario_id, score, time_taken_minutes)

        return Feedback(
            is_correct=selected.is_correct,
            score=score,
            explanation=selected.explanation,
            correct_answer=correct_text if not selected.is_correct else None,
            learn_more_links=scenario.tags,  # Could map to resources
            related_scenarios=[s.id for s in self.scenarios.values()
                             if s.id != scenario_id and
                             any(t in s.tags for t in scenario.tags)][:3],
        )

    def get_user_progress(self, user_id: str = "default") -> UserProgress:
        """Get or create user progress"""
        if user_id not in self.user_progress:
            self.user_progress[user_id] = UserProgress(
                user_id=user_id,
                started_at=datetime.now().isoformat(),
            )
        return self.user_progress[user_id]

    def set_user_role(self, user_id: str, role: UserRole):
        """Set the learning path role for a user"""
        progress = self.get_user_progress(user_id)
        progress.role = role

    def get_learning_path_progress(
        self,
        user_id: str = "default"
    ) -> dict:
        """Get detailed learning path progress"""
        progress = self.get_user_progress(user_id)
        role = progress.role

        # Get all scenarios for this role
        role_scenarios = self.get_scenarios_for_role(role)

        # Group by difficulty
        by_difficulty = {
            DifficultyLevel.INTRO: [],
            DifficultyLevel.INTERMEDIATE: [],
            DifficultyLevel.ADVANCED: [],
        }

        for scenario in role_scenarios:
            by_difficulty[scenario.difficulty].append({
                "id": scenario.id,
                "title": scenario.title,
                "completed": scenario.id in progress.completed_scenarios,
                "score": progress.scenario_scores.get(scenario.id),
                "time_estimate": scenario.time_estimate_minutes,
            })

        return {
            "role": role.value,
            "total_scenarios": len(role_scenarios),
            "completed": len(progress.completed_scenarios),
            "average_score": progress.get_average_score(),
            "current_streak": progress.current_streak,
            "total_time_minutes": progress.total_time_minutes,
            "by_difficulty": {
                level.value: scenarios
                for level, scenarios in by_difficulty.items()
            },
        }


# Threshold exploration utilities

def calculate_status_at_threshold(
    current_value: float,
    threshold: float,
    higher_is_worse: bool = True
) -> dict:
    """
    Calculate the status of a metric at a given threshold.

    Returns a dict with:
    - status: "safe", "warning", "critical", or "breached"
    - percentage: how much of the threshold is used
    - margin: how far from the threshold
    """
    if higher_is_worse:
        percentage = (current_value / threshold) * 100 if threshold > 0 else 0
        margin = threshold - current_value
    else:
        percentage = (threshold / current_value) * 100 if current_value > 0 else 0
        margin = current_value - threshold

    if percentage < 65:
        status = "safe"
    elif percentage < 85:
        status = "warning"
    elif percentage < 100:
        status = "critical"
    else:
        status = "breached"

    return {
        "status": status,
        "percentage": round(percentage, 1),
        "margin": round(margin, 3),
    }


def explore_threshold_impact(
    models: list[dict],
    metric_id: str,
    original_threshold: float,
    new_threshold: float,
    higher_is_worse: bool = True
) -> dict:
    """
    Explore how changing a threshold would affect model classifications.

    Returns:
    - models_affected: list of model names that would change status
    - original_statuses: dict of model -> status at original threshold
    - new_statuses: dict of model -> status at new threshold
    - analysis: summary text
    """
    original_statuses = {}
    new_statuses = {}
    models_affected = []

    for model in models:
        if metric_id not in model.get("metrics", {}):
            continue

        value = model["metrics"][metric_id]

        original = calculate_status_at_threshold(
            value, original_threshold, higher_is_worse
        )
        new = calculate_status_at_threshold(
            value, new_threshold, higher_is_worse
        )

        original_statuses[model["name"]] = original
        new_statuses[model["name"]] = new

        if original["status"] != new["status"]:
            models_affected.append({
                "name": model["name"],
                "value": value,
                "original_status": original["status"],
                "new_status": new["status"],
            })

    # Generate analysis
    if not models_affected:
        analysis = "No models would change status with this threshold adjustment."
    else:
        stricter = new_threshold < original_threshold if higher_is_worse else new_threshold > original_threshold
        direction = "stricter" if stricter else "looser"

        analysis = (
            f"Changing the threshold from {original_threshold} to {new_threshold} "
            f"({direction}) would affect {len(models_affected)} model(s):\n"
        )
        for m in models_affected:
            analysis += f"- {m['name']}: {m['original_status']} → {m['new_status']}\n"

    return {
        "models_affected": models_affected,
        "original_statuses": original_statuses,
        "new_statuses": new_statuses,
        "analysis": analysis,
    }
