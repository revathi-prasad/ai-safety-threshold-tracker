"""
AI Safety Threshold Tracker - Interactive Education Module

This module provides interactive learning experiences for AI governance professionals
to understand capability thresholds, policy frameworks, and safety assessment.

Inspired by:
- Flint K-12 (adaptive learning paths)
- Google Immergo (scenario-based roleplay)
- Forio Policy Simulations (decision-consequence modeling)
"""

from .scenario_engine import (
    Scenario,
    ScenarioType,
    DifficultyLevel,
    UserRole,
    Choice,
    Feedback,
    ScenarioEngine,
    UserProgress,
    explore_threshold_impact,
    calculate_status_at_threshold,
)

from .scoring import (
    ScoringEngine,
    ScoringResult,
    Achievement,
    AchievementType,
    ACHIEVEMENTS,
    calculate_level,
)

__all__ = [
    # Scenario Engine
    "Scenario",
    "ScenarioType",
    "DifficultyLevel",
    "UserRole",
    "Choice",
    "Feedback",
    "ScenarioEngine",
    "UserProgress",
    "explore_threshold_impact",
    "calculate_status_at_threshold",
    # Scoring
    "ScoringEngine",
    "ScoringResult",
    "Achievement",
    "AchievementType",
    "ACHIEVEMENTS",
    "calculate_level",
]
