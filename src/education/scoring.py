"""
Scoring System for Interactive Education

This module provides scoring and achievement tracking for the learning experience.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from datetime import datetime


class AchievementType(Enum):
    """Types of achievements users can earn"""
    FIRST_SCENARIO = "first_scenario"
    STREAK_3 = "streak_3"
    STREAK_5 = "streak_5"
    STREAK_10 = "streak_10"
    PERFECT_SCORE = "perfect_score"
    PATH_COMPLETE = "path_complete"
    ALL_INTRO = "all_intro"
    EXPLORER = "explorer"  # Completed all exploration scenarios
    ANALYST = "analyst"    # Completed all assessment scenarios
    DECISION_MAKER = "decision_maker"  # Completed all roleplay scenarios


@dataclass
class Achievement:
    """A single achievement"""
    achievement_type: AchievementType
    name: str
    description: str
    icon: str
    earned_at: Optional[str] = None


# Achievement definitions
ACHIEVEMENTS = {
    AchievementType.FIRST_SCENARIO: Achievement(
        achievement_type=AchievementType.FIRST_SCENARIO,
        name="First Steps",
        description="Complete your first scenario",
        icon="🎯"
    ),
    AchievementType.STREAK_3: Achievement(
        achievement_type=AchievementType.STREAK_3,
        name="On a Roll",
        description="Get 3 correct answers in a row",
        icon="🔥"
    ),
    AchievementType.STREAK_5: Achievement(
        achievement_type=AchievementType.STREAK_5,
        name="Hot Streak",
        description="Get 5 correct answers in a row",
        icon="🔥🔥"
    ),
    AchievementType.STREAK_10: Achievement(
        achievement_type=AchievementType.STREAK_10,
        name="Unstoppable",
        description="Get 10 correct answers in a row",
        icon="⚡"
    ),
    AchievementType.PERFECT_SCORE: Achievement(
        achievement_type=AchievementType.PERFECT_SCORE,
        name="Perfectionist",
        description="Complete a learning path with 100% score",
        icon="💯"
    ),
    AchievementType.PATH_COMPLETE: Achievement(
        achievement_type=AchievementType.PATH_COMPLETE,
        name="Graduate",
        description="Complete all scenarios in a learning path",
        icon="🎓"
    ),
    AchievementType.ALL_INTRO: Achievement(
        achievement_type=AchievementType.ALL_INTRO,
        name="Foundation Builder",
        description="Complete all intro-level scenarios",
        icon="🏗️"
    ),
    AchievementType.EXPLORER: Achievement(
        achievement_type=AchievementType.EXPLORER,
        name="Threshold Explorer",
        description="Complete all threshold exploration scenarios",
        icon="🔍"
    ),
    AchievementType.ANALYST: Achievement(
        achievement_type=AchievementType.ANALYST,
        name="Safety Analyst",
        description="Complete all assessment scenarios",
        icon="📊"
    ),
    AchievementType.DECISION_MAKER: Achievement(
        achievement_type=AchievementType.DECISION_MAKER,
        name="Decision Maker",
        description="Complete all roleplay scenarios",
        icon="⚖️"
    ),
}


@dataclass
class ScoringResult:
    """Result of scoring a user's answer"""
    base_score: float          # 0-1 for correct/incorrect
    time_bonus: float = 0.0    # Bonus for quick answer
    streak_bonus: float = 0.0  # Bonus for consecutive correct
    total_score: float = 0.0
    xp_earned: int = 0
    new_achievements: list[Achievement] = field(default_factory=list)


class ScoringEngine:
    """
    Scoring engine that calculates points, bonuses, and achievements.
    """

    # XP values
    BASE_XP = 100
    TIME_BONUS_MAX = 50
    STREAK_BONUS_PER = 10

    def __init__(self):
        self.user_achievements: dict[str, list[AchievementType]] = {}

    def calculate_score(
        self,
        is_correct: bool,
        partial_credit: float,
        time_taken_seconds: int,
        expected_time_seconds: int,
        current_streak: int,
        user_id: str = "default"
    ) -> ScoringResult:
        """
        Calculate the score for an answer.

        Args:
            is_correct: Whether the answer was correct
            partial_credit: Partial credit if not fully correct (0-1)
            time_taken_seconds: How long the user took
            expected_time_seconds: Expected time for this scenario
            current_streak: Current streak count
            user_id: User identifier

        Returns:
            ScoringResult with all scoring details
        """
        result = ScoringResult(base_score=0.0)

        # Base score
        if is_correct:
            result.base_score = 1.0
        elif partial_credit > 0:
            result.base_score = partial_credit
        else:
            result.base_score = 0.0

        # Time bonus (only if correct)
        if is_correct and time_taken_seconds < expected_time_seconds:
            time_ratio = 1 - (time_taken_seconds / expected_time_seconds)
            result.time_bonus = min(time_ratio, 0.5)  # Max 50% bonus

        # Streak bonus
        if is_correct and current_streak > 0:
            result.streak_bonus = min(current_streak * 0.05, 0.25)  # Max 25% bonus

        # Total score
        result.total_score = min(
            result.base_score + result.time_bonus + result.streak_bonus,
            1.5  # Cap at 150%
        )

        # XP calculation
        result.xp_earned = int(self.BASE_XP * result.total_score)

        # Check for achievements
        result.new_achievements = self._check_achievements(
            user_id,
            is_correct,
            current_streak
        )

        return result

    def _check_achievements(
        self,
        user_id: str,
        is_correct: bool,
        current_streak: int
    ) -> list[Achievement]:
        """Check and award any new achievements"""

        if user_id not in self.user_achievements:
            self.user_achievements[user_id] = []

        earned = self.user_achievements[user_id]
        new_achievements = []

        # First scenario
        if AchievementType.FIRST_SCENARIO not in earned:
            achievement = ACHIEVEMENTS[AchievementType.FIRST_SCENARIO]
            achievement.earned_at = datetime.now().isoformat()
            new_achievements.append(achievement)
            earned.append(AchievementType.FIRST_SCENARIO)

        # Streak achievements
        if is_correct:
            if current_streak >= 3 and AchievementType.STREAK_3 not in earned:
                achievement = ACHIEVEMENTS[AchievementType.STREAK_3]
                achievement.earned_at = datetime.now().isoformat()
                new_achievements.append(achievement)
                earned.append(AchievementType.STREAK_3)

            if current_streak >= 5 and AchievementType.STREAK_5 not in earned:
                achievement = ACHIEVEMENTS[AchievementType.STREAK_5]
                achievement.earned_at = datetime.now().isoformat()
                new_achievements.append(achievement)
                earned.append(AchievementType.STREAK_5)

            if current_streak >= 10 and AchievementType.STREAK_10 not in earned:
                achievement = ACHIEVEMENTS[AchievementType.STREAK_10]
                achievement.earned_at = datetime.now().isoformat()
                new_achievements.append(achievement)
                earned.append(AchievementType.STREAK_10)

        return new_achievements

    def get_user_achievements(self, user_id: str = "default") -> list[Achievement]:
        """Get all achievements for a user"""
        if user_id not in self.user_achievements:
            return []

        return [
            ACHIEVEMENTS[at]
            for at in self.user_achievements[user_id]
        ]


def calculate_level(total_xp: int) -> tuple[int, int, int]:
    """
    Calculate user level from total XP.

    Returns:
        (level, xp_for_current_level, xp_needed_for_next_level)
    """
    # Level thresholds (exponential growth)
    level = 1
    xp_remaining = total_xp
    xp_for_next = 500

    while xp_remaining >= xp_for_next:
        xp_remaining -= xp_for_next
        level += 1
        xp_for_next = int(xp_for_next * 1.5)

    return level, xp_remaining, xp_for_next


def format_time(seconds: int) -> str:
    """Format seconds as a readable time string"""
    if seconds < 60:
        return f"{seconds}s"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{minutes}m {secs}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{hours}h {minutes}m"
