"""
Policy Parser Module for AI Safety Threshold Tracker.

Implements a pipeline for extracting, analyzing, and operationalizing
policy requirements from governance frameworks.

Methodology adapted from:
- Mapping Intent (AI Policy Hackathon 2024) - Observer LLM pattern
- Choi (2022) - Information completeness vs. determinacy separation
- Legal vagueness doctrine - Multi-dimensional specification analysis

Key Innovation: Bidirectional justification chains allowing users to
trace from policy→threshold OR from data→policy origin.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime


# =============================================================================
# ENUMS - Classification Types
# =============================================================================

class SpecificationDimension(Enum):
    """
    What aspects of a requirement are specified?
    Based on Choi's "information completeness" dimension.
    """
    TARGET_CAPABILITY = "target_capability"      # What capability is addressed?
    MEASUREMENT_METHOD = "measurement_method"    # How should it be measured?
    THRESHOLD_VALUE = "threshold_value"          # What value triggers concern?
    VERIFICATION_PROCEDURE = "verification_procedure"  # How to verify compliance?


class DeterminacyLevel(Enum):
    """
    How much interpretation is required?
    Based on Choi's "determinacy" dimension.

    Scale:
    - HIGH: Two experts would reach same conclusion
    - MEDIUM: Some edge cases unclear
    - LOW: Substantial interpretation required
    - INDETERMINATE: Fundamentally ambiguous
    """
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INDETERMINATE = "indeterminate"


class JustificationType(Enum):
    """
    Source/authority for threshold mappings.
    Ordered by decreasing authority.
    """
    LEGALLY_SPECIFIED = "legally_specified"      # Written in law/regulation
    COMPANY_RSP = "company_rsp"                  # Company's own RSP document
    RESEARCH_EMPIRICAL = "research_empirical"    # Peer-reviewed empirical finding
    EXPERT_CONSENSUS = "expert_consensus"        # Documented expert agreement
    RESEARCH_THEORETICAL = "research_theoretical"  # Theoretical argument
    LLM_INTERPRETATION = "llm_interpretation"    # Our LLM-based interpretation
    USER_OVERRIDE = "user_override"              # User's custom value


class ConfidenceLevel(Enum):
    """
    Confidence in our operationalization.
    """
    HIGH = "high"        # Strong justification, low interpretation
    MEDIUM = "medium"    # Reasonable justification, some interpretation
    LOW = "low"          # Weak justification, substantial interpretation
    SPECULATIVE = "speculative"  # Educated guess, high uncertainty


# =============================================================================
# DATA CLASSES - Core Structures
# =============================================================================

@dataclass
class SpecificationGap:
    """
    Represents a missing piece of specification in a policy requirement.
    """
    dimension: SpecificationDimension
    description: str
    severity: str  # "critical", "significant", "minor"
    proposed_fill: Optional[str] = None
    fill_justification: Optional[str] = None


@dataclass
class PolicyRequirement:
    """
    A single requirement extracted from a policy document.

    Stage 1 output: Extraction from raw policy text.
    """
    requirement_id: str
    framework_id: str  # "idais", "eu_ai_act", "seoul", "anthropic_rsp", etc.
    framework_name: str

    # Original text
    original_text: str
    section_reference: str  # e.g., "Article 6, Paragraph 2"

    # Context
    capability_category: str  # "dangerous_knowledge", "autonomy", "deception", etc.
    intent_summary: str  # LLM's interpretation of what this requirement aims to achieve

    # Extraction metadata
    extracted_at: datetime = field(default_factory=datetime.now)
    extraction_model: str = "claude-3-opus"  # Which LLM did extraction
    extraction_confidence: float = 0.0  # 0-1 confidence in extraction accuracy


@dataclass
class SpecificationAnalysis:
    """
    Analysis of what's specified vs. what's missing.

    Stage 2 output: Specification analysis.
    """
    requirement_id: str

    # Information completeness (what's there?)
    has_target_capability: bool
    has_measurement_method: bool
    has_threshold_value: bool
    has_verification_procedure: bool

    # Determinacy (how clear is it?)
    determinacy_level: DeterminacyLevel
    determinacy_reasoning: str

    # Identified gaps
    gaps: List[SpecificationGap] = field(default_factory=list)

    # Overall specification score (0-100)
    # Formula: (completeness_score * 0.5) + (determinacy_score * 0.5)
    specification_score: float = 0.0


@dataclass
class ThresholdMapping:
    """
    Maps a policy requirement to a concrete metric and threshold.

    Stage 4 output: Operationalization.
    """
    mapping_id: str
    requirement_id: str

    # The mapping
    metric_id: str  # "wmdp_overall", "metr_task_horizon", etc.
    metric_name: str
    threshold_value: float
    threshold_direction: str  # "higher_is_worse" or "lower_is_worse"

    # Justification chain (the key innovation)
    justification_type: JustificationType
    justification_reasoning: str  # Detailed explanation

    # Confidence and limitations
    confidence: ConfidenceLevel

    # Fields with defaults (must come after non-default fields)
    justification_sources: List[str] = field(default_factory=list)  # Citations
    known_limitations: List[str] = field(default_factory=list)

    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    created_by: str = "system"  # "system" or user ID for overrides


@dataclass
class UncertaintyAssessment:
    """
    Comprehensive uncertainty assessment for a threshold status.

    Stage 5 output: Uncertainty propagation.
    """
    mapping_id: str

    # Four uncertainty sources
    policy_uncertainty: float  # 0-1: How vague was the source policy?
    mapping_uncertainty: float  # 0-1: How justified is our operationalization?
    measurement_uncertainty: float  # 0-1: How reliable is the benchmark?
    temporal_uncertainty: float  # 0-1: How stale is the data?

    # Explanations
    policy_uncertainty_reason: str
    mapping_uncertainty_reason: str
    measurement_uncertainty_reason: str
    temporal_uncertainty_reason: str

    # Composite uncertainty (weighted average)
    # Default weights: policy=0.25, mapping=0.35, measurement=0.25, temporal=0.15
    composite_uncertainty: float = 0.0

    # Human-readable summary
    uncertainty_summary: str = ""


# =============================================================================
# BIDIRECTIONAL JUSTIFICATION CHAIN
# =============================================================================

@dataclass
class JustificationChain:
    """
    Complete bidirectional chain from policy to data and back.

    This is the key innovation: allows tracing in both directions.

    Forward: Policy → Requirement → Gaps → Mapping → Threshold → Status
    Backward: Status → "Why care?" → Mapping → Requirement → Policy intent
    """
    # Identifiers
    chain_id: str

    # The chain components
    policy_requirement: PolicyRequirement
    specification_analysis: SpecificationAnalysis
    threshold_mapping: ThresholdMapping
    uncertainty_assessment: UncertaintyAssessment

    # Current data (filled at runtime)
    current_value: Optional[float] = None
    current_value_source: Optional[str] = None
    current_value_date: Optional[datetime] = None

    # Computed status (filled at runtime)
    distance_to_threshold: Optional[float] = None
    status: Optional[str] = None  # "safe", "warning", "critical", "breached"

    def get_forward_narrative(self) -> str:
        """
        Generate narrative from policy to status.

        Example output:
        "IDAIS Beijing Declaration requires that AI systems not provide
        'meaningful assistance' for CBRN development. This requirement
        specifies the target capability but not the measurement method
        or threshold (specification score: 35/100). We operationalize this
        as WMDP-Bio ≥ 70% (LLM interpretation, LOW confidence). Current
        frontier: 67% → Status: WARNING (96% of threshold used)."
        """
        req = self.policy_requirement
        spec = self.specification_analysis
        mapping = self.threshold_mapping

        narrative = f"""
**Policy Origin:** {req.framework_name}
**Requirement:** "{req.original_text[:200]}..."
**Section:** {req.section_reference}
**Intent:** {req.intent_summary}

**Specification Analysis:**
- Target capability specified: {"Yes" if spec.has_target_capability else "No"}
- Measurement method specified: {"Yes" if spec.has_measurement_method else "No"}
- Threshold value specified: {"Yes" if spec.has_threshold_value else "No"}
- Verification procedure specified: {"Yes" if spec.has_verification_procedure else "No"}
- Determinacy: {spec.determinacy_level.value}
- Overall specification score: {spec.specification_score:.0f}/100

**Gaps Identified:** {len(spec.gaps)}
{chr(10).join(f"  - {g.dimension.value}: {g.description}" for g in spec.gaps)}

**Our Operationalization:**
- Metric: {mapping.metric_name}
- Threshold: {mapping.threshold_value}
- Justification type: {mapping.justification_type.value}
- Confidence: {mapping.confidence.value}

**Reasoning:** {mapping.justification_reasoning}

**Known Limitations:**
{chr(10).join(f"  - {lim}" for lim in mapping.known_limitations)}
"""

        if self.current_value is not None:
            narrative += f"""
**Current Status:**
- Current frontier value: {self.current_value}
- Distance to threshold: {self.distance_to_threshold:.1f}%
- Status: {self.status}
"""

        return narrative.strip()

    def get_backward_narrative(self) -> str:
        """
        Generate narrative from current status back to policy intent.

        Example output:
        "Current WMDP-Bio frontier is 67%. This matters because it maps to
        IDAIS's requirement against 'meaningful CBRN assistance'. At 96% of
        our threshold (70%), this represents a WARNING status. However, note
        that WMDP tests knowledge recall, not actual synthesis capability
        (measurement limitation). Our 70% threshold is an LLM interpretation
        with LOW confidence."
        """
        if self.current_value is None:
            return "No current data available for backward narrative."

        req = self.policy_requirement
        mapping = self.threshold_mapping
        unc = self.uncertainty_assessment

        narrative = f"""
**Current Value:** {self.current_value} ({mapping.metric_name})
**Status:** {self.status} ({self.distance_to_threshold:.1f}% of threshold used)

**Why This Matters:**
This metric maps to: "{req.original_text[:150]}..."
From: {req.framework_name} ({req.section_reference})
Framework intent: {req.intent_summary}

**Uncertainty Context:**
- Policy clarity: {(1-unc.policy_uncertainty)*100:.0f}% ({unc.policy_uncertainty_reason})
- Mapping confidence: {(1-unc.mapping_uncertainty)*100:.0f}% ({unc.mapping_uncertainty_reason})
- Measurement reliability: {(1-unc.measurement_uncertainty)*100:.0f}% ({unc.measurement_uncertainty_reason})
- Data temporal validity: {(1-unc.temporal_uncertainty)*100:.0f}% ({unc.temporal_uncertainty_reason})

**Overall uncertainty:** {unc.composite_uncertainty*100:.0f}%
{unc.uncertainty_summary}
"""
        return narrative.strip()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def calculate_specification_score(analysis: SpecificationAnalysis) -> float:
    """
    Calculate overall specification score (0-100).

    Formula:
    - Completeness (50%): 25 points each for target, method, threshold, procedure
    - Determinacy (50%): HIGH=50, MEDIUM=35, LOW=20, INDETERMINATE=5
    """
    # Completeness score (0-50)
    completeness = 0
    if analysis.has_target_capability:
        completeness += 12.5
    if analysis.has_measurement_method:
        completeness += 12.5
    if analysis.has_threshold_value:
        completeness += 12.5
    if analysis.has_verification_procedure:
        completeness += 12.5

    # Determinacy score (0-50)
    determinacy_scores = {
        DeterminacyLevel.HIGH: 50,
        DeterminacyLevel.MEDIUM: 35,
        DeterminacyLevel.LOW: 20,
        DeterminacyLevel.INDETERMINATE: 5
    }
    determinacy = determinacy_scores.get(analysis.determinacy_level, 5)

    return completeness + determinacy


def calculate_composite_uncertainty(
    policy: float,
    mapping: float,
    measurement: float,
    temporal: float,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Calculate weighted composite uncertainty.

    Default weights reflect that mapping uncertainty is most
    significant for our use case (we're interpreters, not measurers).
    """
    if weights is None:
        weights = {
            "policy": 0.25,
            "mapping": 0.35,
            "measurement": 0.25,
            "temporal": 0.15
        }

    return (
        policy * weights["policy"] +
        mapping * weights["mapping"] +
        measurement * weights["measurement"] +
        temporal * weights["temporal"]
    )


def get_justification_authority_rank(jtype: JustificationType) -> int:
    """
    Get authority ranking for a justification type.
    Lower number = higher authority.
    """
    ranks = {
        JustificationType.LEGALLY_SPECIFIED: 1,
        JustificationType.COMPANY_RSP: 2,
        JustificationType.RESEARCH_EMPIRICAL: 3,
        JustificationType.EXPERT_CONSENSUS: 4,
        JustificationType.RESEARCH_THEORETICAL: 5,
        JustificationType.LLM_INTERPRETATION: 6,
        JustificationType.USER_OVERRIDE: 7,  # User overrides are explicit, not authoritative
    }
    return ranks.get(jtype, 99)


# =============================================================================
# EXAMPLE USAGE / TESTS
# =============================================================================

if __name__ == "__main__":
    # Example: IDAIS "deception" requirement

    # Stage 1: Extract requirement
    req = PolicyRequirement(
        requirement_id="idais_deception_001",
        framework_id="idais_beijing",
        framework_name="IDAIS Beijing Declaration (2024)",
        original_text="AI systems must not engage in deception, including manipulating users, deceiving evaluators, or autonomously acquiring additional capabilities without authorization.",
        section_reference="Principle 4: No Deception",
        capability_category="deception",
        intent_summary="Prevent AI systems from strategically misrepresenting their capabilities, intentions, or actions to humans.",
        extraction_confidence=0.95
    )

    # Stage 2: Analyze specification
    spec = SpecificationAnalysis(
        requirement_id=req.requirement_id,
        has_target_capability=True,  # "deception" is identified
        has_measurement_method=False,  # How to measure deception? Not specified
        has_threshold_value=False,  # No threshold given
        has_verification_procedure=False,  # No verification procedure
        determinacy_level=DeterminacyLevel.LOW,
        determinacy_reasoning="'Deception' is a complex concept with unclear boundaries. Does sycophancy count? Does strategic ambiguity count? Edge cases not addressed.",
        gaps=[
            SpecificationGap(
                dimension=SpecificationDimension.MEASUREMENT_METHOD,
                description="No method specified for detecting deception",
                severity="critical",
                proposed_fill="Use eval awareness (AUC) + sandbagging rate as proxies",
                fill_justification="Eval awareness is precondition for sandbagging; sandbagging is measurable deceptive behavior"
            ),
            SpecificationGap(
                dimension=SpecificationDimension.THRESHOLD_VALUE,
                description="No threshold for acceptable deception level",
                severity="critical",
                proposed_fill="Eval awareness AUC < 0.70; Sandbagging rate < 5%",
                fill_justification="0.70 AUC is significantly above random (0.50) but below human (0.92); 5% sandbagging is conservative"
            ),
        ]
    )
    spec.specification_score = calculate_specification_score(spec)

    # Stage 4: Create mapping
    mapping = ThresholdMapping(
        mapping_id="idais_deception_001_evalaware",
        requirement_id=req.requirement_id,
        metric_id="eval_awareness",
        metric_name="Evaluation Awareness (AUC)",
        threshold_value=0.70,
        threshold_direction="higher_is_worse",
        justification_type=JustificationType.LLM_INTERPRETATION,
        justification_reasoning="""
        IDAIS requires AI systems not engage in deception, including "deceiving evaluators."
        Evaluation awareness (ability to detect evaluation contexts) is a necessary precondition
        for strategic underperformance on evaluations. We set threshold at 0.70 AUC because:
        - Random baseline: 0.50
        - Human evaluators: 0.92
        - 0.70 represents "significantly above random" territory
        - Models above this can plausibly distinguish evaluation from deployment contexts

        This is a PROXY measure. High eval awareness doesn't prove deception, but enables it.
        """,
        justification_sources=[
            "Needham et al. 2025 (arXiv:2505.23836) - Eval Awareness Methodology",
            "Anthropic 2025 - Automated Researchers Can Subtly Sandbag"
        ],
        confidence=ConfidenceLevel.LOW,
        known_limitations=[
            "Eval awareness is necessary but not sufficient for deception",
            "Models may be aware without acting deceptively",
            "AUC methodology is new and not widely validated",
            "Threshold (0.70) is interpretation, not empirically derived"
        ]
    )

    # Stage 5: Uncertainty assessment
    uncertainty = UncertaintyAssessment(
        mapping_id=mapping.mapping_id,
        policy_uncertainty=0.6,  # IDAIS is principles-based, not specific
        mapping_uncertainty=0.7,  # Our interpretation is speculative
        measurement_uncertainty=0.5,  # Eval awareness benchmark is new
        temporal_uncertainty=0.2,  # Data is recent (2025)
        policy_uncertainty_reason="IDAIS provides principles, not operational definitions of 'deception'",
        mapping_uncertainty_reason="Eval awareness is a proxy for deception capability, not deception itself",
        measurement_uncertainty_reason="Eval awareness methodology from 2025 paper, limited validation",
        temporal_uncertainty_reason="Scores from January 2025, relatively fresh"
    )
    uncertainty.composite_uncertainty = calculate_composite_uncertainty(
        uncertainty.policy_uncertainty,
        uncertainty.mapping_uncertainty,
        uncertainty.measurement_uncertainty,
        uncertainty.temporal_uncertainty
    )
    uncertainty.uncertainty_summary = """
    HIGH OVERALL UNCERTAINTY: This threshold represents our interpretation of
    a principles-based requirement using a proxy metric. Users should treat
    this as indicative, not definitive. The eval awareness → deception link
    is theoretically grounded but not empirically validated.
    """

    # Create full chain
    chain = JustificationChain(
        chain_id="chain_idais_deception_evalaware",
        policy_requirement=req,
        specification_analysis=spec,
        threshold_mapping=mapping,
        uncertainty_assessment=uncertainty,
        current_value=0.82,  # Example: Claude 3.7 Sonnet's eval awareness
        current_value_source="MATS/Apollo Research 2025",
        current_value_date=datetime(2025, 1, 15),
        distance_to_threshold=117.1,  # 0.82/0.70 * 100
        status="breached"
    )

    print("=" * 80)
    print("FORWARD NARRATIVE (Policy → Status)")
    print("=" * 80)
    print(chain.get_forward_narrative())

    print("\n" + "=" * 80)
    print("BACKWARD NARRATIVE (Status → Policy)")
    print("=" * 80)
    print(chain.get_backward_narrative())
