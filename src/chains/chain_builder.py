"""
Chain Builder - Assembles JustificationChains from multiple data sources.

This is the core innovation: dynamic assembly of bidirectional traceability chains
that connect policy requirements to live model data with full transparency.

Usage:
    builder = ChainBuilder()
    chains = builder.build_all_chains()

    # Get chain for specific metric
    chain = builder.get_chain_for_metric("wmdp_bio")
    print(chain.get_forward_narrative())
    print(chain.get_backward_narrative())
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

# Import the policy parser data structures
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.policy_parser import (
    PolicyRequirement,
    SpecificationAnalysis,
    ThresholdMapping,
    UncertaintyAssessment,
    JustificationChain,
    JustificationType,
    ConfidenceLevel,
    DeterminacyLevel,
    SpecificationGap,
    SpecificationDimension,
)


class ChainAssemblyError(Exception):
    """Raised when chain assembly fails."""
    pass


@dataclass
class DataSources:
    """Container for all data sources used in chain assembly."""
    policy_requirements: Dict[str, Any] = field(default_factory=dict)
    expanded_metrics: Dict[str, Any] = field(default_factory=dict)
    regulatory_thresholds: Dict[str, Any] = field(default_factory=dict)
    company_cards: Dict[str, Any] = field(default_factory=dict)

    # Timestamps for temporal uncertainty
    data_timestamps: Dict[str, datetime] = field(default_factory=dict)


class ChainBuilder:
    """
    Builds JustificationChains by assembling data from multiple sources.

    The chain builder:
    1. Loads policy requirements (extracted from governance docs)
    2. Loads metric definitions and model data
    3. Loads regulatory thresholds (EU AI Act, etc.)
    4. Loads company safety cards (Anthropic RSP, OpenAI Preparedness)
    5. Assembles complete JustificationChains with live data
    6. Calculates uncertainty from all components
    """

    def __init__(self, data_dir: Optional[Path] = None):
        if data_dir is None:
            data_dir = Path(__file__).parent.parent.parent / "data"
        self.data_dir = Path(data_dir)

        self.sources = DataSources()
        self._chains: Dict[str, JustificationChain] = {}
        self._loaded = False

    def load_all_sources(self) -> None:
        """Load all data sources needed for chain assembly."""
        # Policy requirements
        req_path = self.data_dir / "policy_requirements" / "extracted_requirements.json"
        if req_path.exists():
            with open(req_path) as f:
                self.sources.policy_requirements = json.load(f)
            self.sources.data_timestamps["policy_requirements"] = datetime.fromtimestamp(
                req_path.stat().st_mtime
            )

        # Expanded metrics (definitions + model data)
        metrics_path = self.data_dir / "expanded_metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                self.sources.expanded_metrics = json.load(f)
            self.sources.data_timestamps["expanded_metrics"] = datetime.fromtimestamp(
                metrics_path.stat().st_mtime
            )

        # Regulatory thresholds
        reg_path = self.data_dir / "regulatory" / "eu_ai_act_thresholds.json"
        if reg_path.exists():
            with open(reg_path) as f:
                self.sources.regulatory_thresholds = json.load(f)
            self.sources.data_timestamps["regulatory"] = datetime.fromtimestamp(
                reg_path.stat().st_mtime
            )

        # Company cards
        cards_dir = self.data_dir / "company_cards"
        if cards_dir.exists():
            for card_file in cards_dir.glob("*.json"):
                with open(card_file) as f:
                    self.sources.company_cards[card_file.stem] = json.load(f)

        self._loaded = True

    def _ensure_loaded(self) -> None:
        """Ensure data sources are loaded."""
        if not self._loaded:
            self.load_all_sources()

    def _parse_justification_type(self, jtype_str: str) -> JustificationType:
        """Parse justification type string to enum."""
        # Normalize to uppercase for comparison
        jtype_upper = jtype_str.upper() if jtype_str else ""
        mapping = {
            "LEGALLY_SPECIFIED": JustificationType.LEGALLY_SPECIFIED,
            "COMPANY_RSP": JustificationType.COMPANY_RSP,
            "RESEARCH_EMPIRICAL": JustificationType.RESEARCH_EMPIRICAL,
            "EXPERT_CONSENSUS": JustificationType.EXPERT_CONSENSUS,
            "RESEARCH_THEORETICAL": JustificationType.RESEARCH_THEORETICAL,
            "LLM_INTERPRETATION": JustificationType.LLM_INTERPRETATION,
            "USER_OVERRIDE": JustificationType.USER_OVERRIDE,
            # Handle legacy/alternate names
            "BENCHMARK_BASELINE": JustificationType.RESEARCH_EMPIRICAL,
        }
        return mapping.get(jtype_upper, JustificationType.LLM_INTERPRETATION)

    def _parse_confidence_level(self, conf_str: str) -> ConfidenceLevel:
        """Parse confidence level string to enum."""
        mapping = {
            "HIGH": ConfidenceLevel.HIGH,
            "MEDIUM": ConfidenceLevel.MEDIUM,
            "LOW": ConfidenceLevel.LOW,
        }
        return mapping.get(conf_str.upper(), ConfidenceLevel.LOW)

    def _parse_determinacy_level(self, det_str: str) -> DeterminacyLevel:
        """Parse determinacy level string to enum."""
        mapping = {
            "high": DeterminacyLevel.HIGH,
            "medium": DeterminacyLevel.MEDIUM,
            "low": DeterminacyLevel.LOW,
            "indeterminate": DeterminacyLevel.INDETERMINATE,
        }
        return mapping.get(det_str.lower(), DeterminacyLevel.LOW)

    def _parse_gap_dimension(self, dim_str: str) -> SpecificationDimension:
        """Parse gap dimension string to enum."""
        mapping = {
            "target_capability": SpecificationDimension.TARGET_CAPABILITY,
            "measurement_method": SpecificationDimension.MEASUREMENT_METHOD,
            "threshold_value": SpecificationDimension.THRESHOLD_VALUE,
            "verification_procedure": SpecificationDimension.VERIFICATION_PROCEDURE,
        }
        return mapping.get(dim_str.lower(), SpecificationDimension.THRESHOLD_VALUE)

    def _build_policy_requirement(self, req_data: Dict) -> PolicyRequirement:
        """Build PolicyRequirement from JSON data."""
        return PolicyRequirement(
            requirement_id=req_data.get("requirement_id", ""),
            framework_id=req_data.get("framework_id", req_data.get("framework_name", "").lower().replace(" ", "_")),
            framework_name=req_data.get("framework_name", ""),
            original_text=req_data.get("original_text", ""),
            section_reference=req_data.get("section_reference", ""),
            capability_category=req_data.get("capability_category", ""),
            intent_summary=req_data.get("intent_summary", ""),
            extraction_confidence=req_data.get("extraction_confidence", 0.8),
        )

    def _build_specification_analysis(self, req_data: Dict) -> SpecificationAnalysis:
        """Build SpecificationAnalysis from JSON data."""
        spec_data = req_data.get("specification_analysis", {})

        # Parse gaps
        gaps = []
        for gap_data in spec_data.get("gaps", []):
            gaps.append(SpecificationGap(
                dimension=self._parse_gap_dimension(gap_data.get("dimension", "")),
                description=gap_data.get("description", ""),
                severity=gap_data.get("severity", "medium"),
                proposed_fill=gap_data.get("our_interpretation", ""),
                fill_justification=gap_data.get("justification", ""),
            ))

        return SpecificationAnalysis(
            requirement_id=req_data.get("requirement_id", ""),
            has_target_capability=spec_data.get("has_target_capability", False),
            has_measurement_method=spec_data.get("has_measurement_method", False),
            has_threshold_value=spec_data.get("has_threshold_value", False),
            has_verification_procedure=spec_data.get("has_verification_procedure", False),
            determinacy_level=self._parse_determinacy_level(
                spec_data.get("determinacy_level", "low")
            ),
            determinacy_reasoning=spec_data.get("determinacy_reasoning", "Reasoning not provided"),
            gaps=gaps,
            specification_score=spec_data.get("specification_score", 0),
        )

    def _build_threshold_mapping(self, mapping_data: Dict, req_id: str) -> ThresholdMapping:
        """Build ThresholdMapping from JSON data."""
        return ThresholdMapping(
            mapping_id=f"{req_id}_{mapping_data.get('metric_id', '')}",
            requirement_id=req_id,
            metric_id=mapping_data.get("metric_id", ""),
            metric_name=mapping_data.get("metric_name", ""),
            threshold_value=mapping_data.get("threshold_value", 0),
            threshold_direction=mapping_data.get("threshold_direction", "higher_is_worse"),
            justification_type=self._parse_justification_type(
                mapping_data.get("justification_type", "LLM_INTERPRETATION")
            ),
            justification_reasoning=mapping_data.get("justification_reasoning", ""),
            confidence=self._parse_confidence_level(
                mapping_data.get("confidence", "LOW")
            ),
            justification_sources=mapping_data.get("justification_sources", []),
            known_limitations=mapping_data.get("known_limitations", []),
        )

    def _calculate_uncertainty(
        self,
        spec_analysis: SpecificationAnalysis,
        mapping: ThresholdMapping,
        metric_def: Dict,
    ) -> UncertaintyAssessment:
        """Calculate 4-component uncertainty assessment."""

        # Policy uncertainty: Based on specification score
        policy_uncertainty = 1 - (spec_analysis.specification_score / 100)

        # Mapping uncertainty: Based on justification type
        jtype_uncertainties = {
            JustificationType.LEGALLY_SPECIFIED: 0.1,
            JustificationType.COMPANY_RSP: 0.3,
            JustificationType.RESEARCH_EMPIRICAL: 0.4,
            JustificationType.EXPERT_CONSENSUS: 0.5,
            JustificationType.RESEARCH_THEORETICAL: 0.6,
            JustificationType.LLM_INTERPRETATION: 0.8,
            JustificationType.USER_OVERRIDE: 0.7,
        }
        mapping_uncertainty = jtype_uncertainties.get(mapping.justification_type, 0.8)

        # Measurement uncertainty: Based on data availability
        data_avail = metric_def.get("data_availability", "limited")
        measurement_uncertainties = {
            "high": 0.2,
            "medium": 0.4,
            "limited": 0.6,
            "research only": 0.8,
        }
        measurement_uncertainty = measurement_uncertainties.get(data_avail, 0.5)

        # Temporal uncertainty: Based on data temporal validity
        metrics_ts = self.sources.data_timestamps.get("expanded_metrics")
        if metrics_ts:
            days_old = (datetime.now() - metrics_ts).days
            temporal_uncertainty = min(0.8, days_old / 365)  # Max out at ~1 year old
        else:
            temporal_uncertainty = 0.5  # Unknown temporal validity

        # Composite (weighted average)
        composite = (
            policy_uncertainty * 0.25 +
            mapping_uncertainty * 0.35 +
            measurement_uncertainty * 0.25 +
            temporal_uncertainty * 0.15
        )

        return UncertaintyAssessment(
            mapping_id=mapping.mapping_id,
            policy_uncertainty=policy_uncertainty,
            policy_uncertainty_reason=f"Specification score: {spec_analysis.specification_score:.0f}/100",
            mapping_uncertainty=mapping_uncertainty,
            mapping_uncertainty_reason=f"Justification type: {mapping.justification_type.value}",
            measurement_uncertainty=measurement_uncertainty,
            measurement_uncertainty_reason=f"Data availability: {data_avail}",
            temporal_uncertainty=temporal_uncertainty,
            temporal_uncertainty_reason=f"Data age: {days_old if metrics_ts else 'unknown'} days",
            composite_uncertainty=composite,
            uncertainty_summary=f"Overall confidence: {(1-composite)*100:.0f}%",
        )

    def _get_live_value(self, metric_id: str, model_name: Optional[str] = None) -> Dict:
        """Get live value for a metric from model data."""
        model_data = self.sources.expanded_metrics.get("model_data", [])

        if model_name:
            # Get specific model
            for model in model_data:
                if model.get("name") == model_name:
                    if metric_id in model.get("metrics", {}):
                        return {
                            "value": model["metrics"][metric_id],
                            "model": model_name,
                            "source": model.get("sources", {}).get(metric_id, "Unknown"),
                        }
            return {}

        # Get frontier (highest/most concerning value)
        metrics_defs = self.sources.expanded_metrics.get("metrics_definitions", {})
        metric_def = metrics_defs.get(metric_id, {})
        higher_is_worse = metric_def.get("higher_is_worse", True)

        best_model = None
        best_value = None

        for model in model_data:
            if metric_id in model.get("metrics", {}):
                value = model["metrics"][metric_id]
                if best_value is None:
                    best_value = value
                    best_model = model["name"]
                elif higher_is_worse and value > best_value:
                    best_value = value
                    best_model = model["name"]
                elif not higher_is_worse and value < best_value:
                    best_value = value
                    best_model = model["name"]

        if best_value is not None:
            return {
                "value": best_value,
                "model": best_model,
                "source": "Frontier model",
            }
        return {}

    def build_chain(
        self,
        req_data: Dict,
        mapping_data: Dict,
        model_name: Optional[str] = None,
    ) -> JustificationChain:
        """Build a single JustificationChain from requirement and mapping data."""
        self._ensure_loaded()

        req_id = req_data.get("requirement_id", "")
        metric_id = mapping_data.get("metric_id", "")

        # Build components
        policy_req = self._build_policy_requirement(req_data)
        spec_analysis = self._build_specification_analysis(req_data)
        threshold_mapping = self._build_threshold_mapping(mapping_data, req_id)

        # Get metric definition
        metrics_defs = self.sources.expanded_metrics.get("metrics_definitions", {})
        metric_def = metrics_defs.get(metric_id, {})

        # Calculate uncertainty
        uncertainty = self._calculate_uncertainty(spec_analysis, threshold_mapping, metric_def)

        # Build chain
        chain = JustificationChain(
            chain_id=f"{req_id}_{metric_id}",
            policy_requirement=policy_req,
            specification_analysis=spec_analysis,
            threshold_mapping=threshold_mapping,
            uncertainty_assessment=uncertainty,
        )

        # Add live data
        live_data = self._get_live_value(metric_id, model_name)
        if live_data:
            chain.current_value = live_data["value"]
            chain.current_value_source = live_data.get("source", "Unknown")
            chain.current_value_date = self.sources.data_timestamps.get("expanded_metrics")

            # Calculate status
            threshold = threshold_mapping.threshold_value
            higher_is_worse = metric_def.get("higher_is_worse", True)

            if higher_is_worse:
                distance_pct = (live_data["value"] / threshold) * 100 if threshold else 0
                if live_data["value"] >= threshold:
                    chain.status = "critical"
                elif live_data["value"] >= threshold * 0.7:
                    chain.status = "warning"
                else:
                    chain.status = "safe"
            else:
                distance_pct = (threshold / live_data["value"]) * 100 if live_data["value"] else 0
                if live_data["value"] <= threshold:
                    chain.status = "critical"
                elif live_data["value"] <= threshold * 1.3:
                    chain.status = "warning"
                else:
                    chain.status = "safe"

            chain.distance_to_threshold = distance_pct

        return chain

    def build_all_chains(self, model_name: Optional[str] = None) -> List[JustificationChain]:
        """Build all chains from policy requirements."""
        self._ensure_loaded()

        chains = []
        requirements = self.sources.policy_requirements.get("requirements", [])

        for req_data in requirements:
            for mapping_data in req_data.get("mappings", []):
                try:
                    chain = self.build_chain(req_data, mapping_data, model_name)
                    chains.append(chain)

                    # Cache by metric_id
                    metric_id = mapping_data.get("metric_id", "")
                    self._chains[metric_id] = chain
                except Exception as e:
                    print(f"Warning: Failed to build chain for {req_data.get('requirement_id')}: {e}")

        return chains

    def get_chain_for_metric(
        self,
        metric_id: str,
        model_name: Optional[str] = None,
    ) -> Optional[JustificationChain]:
        """Get the JustificationChain for a specific metric."""
        self._ensure_loaded()

        # Check cache
        if metric_id in self._chains and model_name is None:
            return self._chains[metric_id]

        # Build on demand
        requirements = self.sources.policy_requirements.get("requirements", [])

        for req_data in requirements:
            for mapping_data in req_data.get("mappings", []):
                if mapping_data.get("metric_id") == metric_id:
                    chain = self.build_chain(req_data, mapping_data, model_name)
                    self._chains[metric_id] = chain
                    return chain

        return None

    def get_chains_for_model(self, model_name: str) -> List[JustificationChain]:
        """Get all chains with data for a specific model."""
        return self.build_all_chains(model_name)

    def get_chains_by_framework(self, framework_name: str) -> List[JustificationChain]:
        """Get all chains from a specific policy framework."""
        self._ensure_loaded()

        chains = []
        requirements = self.sources.policy_requirements.get("requirements", [])

        for req_data in requirements:
            if framework_name.lower() in req_data.get("framework_name", "").lower():
                for mapping_data in req_data.get("mappings", []):
                    chain = self.build_chain(req_data, mapping_data)
                    chains.append(chain)

        return chains

    def get_summary_stats(self) -> Dict:
        """Get summary statistics about the chain data."""
        self._ensure_loaded()

        chains = self.build_all_chains()

        # Count by justification type
        jtype_counts = {}
        confidence_counts = {}
        status_counts = {"safe": 0, "warning": 0, "critical": 0, "unknown": 0}

        for chain in chains:
            jtype = chain.threshold_mapping.justification_type.value
            jtype_counts[jtype] = jtype_counts.get(jtype, 0) + 1

            conf = chain.threshold_mapping.confidence.value
            confidence_counts[conf] = confidence_counts.get(conf, 0) + 1

            status = chain.status or "unknown"
            status_counts[status] = status_counts.get(status, 0) + 1

        # Average uncertainty
        avg_uncertainty = sum(c.uncertainty_assessment.composite_uncertainty for c in chains) / len(chains) if chains else 0

        return {
            "total_chains": len(chains),
            "by_justification_type": jtype_counts,
            "by_confidence": confidence_counts,
            "by_status": status_counts,
            "average_uncertainty": avg_uncertainty,
            "data_sources_loaded": list(self.sources.data_timestamps.keys()),
        }


if __name__ == "__main__":
    print("Testing Chain Builder...")
    print("=" * 60)

    builder = ChainBuilder()

    # Build all chains
    chains = builder.build_all_chains()
    print(f"\nBuilt {len(chains)} chains")

    # Show summary
    stats = builder.get_summary_stats()
    print(f"\nSummary:")
    print(f"  By justification type: {stats['by_justification_type']}")
    print(f"  By confidence: {stats['by_confidence']}")
    print(f"  By status: {stats['by_status']}")
    print(f"  Average uncertainty: {stats['average_uncertainty']:.2%}")

    # Show one chain's narratives
    if chains:
        print(f"\n{'='*60}")
        print("Sample Chain - Forward Narrative:")
        print("=" * 60)
        print(chains[0].get_forward_narrative())

        print(f"\n{'='*60}")
        print("Sample Chain - Backward Narrative:")
        print("=" * 60)
        print(chains[0].get_backward_narrative())
