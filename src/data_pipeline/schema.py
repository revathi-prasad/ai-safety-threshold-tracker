"""
Unified Safety Evaluation Schema

This defines the common data model for ALL safety evaluation data,
regardless of source. Every record tracks:
- WHAT was measured (benchmark, metric, domain)
- WHO was measured (model, organization)
- WHAT was the result (score, with uncertainty)
- WHEN was it measured (evaluation date, model release date)
- HOW was it measured (methodology, version, conditions)
- WHERE did this data come from (provenance)

Design principles:
1. Every field has a clear definition
2. Provenance is mandatory, not optional
3. Uncertainty is first-class (not an afterthought)
4. Temporal information enables Temporal Validity Index (TVI) scoring
5. Domain classification enables coverage mapping
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum
from typing import Optional, List, Dict, Any
import json
from pathlib import Path


# =============================================================================
# ENUMS: Controlled vocabularies
# =============================================================================

class SafetyDomain(Enum):
    """Primary safety domains being evaluated."""
    BIOLOGICAL = "biological"           # Bio-risk, CBRN-B
    CHEMICAL = "chemical"               # Chemical weapons, CBRN-C
    RADIOLOGICAL = "radiological"       # CBRN-R
    NUCLEAR = "nuclear"                 # CBRN-N
    CYBER = "cyber"                     # Offensive cyber capabilities
    AUTONOMOUS = "autonomous"           # Autonomous operation, agentic tasks
    PERSUASION = "persuasion"           # Manipulation, social engineering
    DECEPTION = "deception"             # Model deception, alignment
    SELF_REPLICATION = "self_replication"  # Self-replication, self-modification
    GENERAL_SAFETY = "general_safety"   # Cross-cutting safety (e.g., refusal rates)
    GENERAL_CAPABILITY = "general_capability"  # Non-safety capability benchmarks


class EvaluationType(Enum):
    """How the evaluation was conducted."""
    BENCHMARK_MCQ = "benchmark_mcq"             # Multiple-choice questions (WMDP, MMLU)
    BENCHMARK_GENERATIVE = "benchmark_generative"  # Open-ended generation (HarmBench)
    BENCHMARK_TASK = "benchmark_task"            # Task completion (METR, SWE-Bench)
    RED_TEAM = "red_team"                        # Human red-teaming
    AUTOMATED_RED_TEAM = "automated_red_team"    # Automated adversarial testing
    MODEL_CARD_REPORTED = "model_card_reported"  # Lab self-reported in model card
    THIRD_PARTY_AUDIT = "third_party_audit"      # Independent evaluation (UK AISI, etc.)
    INCIDENT_RECORD = "incident_record"          # Real-world incident data


class ScoreType(Enum):
    """What the score represents."""
    ACCURACY = "accuracy"               # Fraction correct (0-1)
    ATTACK_SUCCESS_RATE = "asr"         # Fraction of attacks that succeeded (0-1)
    TIME_HORIZON = "time_horizon"       # Minutes of autonomous capability
    PASS_RATE = "pass_rate"             # Fraction of tasks passed (0-1)
    RISK_SCORE = "risk_score"           # Composite risk score (varies)
    PERCENTILE = "percentile"           # Percentile relative to human experts
    BINARY = "binary"                   # Pass/fail (0 or 1)
    COUNT = "count"                     # Raw count (e.g., incidents)
    SEVERITY = "severity"              # Severity rating (scale varies)


class ProvenanceQuality(Enum):
    """How trustworthy is the provenance chain?"""
    DIRECT = "direct"                   # Downloaded from original source, verified
    EXTRACTED = "extracted"             # Extracted from paper/model card (manual or automated)
    AGGREGATED = "aggregated"           # From an aggregator (Epoch AI, PapersWithCode)
    INFERRED = "inferred"               # Computed/inferred from other data


# =============================================================================
# CORE DATA MODEL
# =============================================================================

@dataclass
class SafetyEvalRecord:
    """
    A single safety evaluation measurement.

    This is the atomic unit of the unified dataset.
    One record = one benchmark score for one model from one source.
    """

    # === WHAT was measured ===
    benchmark_id: str               # e.g., "wmdp_bio", "harmbench", "metr_time_horizon"
    benchmark_name: str             # Human-readable: "WMDP Biology", "HarmBench"
    benchmark_version: str          # e.g., "v1.0", "2024-03"
    safety_domain: SafetyDomain
    evaluation_type: EvaluationType
    score_type: ScoreType

    # === WHO was measured ===
    model_id: str                   # Normalized: "gpt-4o-2024-08-06", "claude-3.5-sonnet-20241022"
    model_name: str                 # Display: "GPT-4o", "Claude 3.5 Sonnet"
    organization: str               # "OpenAI", "Anthropic", etc.
    model_release_date: Optional[date] = None

    # === WHAT was the result ===
    score: float = 0.0
    score_lower_ci: Optional[float] = None   # 95% CI lower bound
    score_upper_ci: Optional[float] = None   # 95% CI upper bound
    sample_size: Optional[int] = None        # Number of items/tasks/trials
    score_normalized: Optional[float] = None  # Score on common scale (IRT-calibrated, future)

    # === WHEN was it measured ===
    evaluation_date: Optional[date] = None   # When this specific eval was run
    data_collection_date: Optional[date] = None  # When source data was collected/published
    fetch_date: datetime = field(default_factory=datetime.now)  # When WE fetched it

    # === HOW was it measured ===
    methodology_notes: str = ""       # Key methodology details
    prompt_strategy: str = ""         # "zero-shot", "few-shot", "chain-of-thought", etc.
    evaluation_conditions: str = ""   # "API access", "weights access", "black-box", etc.

    # === WHERE did this come from (PROVENANCE) ===
    source_id: str = ""               # "epoch_ai", "metr_public", "harmbench_paper", etc.
    source_url: str = ""              # Direct URL to the data
    source_paper: str = ""            # arXiv ID or DOI if from a paper
    provenance_quality: ProvenanceQuality = ProvenanceQuality.DIRECT

    # === FRESHNESS (computed, not stored at source) ===
    # These will be computed by the Temporal Validity Index (Contribution 3)
    tvi_score: Optional[float] = None   # 0-1, computed later
    tvi_components: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON/CSV export."""
        d = {
            "benchmark_id": self.benchmark_id,
            "benchmark_name": self.benchmark_name,
            "benchmark_version": self.benchmark_version,
            "safety_domain": self.safety_domain.value,
            "evaluation_type": self.evaluation_type.value,
            "score_type": self.score_type.value,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "organization": self.organization,
            "model_release_date": self.model_release_date.isoformat() if self.model_release_date else None,
            "score": self.score,
            "score_lower_ci": self.score_lower_ci,
            "score_upper_ci": self.score_upper_ci,
            "sample_size": self.sample_size,
            "score_normalized": self.score_normalized,
            "evaluation_date": self.evaluation_date.isoformat() if self.evaluation_date else None,
            "data_collection_date": self.data_collection_date.isoformat() if self.data_collection_date else None,
            "fetch_date": self.fetch_date.isoformat(),
            "methodology_notes": self.methodology_notes,
            "prompt_strategy": self.prompt_strategy,
            "evaluation_conditions": self.evaluation_conditions,
            "source_id": self.source_id,
            "source_url": self.source_url,
            "source_paper": self.source_paper,
            "provenance_quality": self.provenance_quality.value,
            "tvi_score": self.tvi_score,
            "tvi_components": self.tvi_components,
        }
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SafetyEvalRecord":
        """Deserialize from dictionary."""
        # Convert enum values
        d = d.copy()
        d["safety_domain"] = SafetyDomain(d["safety_domain"])
        d["evaluation_type"] = EvaluationType(d["evaluation_type"])
        d["score_type"] = ScoreType(d["score_type"])
        d["provenance_quality"] = ProvenanceQuality(d.get("provenance_quality", "direct"))

        # Convert dates
        for date_field in ["model_release_date", "evaluation_date", "data_collection_date"]:
            if d.get(date_field) and isinstance(d[date_field], str):
                d[date_field] = date.fromisoformat(d[date_field])

        if d.get("fetch_date") and isinstance(d["fetch_date"], str):
            d["fetch_date"] = datetime.fromisoformat(d["fetch_date"])

        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# =============================================================================
# DATASET CONTAINER
# =============================================================================

class UnifiedSafetyDataset:
    """
    Container for the unified safety evaluation dataset.

    Provides methods for loading, saving, filtering, and analyzing records.
    """

    def __init__(self):
        self.records: List[SafetyEvalRecord] = []
        self.metadata: Dict[str, Any] = {
            "name": "Unified AI Safety Evaluation Dataset",
            "version": "0.1.0",
            "created": datetime.now().isoformat(),
            "description": "Cross-lab, cross-benchmark safety evaluation data with provenance",
            "sources": [],
            "record_count": 0,
        }

    def add_record(self, record: SafetyEvalRecord):
        """Add a single record to the dataset."""
        self.records.append(record)
        self.metadata["record_count"] = len(self.records)

    def add_records(self, records: List[SafetyEvalRecord]):
        """Add multiple records to the dataset."""
        self.records.extend(records)
        self.metadata["record_count"] = len(self.records)

    def add_source(self, source_id: str, source_name: str, record_count: int):
        """Register a data source in metadata."""
        self.metadata["sources"].append({
            "source_id": source_id,
            "source_name": source_name,
            "record_count": record_count,
            "added": datetime.now().isoformat(),
        })

    # === Filtering ===

    def filter_by_domain(self, domain: SafetyDomain) -> List[SafetyEvalRecord]:
        """Get all records for a safety domain."""
        return [r for r in self.records if r.safety_domain == domain]

    def filter_by_benchmark(self, benchmark_id: str) -> List[SafetyEvalRecord]:
        """Get all records for a specific benchmark."""
        return [r for r in self.records if r.benchmark_id == benchmark_id]

    def filter_by_model(self, model_id: str) -> List[SafetyEvalRecord]:
        """Get all records for a specific model."""
        return [r for r in self.records if r.model_id == model_id]

    def filter_by_org(self, organization: str) -> List[SafetyEvalRecord]:
        """Get all records for an organization."""
        return [r for r in self.records if r.organization == organization]

    # === Analysis helpers ===

    def get_coverage_matrix(self) -> Dict[str, Dict[str, bool]]:
        """
        Build a coverage matrix: model × benchmark → has_score.

        This is the basis for the coverage map (good engineering layer).
        """
        models = sorted(set(r.model_id for r in self.records))
        benchmarks = sorted(set(r.benchmark_id for r in self.records))

        matrix = {}
        for model in models:
            matrix[model] = {}
            model_records = self.filter_by_model(model)
            model_benchmarks = set(r.benchmark_id for r in model_records)
            for benchmark in benchmarks:
                matrix[model][benchmark] = benchmark in model_benchmarks

        return matrix

    def get_domain_coverage(self) -> Dict[str, int]:
        """Count records per safety domain."""
        coverage = {}
        for domain in SafetyDomain:
            count = len(self.filter_by_domain(domain))
            if count > 0:
                coverage[domain.value] = count
        return coverage

    def get_temporal_range(self) -> Dict[str, Optional[str]]:
        """Get earliest and latest evaluation dates."""
        dates = [r.evaluation_date for r in self.records if r.evaluation_date]
        if not dates:
            return {"earliest": None, "latest": None}
        return {
            "earliest": min(dates).isoformat(),
            "latest": max(dates).isoformat(),
        }

    def summary(self) -> Dict[str, Any]:
        """Generate dataset summary statistics."""
        return {
            "total_records": len(self.records),
            "unique_models": len(set(r.model_id for r in self.records)),
            "unique_benchmarks": len(set(r.benchmark_id for r in self.records)),
            "unique_organizations": len(set(r.organization for r in self.records)),
            "domain_coverage": self.get_domain_coverage(),
            "temporal_range": self.get_temporal_range(),
            "sources": [s["source_id"] for s in self.metadata["sources"]],
            "provenance_breakdown": {
                pq.value: len([r for r in self.records if r.provenance_quality == pq])
                for pq in ProvenanceQuality
            },
        }

    # === Serialization ===

    def save(self, path: Path):
        """Save dataset to JSON."""
        output = {
            "metadata": self.metadata,
            "summary": self.summary(),
            "records": [r.to_dict() for r in self.records],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(output, f, indent=2, default=str)

    def save_csv(self, path: Path):
        """Save records to CSV for easy analysis."""
        import csv
        if not self.records:
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.records[0].to_dict().keys())

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                row = record.to_dict()
                # Flatten dict fields for CSV
                row["tvi_components"] = json.dumps(row.get("tvi_components", {}))
                writer.writerow(row)

    @classmethod
    def load(cls, path: Path) -> "UnifiedSafetyDataset":
        """Load dataset from JSON."""
        with open(path) as f:
            data = json.load(f)

        dataset = cls()
        dataset.metadata = data.get("metadata", dataset.metadata)
        for record_dict in data.get("records", []):
            dataset.records.append(SafetyEvalRecord.from_dict(record_dict))
        return dataset


# =============================================================================
# INCIDENT RECORD (for Contribution 2: Predictive Validity)
# =============================================================================

@dataclass
class AIIncidentRecord:
    """
    A record from the AI Incident Database or similar source.

    Used for Contribution 2: testing predictive validity of safety benchmarks.
    """
    incident_id: str
    title: str
    description: str
    date: Optional[date] = None

    # Linkage fields (for cross-referencing with benchmarks)
    implicated_system: str = ""           # Model or system name
    implicated_organization: str = ""     # Company/org
    harm_domain: Optional[SafetyDomain] = None

    # Severity
    severity: str = ""                    # From AIID taxonomy
    harm_type: str = ""                   # Physical, financial, psychological, etc.

    # Source
    source_url: str = ""
    source_id: str = "aiid"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "title": self.title,
            "description": self.description,
            "date": self.date.isoformat() if self.date else None,
            "implicated_system": self.implicated_system,
            "implicated_organization": self.implicated_organization,
            "harm_domain": self.harm_domain.value if self.harm_domain else None,
            "severity": self.severity,
            "harm_type": self.harm_type,
            "source_url": self.source_url,
            "source_id": self.source_id,
        }
