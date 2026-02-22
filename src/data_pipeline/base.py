"""
Base classes for data fetchers.

Each fetcher is responsible for:
1. Fetching data from a specific source
2. Parsing it into a standard format
3. Validating the data
4. Returning structured results
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
from enum import Enum
import json
from pathlib import Path


class FetchStatus(Enum):
    """Status of a fetch operation."""
    SUCCESS = "success"
    PARTIAL = "partial"          # Got some data but not all
    AUTH_REQUIRED = "auth_required"
    RATE_LIMITED = "rate_limited"
    NOT_FOUND = "not_found"
    PARSE_ERROR = "parse_error"
    NETWORK_ERROR = "network_error"


@dataclass
class FetchResult:
    """
    Result of a data fetch operation.

    Includes full provenance for reproducibility.
    """
    source_id: str
    status: FetchStatus

    # Data
    data: List[Dict[str, Any]] = field(default_factory=list)

    # Provenance (for reproducibility)
    fetch_timestamp: datetime = field(default_factory=datetime.now)
    source_url: str = ""
    method: str = ""  # "api", "scrape", "csv_download", "benchmark_run"

    # Metadata
    record_count: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "source_id": self.source_id,
            "status": self.status.value,
            "fetch_timestamp": self.fetch_timestamp.isoformat(),
            "source_url": self.source_url,
            "method": self.method,
            "record_count": self.record_count,
            "errors": self.errors,
            "warnings": self.warnings,
            "data": self.data
        }

    def save(self, path: Path):
        """Save result to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class DataFetcher(ABC):
    """
    Abstract base class for data fetchers.

    Each data source should have its own fetcher implementation.
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config

    @property
    @abstractmethod
    def source_id(self) -> str:
        """Unique identifier for this data source."""
        pass

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable name for this data source."""
        pass

    @property
    @abstractmethod
    def metrics_provided(self) -> List[str]:
        """List of metric IDs this fetcher can provide."""
        pass

    @abstractmethod
    def fetch(self) -> FetchResult:
        """
        Fetch data from the source.

        Returns a FetchResult with status, data, and provenance.
        """
        pass

    @abstractmethod
    def parse(self, raw_data: Any) -> List[Dict[str, Any]]:
        """
        Parse raw data into standardized format.

        Returns list of records, each with:
        - model_name: str
        - metric_id: str
        - value: float
        - source_url: str
        - confidence: str (high/medium/low/speculative)
        """
        pass

    def validate(self, records: List[Dict[str, Any]]) -> List[str]:
        """
        Validate parsed records.

        Returns list of validation errors (empty if valid).
        """
        errors = []
        required_fields = ["model_name", "metric_id", "value"]

        for i, record in enumerate(records):
            for field in required_fields:
                if field not in record:
                    errors.append(f"Record {i}: missing required field '{field}'")

            if "value" in record:
                try:
                    float(record["value"])
                except (ValueError, TypeError):
                    errors.append(f"Record {i}: 'value' must be numeric")

        return errors


# =============================================================================
# STANDARDIZED DATA RECORD FORMAT
# =============================================================================

@dataclass
class ModelMetricRecord:
    """
    A single metric measurement for a model.

    This is the standardized format that all fetchers produce.
    """
    model_name: str
    organization: str
    metric_id: str
    value: float

    # Provenance
    source_id: str
    source_url: str
    fetch_date: datetime

    # Confidence
    confidence: str = "medium"  # high, medium, low, speculative
    confidence_interval_low: Optional[float] = None
    confidence_interval_high: Optional[float] = None

    # Additional context
    notes: str = ""
    raw_value: Optional[str] = None  # Original value before parsing

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "organization": self.organization,
            "metric_id": self.metric_id,
            "value": self.value,
            "source_id": self.source_id,
            "source_url": self.source_url,
            "fetch_date": self.fetch_date.isoformat(),
            "confidence": self.confidence,
            "confidence_interval_low": self.confidence_interval_low,
            "confidence_interval_high": self.confidence_interval_high,
            "notes": self.notes,
            "raw_value": self.raw_value
        }
