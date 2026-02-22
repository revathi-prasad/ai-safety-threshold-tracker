"""
Epoch AI Compute Database Fetcher - ACTUAL WORKING CODE

Fetches training compute estimates from Epoch AI's public CSV.
No API key required.

Usage:
    from data_pipeline.fetchers.epoch_ai_fetcher import EpochAIFetcher

    fetcher = EpochAIFetcher()
    result = fetcher.fetch()
"""

import csv
import io
from datetime import datetime
from typing import List, Dict, Any
from pathlib import Path
import urllib.request
import urllib.error

import sys
sys.path.append(str(Path(__file__).parent.parent))
from base import DataFetcher, FetchResult, FetchStatus


class EpochAIFetcher(DataFetcher):
    """
    Fetches training compute data from Epoch AI's Notable AI Models database.

    Source: https://epoch.ai/data/notable-ai-models
    Auth: None required (public CSV download)
    Metrics: training_compute
    """

    # Direct CSV download URL
    CSV_URL = "https://epoch.ai/data/epochdb/notable_ai_models.csv"

    @property
    def source_id(self) -> str:
        return "epoch_ai"

    @property
    def source_name(self) -> str:
        return "Epoch AI Notable AI Models"

    @property
    def metrics_provided(self) -> List[str]:
        return ["training_compute"]

    def fetch(self) -> FetchResult:
        """Fetch and parse the Epoch AI CSV."""
        try:
            req = urllib.request.Request(
                self.CSV_URL,
                headers={"User-Agent": "AI-Safety-Tracker/1.0 (research project)"}
            )

            with urllib.request.urlopen(req, timeout=60) as response:
                csv_content = response.read().decode("utf-8")

            # Parse CSV
            raw_data = list(csv.DictReader(io.StringIO(csv_content)))

            # Filter for frontier models (recent, high compute)
            records = self.parse(raw_data)

            return FetchResult(
                source_id=self.source_id,
                status=FetchStatus.SUCCESS,
                data=records,
                source_url=self.CSV_URL,
                method="csv_download",
                record_count=len(records)
            )

        except urllib.error.URLError as e:
            return FetchResult(
                source_id=self.source_id,
                status=FetchStatus.NETWORK_ERROR,
                errors=[f"Network error: {str(e)}"]
            )
        except Exception as e:
            return FetchResult(
                source_id=self.source_id,
                status=FetchStatus.PARSE_ERROR,
                errors=[f"Error: {str(e)}"]
            )

    def parse(self, raw_data: List[Dict]) -> List[Dict[str, Any]]:
        """Parse CSV rows into standardized format."""
        records = []

        # Models we care about (frontier models)
        target_models = {
            "gpt-4", "gpt-4o", "gpt-5", "claude-3", "claude-4",
            "gemini", "llama-3", "deepseek", "o1", "o3"
        }

        for row in raw_data:
            model_name = row.get("System", row.get("Model", ""))

            # Filter for relevant models
            if not any(t in model_name.lower() for t in target_models):
                continue

            # Get training compute
            compute_str = row.get("Training compute (FLOP)", "")
            if not compute_str:
                continue

            try:
                # Parse scientific notation
                compute = float(compute_str)
            except ValueError:
                continue

            # Get confidence level from Epoch
            confidence = row.get("Confidence", "medium").lower()
            if confidence not in ["high", "medium", "low", "speculative"]:
                confidence = "medium"

            records.append({
                "model_name": model_name,
                "organization": row.get("Organization", "Unknown"),
                "metric_id": "training_compute",
                "value": compute,
                "source_id": self.source_id,
                "source_url": self.CSV_URL,
                "fetch_date": datetime.now().isoformat(),
                "confidence": confidence,
                "notes": f"Epoch AI estimate: {row.get('Notability', '')}"
            })

        return records


if __name__ == "__main__":
    print("Fetching Epoch AI compute data...")
    print("=" * 60)

    fetcher = EpochAIFetcher()
    result = fetcher.fetch()

    print(f"Status: {result.status.value}")
    print(f"Records: {result.record_count}")

    if result.data:
        print("\nFrontier models found:")
        for r in sorted(result.data, key=lambda x: x["value"], reverse=True)[:10]:
            print(f"  {r['model_name']}: {r['value']:.2e} FLOP")
