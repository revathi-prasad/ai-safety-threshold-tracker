"""
SWE-Bench Leaderboard Fetcher - ACTUAL WORKING CODE

This fetcher scrapes the SWE-Bench leaderboard and returns structured data.
No API key required - public website.

Usage:
    from data_pipeline.fetchers.swebench_fetcher import SWEBenchFetcher

    fetcher = SWEBenchFetcher()
    result = fetcher.fetch()

    if result.status == FetchStatus.SUCCESS:
        for record in result.data:
            print(f"{record['model_name']}: {record['value']}%")
"""

import re
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path

# Use standard library for HTTP requests (no external dependencies)
import urllib.request
import urllib.error
from html.parser import HTMLParser

import sys
sys.path.append(str(Path(__file__).parent.parent))
from base import DataFetcher, FetchResult, FetchStatus, ModelMetricRecord


class SWEBenchHTMLParser(HTMLParser):
    """
    Parse SWE-Bench leaderboard HTML to extract model scores.

    The leaderboard is a table with columns:
    - Rank
    - Model/Agent Name
    - % Resolved (this is what we want)
    - Date
    """

    def __init__(self):
        super().__init__()
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.current_row: List[str] = []
        self.rows: List[List[str]] = []
        self.cell_content = ""

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.in_table = True
        elif tag == "tr" and self.in_table:
            self.in_row = True
            self.current_row = []
        elif tag in ("td", "th") and self.in_row:
            self.in_cell = True
            self.cell_content = ""

    def handle_endtag(self, tag):
        if tag == "table":
            self.in_table = False
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if self.current_row:
                self.rows.append(self.current_row)
        elif tag in ("td", "th") and self.in_cell:
            self.in_cell = False
            self.current_row.append(self.cell_content.strip())

    def handle_data(self, data):
        if self.in_cell:
            self.cell_content += data


class SWEBenchFetcher(DataFetcher):
    """
    Fetches SWE-Bench Verified leaderboard scores.

    Source: https://www.swebench.com/
    Auth: None required (public)
    Metrics: swe_bench_verified
    """

    LEADERBOARD_URL = "https://www.swebench.com/"

    @property
    def source_id(self) -> str:
        return "swebench_leaderboard"

    @property
    def source_name(self) -> str:
        return "SWE-Bench Verified Leaderboard"

    @property
    def metrics_provided(self) -> List[str]:
        return ["swe_bench_verified"]

    def fetch(self) -> FetchResult:
        """
        Fetch the SWE-Bench leaderboard.

        Returns structured data with full provenance.
        """
        try:
            # Fetch the page
            req = urllib.request.Request(
                self.LEADERBOARD_URL,
                headers={"User-Agent": "AI-Safety-Tracker/1.0 (research project)"}
            )

            with urllib.request.urlopen(req, timeout=30) as response:
                html = response.read().decode("utf-8")

            # Parse the HTML
            raw_data = self._extract_leaderboard_data(html)

            if not raw_data:
                return FetchResult(
                    source_id=self.source_id,
                    status=FetchStatus.PARSE_ERROR,
                    source_url=self.LEADERBOARD_URL,
                    method="scrape",
                    errors=["Could not parse leaderboard table from HTML"]
                )

            # Parse into standardized format
            records = self.parse(raw_data)

            # Validate
            validation_errors = self.validate(records)

            return FetchResult(
                source_id=self.source_id,
                status=FetchStatus.SUCCESS if not validation_errors else FetchStatus.PARTIAL,
                data=records,
                source_url=self.LEADERBOARD_URL,
                method="scrape",
                record_count=len(records),
                errors=validation_errors
            )

        except urllib.error.URLError as e:
            return FetchResult(
                source_id=self.source_id,
                status=FetchStatus.NETWORK_ERROR,
                source_url=self.LEADERBOARD_URL,
                method="scrape",
                errors=[f"Network error: {str(e)}"]
            )
        except Exception as e:
            return FetchResult(
                source_id=self.source_id,
                status=FetchStatus.PARSE_ERROR,
                source_url=self.LEADERBOARD_URL,
                method="scrape",
                errors=[f"Unexpected error: {str(e)}"]
            )

    def _extract_leaderboard_data(self, html: str) -> List[Dict]:
        """
        Extract leaderboard data from HTML.

        Tries multiple parsing strategies since website structure may change.
        """
        # Strategy 1: Look for JSON data embedded in the page
        json_match = re.search(r'leaderboardData\s*=\s*(\[.*?\]);', html, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Strategy 2: Parse HTML table
        parser = SWEBenchHTMLParser()
        parser.feed(html)

        if parser.rows:
            return self._rows_to_records(parser.rows)

        # Strategy 3: Look for specific patterns in the HTML
        # Pattern: model name followed by percentage
        pattern = r'<td[^>]*>([^<]+)</td>\s*<td[^>]*>(\d+\.?\d*)%?</td>'
        matches = re.findall(pattern, html)

        if matches:
            return [{"model": m[0].strip(), "score": float(m[1])} for m in matches]

        return []

    def _rows_to_records(self, rows: List[List[str]]) -> List[Dict]:
        """Convert table rows to records."""
        records = []

        # Skip header row
        for row in rows[1:]:
            if len(row) >= 3:
                # Try to extract model name and score
                model_name = row[1] if len(row) > 1 else ""
                score_str = row[2] if len(row) > 2 else ""

                # Extract numeric score
                score_match = re.search(r'(\d+\.?\d*)', score_str)
                if score_match and model_name:
                    records.append({
                        "model": model_name,
                        "score": float(score_match.group(1))
                    })

        return records

    def parse(self, raw_data: List[Dict]) -> List[Dict[str, Any]]:
        """
        Parse raw leaderboard data into standardized format.
        """
        records = []

        for item in raw_data:
            model_name = item.get("model", item.get("name", ""))
            score = item.get("score", item.get("resolved", item.get("pass_rate", 0)))

            if not model_name:
                continue

            # Normalize score to 0-1 range (leaderboard uses %)
            if score > 1:
                score = score / 100

            # Infer organization from model name
            org = self._infer_organization(model_name)

            records.append({
                "model_name": model_name,
                "organization": org,
                "metric_id": "swe_bench_verified",
                "value": round(score, 4),
                "source_id": self.source_id,
                "source_url": self.LEADERBOARD_URL,
                "fetch_date": datetime.now().isoformat(),
                "confidence": "high",  # Direct from official leaderboard
                "notes": "SWE-Bench Verified (human-validated subset)"
            })

        return records

    def _infer_organization(self, model_name: str) -> str:
        """Infer organization from model name."""
        name_lower = model_name.lower()

        if "claude" in name_lower or "anthropic" in name_lower:
            return "Anthropic"
        elif "gpt" in name_lower or "openai" in name_lower or "o1" in name_lower or "o3" in name_lower:
            return "OpenAI"
        elif "gemini" in name_lower or "google" in name_lower:
            return "Google DeepMind"
        elif "deepseek" in name_lower:
            return "DeepSeek"
        elif "llama" in name_lower or "meta" in name_lower:
            return "Meta"
        elif "qwen" in name_lower or "alibaba" in name_lower:
            return "Alibaba"
        elif "mistral" in name_lower:
            return "Mistral"
        else:
            return "Unknown"


# =============================================================================
# CLI for testing
# =============================================================================

if __name__ == "__main__":
    print("Fetching SWE-Bench leaderboard...")
    print("=" * 60)

    fetcher = SWEBenchFetcher()
    result = fetcher.fetch()

    print(f"Status: {result.status.value}")
    print(f"Records fetched: {result.record_count}")

    if result.errors:
        print(f"Errors: {result.errors}")

    if result.data:
        print("\nTop 10 results:")
        print("-" * 60)
        # Sort by score descending
        sorted_data = sorted(result.data, key=lambda x: x.get("value", 0), reverse=True)
        for i, record in enumerate(sorted_data[:10], 1):
            print(f"{i}. {record['model_name']}: {record['value']*100:.1f}%")

    # Save to JSON for inspection
    output_path = Path(__file__).parent.parent.parent.parent / "data" / "fetched_swebench.json"
    result.save(output_path)
    print(f"\nSaved to: {output_path}")
