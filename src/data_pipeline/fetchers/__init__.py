"""
Data Fetchers - Actual working code to fetch data from sources.

Each fetcher is a self-contained module that:
1. Fetches data from a specific source (API, scrape, download)
2. Parses it into standardized format
3. Returns structured results with full provenance

Usage:
    from data_pipeline.fetchers import SWEBenchFetcher, EpochAIFetcher

    # Fetch SWE-Bench leaderboard (no API key needed)
    swebench = SWEBenchFetcher()
    result = swebench.fetch()

    # Fetch Epoch AI compute data (no API key needed)
    epoch = EpochAIFetcher()
    result = epoch.fetch()
"""

from .swebench_fetcher import SWEBenchFetcher
from .epoch_ai_fetcher import EpochAIFetcher

__all__ = ['SWEBenchFetcher', 'EpochAIFetcher']
