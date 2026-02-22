"""
Data Pipeline Module for AI Safety Threshold Tracker.

This module provides END-TO-END data fetching capabilities.
All data in the tracker can be regenerated from scratch using these pipelines.

Architecture:
    ┌─────────────────────────────────────────────────────────────────┐
    │                     DATA PIPELINE                                │
    │                                                                  │
    │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
    │  │   SOURCES    │    │   FETCHERS   │    │   STORAGE    │      │
    │  │              │    │              │    │              │      │
    │  │ • Public     │───▶│ • Scrapers   │───▶│ • JSON files │      │
    │  │ • APIs       │    │ • API calls  │    │ • Validation │      │
    │  │ • Benchmarks │    │ • LLM assist │    │ • Versioning │      │
    │  └──────────────┘    └──────────────┘    └──────────────┘      │
    │         │                                                        │
    │         ▼                                                        │
    │  ┌──────────────┐                                               │
    │  │   CONFIG     │ ← User provides API keys here                 │
    │  │   .env file  │   (never committed to repo)                   │
    │  └──────────────┘                                               │
    └─────────────────────────────────────────────────────────────────┘

Authentication Strategies:
    1. PUBLIC - No auth needed (SWE-Bench leaderboard, Epoch CSV)
    2. USER_API_KEY - User provides their key in .env file
    3. OAUTH - User authorizes via browser (future)
    4. BENCHMARK_RUN - User runs benchmark with their model API keys
"""

from .config import DataPipelineConfig
from .base import DataFetcher, FetchResult

__all__ = ['DataPipelineConfig', 'DataFetcher', 'FetchResult']
