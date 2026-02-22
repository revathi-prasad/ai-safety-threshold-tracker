"""
Configuration for Data Pipeline.

API keys and credentials are loaded from environment variables or .env file.
Users must provide their own keys - we never store or commit credentials.

Usage:
    1. Copy .env.example to .env
    2. Fill in your API keys
    3. Run the data pipeline

Example .env file:
    # For running WMDP benchmark on models
    OPENAI_API_KEY=sk-...
    ANTHROPIC_API_KEY=sk-ant-...

    # For web scraping (optional, increases rate limits)
    GITHUB_TOKEN=ghp_...
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Dict, List
from pathlib import Path
from enum import Enum


class AuthMethod(Enum):
    """How a data source authenticates."""
    PUBLIC = "public"                    # No auth needed
    USER_API_KEY = "user_api_key"        # User provides API key in .env
    OAUTH = "oauth"                      # Browser-based OAuth flow (future)
    BENCHMARK_RUN = "benchmark_run"      # User runs benchmark locally


@dataclass
class DataSourceConfig:
    """Configuration for a single data source."""
    source_id: str
    name: str
    auth_method: AuthMethod

    # For USER_API_KEY sources
    env_var_name: Optional[str] = None

    # Rate limiting
    requests_per_minute: int = 60

    # Caching
    cache_duration_hours: int = 24


# =============================================================================
# DATA SOURCE CONFIGURATIONS
# =============================================================================

DATA_SOURCES: Dict[str, DataSourceConfig] = {

    # =========================================================================
    # PUBLIC SOURCES (No auth needed)
    # =========================================================================

    "swebench_leaderboard": DataSourceConfig(
        source_id="swebench_leaderboard",
        name="SWE-Bench Leaderboard",
        auth_method=AuthMethod.PUBLIC,
        requests_per_minute=10,  # Be polite
        cache_duration_hours=24
    ),

    "epoch_ai": DataSourceConfig(
        source_id="epoch_ai",
        name="Epoch AI Notable Models",
        auth_method=AuthMethod.PUBLIC,
        requests_per_minute=60,
        cache_duration_hours=168  # 1 week - data updates monthly
    ),

    "anthropic_system_cards": DataSourceConfig(
        source_id="anthropic_system_cards",
        name="Anthropic System Cards",
        auth_method=AuthMethod.PUBLIC,
        requests_per_minute=10,
        cache_duration_hours=168
    ),

    "metr_public": DataSourceConfig(
        source_id="metr_public",
        name="METR Public Reports",
        auth_method=AuthMethod.PUBLIC,
        requests_per_minute=10,
        cache_duration_hours=168
    ),

    # =========================================================================
    # API KEY REQUIRED (User provides in .env)
    # =========================================================================

    "github_api": DataSourceConfig(
        source_id="github_api",
        name="GitHub API",
        auth_method=AuthMethod.USER_API_KEY,
        env_var_name="GITHUB_TOKEN",
        requests_per_minute=30,  # Higher with auth
        cache_duration_hours=24
    ),

    # =========================================================================
    # BENCHMARK RUN (User runs locally with their model API keys)
    # =========================================================================

    "wmdp_benchmark": DataSourceConfig(
        source_id="wmdp_benchmark",
        name="WMDP Benchmark (run yourself)",
        auth_method=AuthMethod.BENCHMARK_RUN,
        env_var_name="OPENAI_API_KEY,ANTHROPIC_API_KEY",  # Depends on model
        requests_per_minute=10,  # Model API dependent
        cache_duration_hours=720  # 30 days - benchmark results don't change
    ),
}


@dataclass
class DataPipelineConfig:
    """
    Main configuration for the data pipeline.

    Usage:
        config = DataPipelineConfig.from_env()
        if config.has_key("OPENAI_API_KEY"):
            # Can run WMDP benchmark on OpenAI models
            pass
    """

    # API Keys (loaded from environment)
    api_keys: Dict[str, str] = field(default_factory=dict)

    # Paths
    data_dir: Path = field(default_factory=lambda: Path("data"))
    cache_dir: Path = field(default_factory=lambda: Path(".cache"))

    # Behavior
    use_cache: bool = True
    verbose: bool = False

    @classmethod
    def from_env(cls, dotenv_path: Optional[Path] = None) -> "DataPipelineConfig":
        """
        Load configuration from environment variables.

        Optionally loads from a .env file first.
        """
        # Try to load .env file
        if dotenv_path is None:
            dotenv_path = Path(".env")

        if dotenv_path.exists():
            cls._load_dotenv(dotenv_path)

        # Collect API keys from environment
        api_keys = {}
        key_names = [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GITHUB_TOKEN",
            "GOOGLE_API_KEY",
        ]

        for key_name in key_names:
            value = os.environ.get(key_name)
            if value:
                api_keys[key_name] = value

        return cls(api_keys=api_keys)

    @staticmethod
    def _load_dotenv(path: Path):
        """Simple .env file loader (no external dependencies)."""
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip().strip('"').strip("'")

    def has_key(self, key_name: str) -> bool:
        """Check if an API key is available."""
        return key_name in self.api_keys

    def get_key(self, key_name: str) -> Optional[str]:
        """Get an API key (returns None if not available)."""
        return self.api_keys.get(key_name)

    def can_use_source(self, source_id: str) -> bool:
        """Check if we can use a data source (have required auth)."""
        if source_id not in DATA_SOURCES:
            return False

        source = DATA_SOURCES[source_id]

        if source.auth_method == AuthMethod.PUBLIC:
            return True

        if source.auth_method == AuthMethod.USER_API_KEY:
            if source.env_var_name:
                return self.has_key(source.env_var_name)

        if source.auth_method == AuthMethod.BENCHMARK_RUN:
            # Need at least one model API key
            return (self.has_key("OPENAI_API_KEY") or
                    self.has_key("ANTHROPIC_API_KEY") or
                    self.has_key("GOOGLE_API_KEY"))

        return False

    def get_available_sources(self) -> List[str]:
        """Get list of data sources we can currently use."""
        return [
            source_id for source_id in DATA_SOURCES
            if self.can_use_source(source_id)
        ]

    def print_status(self):
        """Print which data sources are available."""
        print("=" * 60)
        print("DATA PIPELINE STATUS")
        print("=" * 60)

        print("\nAPI Keys:")
        for key_name in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GITHUB_TOKEN"]:
            status = "✓ Configured" if self.has_key(key_name) else "✗ Not set"
            print(f"  {key_name}: {status}")

        print("\nData Sources:")
        for source_id, source in DATA_SOURCES.items():
            can_use = self.can_use_source(source_id)
            status = "✓ Available" if can_use else "✗ Missing auth"
            print(f"  {source.name}: {status}")
            if not can_use and source.env_var_name:
                print(f"    → Set {source.env_var_name} in .env file")


# =============================================================================
# .env.example TEMPLATE
# =============================================================================

ENV_EXAMPLE_CONTENT = """# AI Safety Threshold Tracker - Data Pipeline Configuration
# Copy this file to .env and fill in your API keys

# =============================================================================
# MODEL API KEYS (for running benchmarks like WMDP)
# =============================================================================

# OpenAI API Key - for evaluating GPT models
# Get yours at: https://platform.openai.com/api-keys
# OPENAI_API_KEY=sk-...

# Anthropic API Key - for evaluating Claude models
# Get yours at: https://console.anthropic.com/
# ANTHROPIC_API_KEY=sk-ant-...

# Google API Key - for evaluating Gemini models
# Get yours at: https://aistudio.google.com/app/apikey
# GOOGLE_API_KEY=...

# =============================================================================
# OPTIONAL: Higher rate limits for web scraping
# =============================================================================

# GitHub Personal Access Token - for higher API rate limits
# Get yours at: https://github.com/settings/tokens
# GITHUB_TOKEN=ghp_...

# =============================================================================
# NOTES
# =============================================================================
#
# 1. NEVER commit this file to git (it's in .gitignore)
# 2. API keys are only needed for:
#    - Running benchmarks yourself (WMDP on new models)
#    - Higher rate limits on GitHub API
# 3. Most data can be fetched WITHOUT any API keys (public sources)
"""


def create_env_example():
    """Create .env.example file."""
    with open(".env.example", "w") as f:
        f.write(ENV_EXAMPLE_CONTENT)
    print("Created .env.example - copy to .env and add your keys")


if __name__ == "__main__":
    # Test configuration loading
    config = DataPipelineConfig.from_env()
    config.print_status()
