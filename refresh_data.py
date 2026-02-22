#!/usr/bin/env python3
"""
Data Refresh Script - Regenerate all data from scratch.

This script fetches fresh data from all sources and updates the JSON files.
Run this periodically to keep data current.

Usage:
    # Refresh all data (public sources only)
    python refresh_data.py

    # Refresh all data including API-key sources
    python refresh_data.py --all

    # Refresh specific source
    python refresh_data.py --source swebench

    # Show what would be fetched without actually fetching
    python refresh_data.py --dry-run

Prerequisites:
    1. Copy .env.example to .env
    2. Add your API keys (optional, only needed for some sources)
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_pipeline.config import DataPipelineConfig, DATA_SOURCES
from data_pipeline.base import FetchStatus


def get_fetcher(source_id: str):
    """Get the appropriate fetcher for a source."""
    if source_id == "swebench_leaderboard":
        from data_pipeline.fetchers.swebench_fetcher import SWEBenchFetcher
        return SWEBenchFetcher()
    elif source_id == "epoch_ai":
        from data_pipeline.fetchers.epoch_ai_fetcher import EpochAIFetcher
        return EpochAIFetcher()
    else:
        return None


def refresh_source(source_id: str, output_dir: Path, dry_run: bool = False) -> bool:
    """
    Refresh data from a single source.

    Returns True if successful.
    """
    print(f"\n{'='*60}")
    print(f"Source: {source_id}")
    print(f"{'='*60}")

    fetcher = get_fetcher(source_id)
    if not fetcher:
        print(f"  ⚠️  No fetcher implemented for {source_id}")
        return False

    if dry_run:
        print(f"  [DRY RUN] Would fetch from: {fetcher.source_name}")
        print(f"  [DRY RUN] Metrics provided: {fetcher.metrics_provided}")
        return True

    print(f"  Fetching from: {fetcher.source_name}...")

    result = fetcher.fetch()

    print(f"  Status: {result.status.value}")
    print(f"  Records: {result.record_count}")

    if result.errors:
        print(f"  Errors: {result.errors}")

    if result.status == FetchStatus.SUCCESS:
        # Save to file
        output_file = output_dir / f"fetched_{source_id}.json"
        result.save(output_file)
        print(f"  ✓ Saved to: {output_file}")
        return True

    return False


def merge_into_main_data(fetched_dir: Path, data_dir: Path):
    """
    Merge fetched data into the main data files.

    This updates expanded_metrics.json with fresh data.
    """
    print(f"\n{'='*60}")
    print("Merging into main data files...")
    print(f"{'='*60}")

    # Load existing data
    metrics_file = data_dir / "expanded_metrics.json"
    with open(metrics_file) as f:
        metrics_data = json.load(f)

    # Track updates
    updates = []

    # Process each fetched file
    for fetched_file in fetched_dir.glob("fetched_*.json"):
        with open(fetched_file) as f:
            fetched = json.load(f)

        if fetched.get("status") != "success":
            continue

        for record in fetched.get("data", []):
            model_name = record.get("model_name")
            metric_id = record.get("metric_id")
            value = record.get("value")

            # Find matching model in main data
            for model in metrics_data.get("model_data", []):
                if model.get("name") == model_name:
                    # Update the metric
                    if "metrics" not in model:
                        model["metrics"] = {}
                    old_value = model["metrics"].get(metric_id)
                    model["metrics"][metric_id] = value

                    # Update source
                    if "sources" not in model:
                        model["sources"] = {}
                    model["sources"][metric_id] = record.get("source_url", "")

                    updates.append({
                        "model": model_name,
                        "metric": metric_id,
                        "old": old_value,
                        "new": value
                    })
                    break

    # Save updated data
    if updates:
        # Update metadata
        metrics_data["metadata"]["last_updated"] = datetime.now().strftime("%Y-%m-%d")

        with open(metrics_file, "w") as f:
            json.dump(metrics_data, f, indent=2)

        print(f"\n  Updated {len(updates)} values:")
        for u in updates[:10]:
            print(f"    {u['model']}.{u['metric']}: {u['old']} → {u['new']}")
        if len(updates) > 10:
            print(f"    ... and {len(updates) - 10} more")
    else:
        print("  No updates needed")


def main():
    parser = argparse.ArgumentParser(
        description="Refresh tracker data from sources",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--source", "-s",
        help="Refresh specific source only"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Include sources requiring API keys"
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="Show what would be fetched without actually fetching"
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Don't merge into main data files"
    )

    args = parser.parse_args()

    # Setup paths
    project_root = Path(__file__).parent
    data_dir = project_root / "data"
    fetched_dir = data_dir / "fetched"
    fetched_dir.mkdir(exist_ok=True)

    # Load config
    config = DataPipelineConfig.from_env()

    print("=" * 60)
    print("AI SAFETY THRESHOLD TRACKER - DATA REFRESH")
    print("=" * 60)
    print(f"Time: {datetime.now().isoformat()}")

    if args.dry_run:
        print("Mode: DRY RUN (no actual fetching)")

    # Show available sources
    config.print_status()

    # Determine which sources to refresh
    if args.source:
        sources = [args.source]
    elif args.all:
        sources = list(DATA_SOURCES.keys())
    else:
        # Only public sources by default
        sources = [
            s for s, cfg in DATA_SOURCES.items()
            if config.can_use_source(s)
        ]

    print(f"\nSources to refresh: {sources}")

    # Refresh each source
    success_count = 0
    for source_id in sources:
        if refresh_source(source_id, fetched_dir, args.dry_run):
            success_count += 1

    # Merge into main data
    if not args.dry_run and not args.no_merge:
        merge_into_main_data(fetched_dir, data_dir)

    print(f"\n{'='*60}")
    print(f"COMPLETE: {success_count}/{len(sources)} sources refreshed")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
