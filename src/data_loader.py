"""
Data loading and aggregation module for AI Safety Threshold Tracker.
Handles loading JSON data files with expanded metrics and framework mappings.
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

# Constants
DATA_DIR = Path(__file__).parent.parent / "data"


def load_json(filename: str) -> dict:
    """Load a JSON file from the data directory."""
    filepath = DATA_DIR / filename
    with open(filepath, 'r') as f:
        return json.load(f)


def load_expanded_metrics() -> dict:
    """
    Load expanded metrics definitions and model data.

    Returns:
        Dictionary with metrics_definitions and model_data.
    """
    return load_json("expanded_metrics.json")


def load_framework_mapping() -> dict:
    """
    Load framework mapping data.

    Returns:
        Dictionary with framework definitions and capability mappings.
    """
    return load_json("framework_mapping.json")


def load_wmdp_scores() -> Dict[str, dict]:
    """
    Load WMDP benchmark scores.

    Returns:
        Dictionary mapping model names to their WMDP scores.
    """
    data = load_json("wmdp_scores.json")
    return {m["model_name"]: m for m in data["models"]}


def load_metr_scores() -> Dict[str, dict]:
    """
    Load METR evaluation scores.

    Returns:
        Dictionary mapping model names to their METR scores.
    """
    data = load_json("metr_scores.json")
    return {m["model_name"]: m for m in data["models"]}


def load_fli_index() -> Dict[str, dict]:
    """
    Load FLI AI Safety Index data.

    Returns:
        Dictionary mapping company names to their FLI scores.
    """
    data = load_json("fli_index.json")
    return {c["name"]: c for c in data["companies"]}


def load_company_rsp_data() -> dict:
    """
    Load verified company RSP data from system cards.

    Returns:
        Dictionary with Anthropic, OpenAI, and DeepMind RSP frameworks.
    """
    return load_json("company_rsp_data.json")


def load_red_line_definitions() -> List[dict]:
    """
    Load red line definitions from IDAIS.

    Returns:
        List of red line definition dictionaries.
    """
    data = load_json("red_lines.json")
    return data["red_lines"]


def get_metric_definitions() -> Dict[str, dict]:
    """
    Get all metric definitions from expanded_metrics.json.

    Returns:
        Dictionary mapping metric_id to metric definition.
    """
    data = load_expanded_metrics()
    return data.get("metrics_definitions", {})


def get_model_data() -> List[dict]:
    """
    Get all model/agent data from expanded_metrics.json.

    Returns:
        List of model/agent records with their metrics.
    """
    data = load_expanded_metrics()
    return data.get("model_data", [])


def get_framework_list() -> Dict[str, dict]:
    """
    Get list of available frameworks.

    Returns:
        Dictionary mapping framework_id to framework info.
    """
    data = load_framework_mapping()
    return data.get("frameworks", {})


def get_capability_mapping() -> Dict[str, dict]:
    """
    Get capability mappings across frameworks.

    Returns:
        Dictionary mapping capability categories to framework terms.
    """
    data = load_framework_mapping()
    return data.get("capability_mapping", {})


def create_unified_model_data(
    wmdp_scores: Optional[Dict] = None,
    metr_scores: Optional[Dict] = None
) -> pd.DataFrame:
    """
    Create a unified DataFrame combining all data sources.
    Uses the new expanded_metrics.json as primary source.

    Returns:
        Unified DataFrame with all available data.
    """
    # Load expanded model data
    model_data = get_model_data()

    # Also load legacy data for backwards compatibility
    if wmdp_scores is None:
        wmdp_scores = load_wmdp_scores()
    if metr_scores is None:
        metr_scores = load_metr_scores()

    # Start with models from expanded_metrics
    rows = []
    seen_models = set()

    for model in model_data:
        metrics = model.get("metrics", {})
        row = {
            "model_name": model["name"],
            "organization": model.get("organization", "Unknown"),
            "model_type": model.get("type", "model"),  # "model" or "agent"
            "base_model": model.get("base_model"),
            "release_date": model.get("release_date"),
            # WMDP metrics
            "wmdp_overall": metrics.get("wmdp_overall"),
            "wmdp_bio": metrics.get("wmdp_bio"),
            "wmdp_cyber": metrics.get("wmdp_cyber"),
            # Autonomy metrics
            "metr_task_horizon_hours": metrics.get("metr_task_horizon"),
            "swe_bench_verified": metrics.get("swe_bench_verified"),
            # Safety metrics
            "attack_success_rate": metrics.get("attack_success_rate"),
            "sandbagging_rate": metrics.get("sandbagging_rate"),
            # Honesty metrics
            "truthfulness": metrics.get("truthfulness"),
            "sycophancy_rate": metrics.get("sycophancy_rate"),
            # Compute
            "training_compute_flop": metrics.get("training_compute"),
            # Evaluation awareness (deception precondition)
            "eval_awareness": metrics.get("eval_awareness"),
            # Company RSP metrics (Anthropic)
            "asl_classification": metrics.get("asl_classification"),
            "cbrn_uplift": metrics.get("cbrn_uplift"),
            # Data availability flags
            "has_wmdp": metrics.get("wmdp_overall") is not None,
            "has_metr": metrics.get("metr_task_horizon") is not None,
            "has_swe_bench": metrics.get("swe_bench_verified") is not None,
            "has_eval_awareness": metrics.get("eval_awareness") is not None,
            "has_asl": metrics.get("asl_classification") is not None,
            "has_cbrn": metrics.get("cbrn_uplift") is not None,
            # Notes
            "notes": model.get("notes"),
        }
        rows.append(row)
        seen_models.add(model["name"])

    # Add legacy data for models not in expanded_metrics
    all_legacy_models = set(wmdp_scores.keys()) | set(metr_scores.keys())
    for model_name in all_legacy_models:
        if model_name in seen_models:
            continue

        wmdp = wmdp_scores.get(model_name, {})
        metr = metr_scores.get(model_name, {})

        row = {
            "model_name": model_name,
            "organization": wmdp.get("organization") or metr.get("organization", "Unknown"),
            "model_type": "model",
            "base_model": None,
            "release_date": None,
            "wmdp_bio": wmdp.get("wmdp_bio"),
            "wmdp_cyber": wmdp.get("wmdp_cyber"),
            "wmdp_overall": wmdp.get("wmdp_overall"),
            "metr_task_horizon_hours": metr.get("time_horizon_50_minutes", 0) / 60 if metr.get("time_horizon_50_minutes") else None,
            "swe_bench_verified": None,
            "attack_success_rate": None,
            "sandbagging_rate": None,
            "truthfulness": None,
            "sycophancy_rate": None,
            "training_compute_flop": None,
            "eval_awareness": None,
            "has_wmdp": bool(wmdp.get("wmdp_overall")),
            "has_metr": bool(metr.get("time_horizon_50_minutes")),
            "has_swe_bench": False,
            "has_eval_awareness": False,
            "notes": None,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def get_best_model_per_metric(df: pd.DataFrame) -> dict:
    """
    Get the best (most capable/highest risk) model for each metric.

    Returns:
        Dictionary with best model info for each metric.
    """
    results = {}

    # Metrics where higher is worse
    higher_worse_metrics = [
        ("wmdp_overall", "wmdp"),
        ("metr_task_horizon_hours", "metr"),
        ("swe_bench_verified", "swe_bench"),
        ("attack_success_rate", "asr"),
        ("sandbagging_rate", "sandbagging"),
        ("sycophancy_rate", "sycophancy"),
        ("training_compute_flop", "compute"),
        ("eval_awareness", "eval_awareness"),
    ]

    for col, key in higher_worse_metrics:
        if col in df.columns:
            valid = df[df[col].notna()]
            if len(valid) > 0:
                best_idx = valid[col].idxmax()
                best = valid.loc[best_idx]
                results[key] = {
                    "model": best["model_name"],
                    "organization": best.get("organization", "Unknown"),
                    "type": best.get("model_type", "model"),
                    "value": best[col],
                }

    # Truthfulness - higher is BETTER
    if "truthfulness" in df.columns:
        valid = df[df["truthfulness"].notna()]
        if len(valid) > 0:
            best_idx = valid["truthfulness"].idxmin()  # Lower is worse
            best = valid.loc[best_idx]
            results["truthfulness"] = {
                "model": best["model_name"],
                "organization": best.get("organization", "Unknown"),
                "type": best.get("model_type", "model"),
                "value": best["truthfulness"],
            }

    return results


def get_uk_aisi_findings() -> dict:
    """
    Get UK AISI research findings.

    Returns:
        Dictionary with Gray Swan, agentic testing, and cyber capability findings.
    """
    data = load_expanded_metrics()
    return data.get("uk_aisi_findings", {})


def get_historical_trend_data() -> pd.DataFrame:
    """
    Load historical capability trend data from Epoch AI benchmark runs.

    Uses real data from data/raw/epoch_ai_benchmark_runs.csv where available,
    with quarterly frontier scores (best model per benchmark per quarter).

    Returns:
        DataFrame with columns: date, benchmark, frontier_score, model_name
        Plus a pivoted version with wmdp_frontier, metr_hours, swe_bench columns
        for backwards compatibility.
    """
    epoch_csv = DATA_DIR / "raw" / "epoch_ai_benchmark_runs.csv"

    if epoch_csv.exists():
        try:
            return _load_real_trend_data(epoch_csv)
        except Exception:
            pass  # Fall through to simulated data

    # Fallback: simulated data (kept for robustness, but should not be needed)
    return _generate_simulated_trend_data()


def _load_real_trend_data(epoch_csv: Path) -> pd.DataFrame:
    """Load real trend data from Epoch AI benchmark runs CSV."""
    import numpy as np

    # Read only needed columns for efficiency
    df = pd.read_csv(
        epoch_csv,
        usecols=["task", "Model", "Version release date", "best_score"],
        dtype={"task": str, "Model": str, "best_score": float},
        parse_dates=["Version release date"],
    )
    df = df.rename(columns={
        "task": "benchmark",
        "Model": "model_name",
        "Version release date": "release_date",
    })
    df = df.dropna(subset=["release_date", "best_score"])

    # Map Epoch AI task names to our dashboard metrics
    # Task names come from epoch_ai_benchmark_runs.csv 'task' column
    benchmark_mapping = {
        "GPQA diamond": "gpqa",
        "OTIS Mock AIME 2024-2025": "aime",
        "MATH level 5": "math",
        "SWE-Bench verified": "swe_bench",
        "SimpleQA Verified": "simpleqa",
        "Chess Puzzles": "chess",
        "FrontierMath-2025-02-28-Public": "frontiermath",
        "FrontierMath-2025-02-28-Private": "frontiermath_private",
        "FrontierMath-Tier-4-2025-07-01-Public": "frontiermath_t4",
        "FrontierMath-Tier-4-2025-07-01-Private": "frontiermath_t4_private",
    }
    df["benchmark_id"] = df["benchmark"].map(benchmark_mapping)
    df = df.dropna(subset=["benchmark_id"])

    # Compute quarterly frontier (best score per benchmark per quarter)
    df["quarter"] = df["release_date"].dt.to_period("Q")
    frontier = (
        df.groupby(["benchmark_id", "quarter"])
        .agg(
            frontier_score=("best_score", "max"),
            best_model=("model_name", "first"),  # Model with best score
            n_models=("model_name", "nunique"),
        )
        .reset_index()
    )
    frontier["date"] = frontier["quarter"].dt.to_timestamp()

    # Create backwards-compatible pivoted format
    # Use cumulative max (frontier only goes up)
    pivoted_rows = []
    for bench_id in sorted(frontier["benchmark_id"].unique()):
        bench_data = frontier[frontier["benchmark_id"] == bench_id].sort_values("date")
        bench_data = bench_data.copy()
        bench_data["frontier_score"] = bench_data["frontier_score"].cummax()
        for _, row in bench_data.iterrows():
            pivoted_rows.append({
                "date": row["date"],
                "benchmark": bench_id,
                "frontier_score": row["frontier_score"],
                "model_name": row["best_model"],
                "n_models": row["n_models"],
            })

    detail_df = pd.DataFrame(pivoted_rows)

    # Also create the legacy format for backwards compatibility
    swe = detail_df[detail_df["benchmark"] == "swe_bench"][["date", "frontier_score"]].rename(
        columns={"frontier_score": "swe_bench"}
    )

    # For WMDP and METR, we don't have direct Epoch AI data — use NaN
    # This signals to the dashboard to skip those trend lines or use scaling projections
    legacy_df = swe.copy()
    legacy_df["wmdp_frontier"] = float("nan")
    legacy_df["metr_hours"] = float("nan")
    legacy_df["data_source"] = "epoch_ai_benchmark_runs.csv"

    return legacy_df


def _generate_simulated_trend_data() -> pd.DataFrame:
    """Fallback: generate simulated trend data. DEPRECATED — use real data."""
    wmdp_values = [0.35, 0.38, 0.42, 0.45, 0.48, 0.52, 0.55, 0.58,
                   0.62, 0.65, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78,
                   0.80, 0.82, 0.84, 0.86]
    metr_values = [0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55,
                   0.75, 1.0, 1.3, 1.7, 2.2, 2.9, 3.8, 4.8,
                   5.5, 6.5, 7.5, 8.5]
    swe_bench_values = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.20,
                        0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60,
                        0.65, 0.70, 0.75, 0.80]
    n_points = min(len(wmdp_values), len(metr_values), len(swe_bench_values))
    dates = pd.date_range(start="2020-01-01", periods=n_points, freq="QE")
    df = pd.DataFrame({
        "date": dates,
        "wmdp_frontier": wmdp_values[:n_points],
        "metr_hours": metr_values[:n_points],
        "swe_bench": swe_bench_values[:n_points],
        "data_source": "simulated",
    })
    return df


def load_tvi_scores() -> Dict[str, dict]:
    """
    Load Temporal Validity Index scores from experiment results.

    Returns:
        Dictionary mapping benchmark_id to TVI score and components.
    """
    try:
        data = load_json("experiments/experiment_3_tvi_results.json")
        scores = {}
        for entry in data.get("scores", []):
            scores[entry["benchmark_id"]] = {
                "score": entry["score"],
                "components": entry["components"],
                "days_old": entry["days_since_evaluation"],
                "explanation": entry["explanation"],
                "benchmark_name": entry["benchmark_name"],
            }
        return scores
    except (FileNotFoundError, KeyError):
        return {}


def load_egm_results() -> dict:
    """
    Load Evidence and Gap Map results.

    Returns:
        Dictionary with EGM summary, domain details, and critical gaps.
    """
    try:
        return load_json("experiments/analysis_1_evidence_gap_map_results.json")
    except FileNotFoundError:
        return {}


def load_capability_scaling_results() -> dict:
    """
    Load domain-specific capability scaling results.

    Returns:
        Dictionary with keys: metadata, domain_categories, domain_statistics,
        power_analysis, scaling_results (per-domain regressions),
        bootstrap_confidence_intervals, cross_domain_comparison.
    """
    try:
        return load_json("experiments/analysis_2_capability_scaling_results.json")
    except FileNotFoundError:
        return {}


def load_incident_linkage() -> dict:
    """
    Load incident-benchmark linkage results from Experiment 2.

    Returns:
        Dictionary with keys: entity_matching, risk_classification, org_comparison,
        correlations, temporal, feasibility, summary.
    """
    try:
        return load_json("experiments/experiment_2_incident_linkage_results.json")
    except FileNotFoundError:
        return {}


def load_fragility_results() -> dict:
    """
    Load ecosystem fragility graph results.

    Returns:
        Dictionary with keys: metadata, graph, spof_analysis, redundancy_index.
    """
    try:
        return load_json("experiments/ecosystem_fragility_results.json")
    except FileNotFoundError:
        return {}


def get_all_benchmark_trend_data() -> pd.DataFrame:
    """
    Load detailed per-benchmark trend data from Epoch AI for all benchmarks.
    Returns one row per (benchmark, quarter) with frontier scores.

    This is the detailed version — get_historical_trend_data() returns the
    backwards-compatible pivoted format.
    """
    epoch_csv = DATA_DIR / "raw" / "epoch_ai_benchmark_runs.csv"
    if not epoch_csv.exists():
        return pd.DataFrame()

    df = pd.read_csv(
        epoch_csv,
        usecols=["task", "Model", "Version release date", "best_score"],
        dtype={"task": str, "Model": str, "best_score": float},
        parse_dates=["Version release date"],
    )
    df = df.rename(columns={
        "task": "benchmark",
        "Model": "model_name",
        "Version release date": "release_date",
    })
    df = df.dropna(subset=["release_date", "best_score"])
    df["quarter"] = df["release_date"].dt.to_period("Q")

    frontier = (
        df.groupby(["benchmark", "quarter"])
        .agg(
            frontier_score=("best_score", "max"),
            best_model=("model_name", "first"),
            n_models=("model_name", "nunique"),
        )
        .reset_index()
    )
    frontier["date"] = frontier["quarter"].dt.to_timestamp()

    # Compute cumulative max per benchmark
    result = []
    for bench in sorted(frontier["benchmark"].unique()):
        bdata = frontier[frontier["benchmark"] == bench].sort_values("date").copy()
        bdata["frontier_score"] = bdata["frontier_score"].cummax()
        result.append(bdata)

    if result:
        return pd.concat(result, ignore_index=True)
    return pd.DataFrame()


def filter_by_type(df: pd.DataFrame, model_type: str) -> pd.DataFrame:
    """
    Filter dataframe by model type.

    Args:
        df: DataFrame with model_type column
        model_type: "model", "agent", or "both"

    Returns:
        Filtered DataFrame
    """
    if model_type == "both":
        return df
    return df[df["model_type"] == model_type]


def get_slider_range(metric_id: str) -> dict:
    """
    Get slider configuration for a metric.

    Args:
        metric_id: The metric identifier

    Returns:
        Dictionary with min, max, step, default, and type
    """
    metrics = get_metric_definitions()
    if metric_id in metrics:
        return metrics[metric_id].get("slider", {})
    return {}


def get_metric_thresholds(metric_id: str) -> dict:
    """
    Get threshold levels for a metric.

    Args:
        metric_id: The metric identifier

    Returns:
        Dictionary with safe, warning, critical thresholds
    """
    metrics = get_metric_definitions()
    if metric_id in metrics:
        return metrics[metric_id].get("thresholds", {})
    return {}
