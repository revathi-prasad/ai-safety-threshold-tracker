"""
Experiment 4: Change-Point Detection on AI Capability Time Series

Question: Are there statistically significant breakpoints in AI capability
trajectories? If so, can we use these to set data-driven thresholds?

Method:
- Take benchmark scores over time (GPQA, MATH, AIME from Epoch AI)
- Sort by model release date → create time series of best scores over time
- Apply change-point detection (PELT algorithm via manual implementation)
- Test for significance using permutation testing

This experiment is part of Pillar 1 (Behavioral Breakpoint) of the three-pillar framework.

Data: Epoch AI benchmark_runs.csv (695 runs, 119 models, 10 benchmarks)
"""

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

import numpy as np
import pandas as pd


# =============================================================================
# DATA LOADING
# =============================================================================

def load_benchmark_timeseries(csv_path: Path) -> Dict[str, pd.DataFrame]:
    """
    Load Epoch AI benchmark data and create time series per benchmark.

    Returns dict of benchmark_name → DataFrame with columns [date, model, score, org]
    """
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task = row.get("task", "").strip()
            score_str = row.get("best_score", row.get("Best score (across scorers)", ""))
            date_str = row.get("Version release date", "")

            try:
                score = float(score_str)
            except (ValueError, TypeError):
                continue

            if not date_str:
                continue

            try:
                release_date = date.fromisoformat(date_str[:10])
            except ValueError:
                continue

            rows.append({
                "benchmark": task,
                "date": release_date,
                "score": score,
                "model": row.get("Model", "Unknown"),
                "organization": row.get("Organization", "Unknown"),
            })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])

    # Group by benchmark
    benchmarks = {}
    for benchmark, group in df.groupby("benchmark"):
        # Sort by date
        group = group.sort_values("date").reset_index(drop=True)
        benchmarks[benchmark] = group

    return benchmarks


def compute_frontier_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the frontier (best score so far) trajectory.

    For each date, the frontier score is the maximum score from any model
    released on or before that date.
    """
    df = df.sort_values("date").copy()
    df["frontier_score"] = df["score"].cummax()

    # Keep only the records that set new frontiers
    frontier_records = []
    current_best = -1
    for _, row in df.iterrows():
        if row["score"] > current_best:
            current_best = row["score"]
            frontier_records.append(row)

    return pd.DataFrame(frontier_records)


# =============================================================================
# CHANGE-POINT DETECTION
# =============================================================================

def cusum_changepoints(scores: np.ndarray, threshold: float = 1.0) -> List[int]:
    """
    Cumulative Sum (CUSUM) change-point detection.

    Detects shifts in the mean of a time series.

    Args:
        scores: Array of scores over time
        threshold: Detection threshold (higher = fewer false positives)

    Returns:
        List of indices where change points are detected
    """
    if len(scores) < 5:
        return []

    mean = np.mean(scores)
    cusum_pos = np.zeros(len(scores))
    cusum_neg = np.zeros(len(scores))
    changepoints = []

    for i in range(1, len(scores)):
        diff = scores[i] - mean
        cusum_pos[i] = max(0, cusum_pos[i-1] + diff)
        cusum_neg[i] = min(0, cusum_neg[i-1] + diff)

        if cusum_pos[i] > threshold * np.std(scores):
            changepoints.append(i)
            cusum_pos[i] = 0
        elif cusum_neg[i] < -threshold * np.std(scores):
            changepoints.append(i)
            cusum_neg[i] = 0

    return changepoints


def binary_segmentation(scores: np.ndarray, min_segment: int = 3,
                        penalty: float = 1.0) -> List[int]:
    """
    Binary segmentation algorithm for change-point detection.

    Recursively splits the time series at the point that maximizes
    the reduction in total squared error.

    Args:
        scores: Array of scores
        min_segment: Minimum segment length
        penalty: Penalty per change point (BIC-like)

    Returns:
        List of change-point indices
    """
    n = len(scores)
    if n < 2 * min_segment:
        return []

    def segment_cost(s: np.ndarray) -> float:
        """Cost of a segment (sum of squared deviations from mean)."""
        if len(s) == 0:
            return 0
        return np.sum((s - np.mean(s)) ** 2)

    # Find best split point
    total_cost = segment_cost(scores)
    best_improvement = 0
    best_split = -1

    for i in range(min_segment, n - min_segment):
        left_cost = segment_cost(scores[:i])
        right_cost = segment_cost(scores[i:])
        improvement = total_cost - (left_cost + right_cost)

        if improvement > best_improvement:
            best_improvement = improvement
            best_split = i

    # Penalty: only accept if improvement exceeds penalty
    # Using BIC-like penalty: penalty * log(n)
    if best_split >= 0 and best_improvement > penalty * np.log(n):
        # Recurse on both sides
        left_cps = binary_segmentation(
            scores[:best_split], min_segment, penalty
        )
        right_cps = [
            cp + best_split for cp in
            binary_segmentation(scores[best_split:], min_segment, penalty)
        ]
        return left_cps + [best_split] + right_cps

    return []


def permutation_test(scores: np.ndarray, changepoints: List[int],
                     n_permutations: int = 1000) -> Dict[int, float]:
    """
    Test significance of detected change points via permutation.

    For each change point, test whether the mean difference between
    segments is larger than expected by chance.

    Returns:
        Dict of changepoint_index → p-value
    """
    if not changepoints:
        return {}

    rng = np.random.RandomState(42)
    p_values = {}

    # Add boundaries
    all_points = [0] + sorted(changepoints) + [len(scores)]

    for i, cp in enumerate(sorted(changepoints)):
        # Get segments before and after
        left_start = all_points[i]
        right_end = all_points[i + 2]

        left = scores[left_start:cp]
        right = scores[cp:right_end]

        if len(left) < 2 or len(right) < 2:
            p_values[cp] = 1.0
            continue

        observed_diff = abs(np.mean(right) - np.mean(left))

        # Permutation test
        combined = np.concatenate([left, right])
        count_greater = 0

        for _ in range(n_permutations):
            rng.shuffle(combined)
            perm_left = combined[:len(left)]
            perm_right = combined[len(left):]
            perm_diff = abs(np.mean(perm_right) - np.mean(perm_left))
            if perm_diff >= observed_diff:
                count_greater += 1

        p_values[cp] = count_greater / n_permutations

    return p_values


# =============================================================================
# RATE OF IMPROVEMENT ANALYSIS
# =============================================================================

def compute_improvement_rate(frontier_df: pd.DataFrame) -> Dict:
    """
    Compute the rate of improvement over time.

    Uses linear regression on log-transformed scores vs time.
    Also computes a simple "doubling time" metric.
    """
    if len(frontier_df) < 3:
        return {"error": "Too few data points"}

    dates = frontier_df["date"].values
    scores = frontier_df["frontier_score"].values

    # Convert dates to numeric (days since first observation)
    t0 = dates[0]
    days = np.array([(d - t0) / np.timedelta64(1, 'D') for d in dates])

    # Linear regression: score = a + b*days
    if len(days) >= 2:
        A = np.vstack([days, np.ones(len(days))]).T
        result = np.linalg.lstsq(A, scores, rcond=None)
        slope, intercept = result[0]

        # Improvement per year
        improvement_per_year = slope * 365.25

        # R-squared
        predicted = slope * days + intercept
        ss_res = np.sum((scores - predicted) ** 2)
        ss_tot = np.sum((scores - np.mean(scores)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        return {
            "slope_per_day": float(slope),
            "improvement_per_year": float(improvement_per_year),
            "r_squared": float(r_squared),
            "intercept": float(intercept),
            "n_frontier_points": len(frontier_df),
            "time_span_days": float(days[-1]),
        }

    return {"error": "Insufficient data for regression"}


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_experiment(csv_path: Path) -> Dict:
    """
    Run the full change-point detection experiment.

    Returns results dict with findings per benchmark.
    """
    results = {
        "experiment": "Experiment 4: Change-Point Detection on AI Capability Time Series",
        "date": datetime.now().isoformat(),
        "data_source": str(csv_path),
        "method": "Binary segmentation + CUSUM + permutation testing",
        "benchmarks": {},
    }

    benchmarks = load_benchmark_timeseries(csv_path)

    # Focus on benchmarks with enough data
    target_benchmarks = [
        ("GPQA diamond", "GPQA Diamond"),
        ("MATH level 5", "MATH Level 5"),
        ("OTIS Mock AIME 2024-2025", "AIME 2024-2025"),
        ("SWE-Bench verified", "SWE-Bench Verified"),
    ]

    for bench_key, bench_name in target_benchmarks:
        if bench_key not in benchmarks:
            continue

        df = benchmarks[bench_key]
        print(f"\n{'='*60}")
        print(f"BENCHMARK: {bench_name}")
        print(f"{'='*60}")
        print(f"Total runs: {len(df)}")
        print(f"Unique models: {df['model'].nunique()}")
        print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

        # Compute frontier trajectory
        frontier = compute_frontier_trajectory(df)
        print(f"Frontier steps: {len(frontier)}")

        if len(frontier) < 5:
            print("  Too few frontier points for analysis")
            results["benchmarks"][bench_name] = {"error": "Too few frontier points"}
            continue

        scores = frontier["frontier_score"].values
        dates = frontier["date"].values

        # 1. Binary segmentation
        changepoints_bs = binary_segmentation(scores, min_segment=2, penalty=2.0)
        print(f"\nBinary Segmentation change points: {len(changepoints_bs)}")

        # 2. CUSUM
        changepoints_cusum = cusum_changepoints(scores, threshold=1.5)
        print(f"CUSUM change points: {len(changepoints_cusum)}")

        # 3. Significance testing (on binary segmentation results)
        p_values = {}
        if changepoints_bs:
            p_values = permutation_test(scores, changepoints_bs, n_permutations=2000)

        # 4. Improvement rate
        improvement = compute_improvement_rate(frontier)

        # Report change points
        significant_cps = []
        for cp in changepoints_bs:
            p = p_values.get(cp, 1.0)
            cp_date = dates[cp] if cp < len(dates) else None
            cp_score = scores[cp] if cp < len(scores) else None
            prev_score = scores[cp-1] if cp > 0 else None

            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

            if cp_date is not None:
                cp_info = {
                    "index": int(cp),
                    "date": str(cp_date)[:10],
                    "score_after": float(cp_score) if cp_score is not None else None,
                    "score_before": float(prev_score) if prev_score is not None else None,
                    "jump": float(cp_score - prev_score) if cp_score is not None and prev_score is not None else None,
                    "p_value": float(p),
                    "significant": p < 0.05,
                    "model": frontier.iloc[cp]["model"] if cp < len(frontier) else None,
                }
                significant_cps.append(cp_info)
                print(f"  CP at {str(cp_date)[:10]}: {prev_score:.3f} → {cp_score:.3f} "
                      f"(jump={cp_score-prev_score:.3f}, p={p:.4f} {sig})")
                if cp_info["model"]:
                    print(f"    Model: {cp_info['model']}")

        # 5. Score distribution by time period
        if len(df) > 20:
            median_date = df["date"].median()
            early = df[df["date"] <= median_date]["score"]
            late = df[df["date"] > median_date]["score"]
            print(f"\nScore distribution:")
            print(f"  Early half (before {str(median_date)[:10]}): "
                  f"mean={early.mean():.3f}, std={early.std():.3f}, n={len(early)}")
            print(f"  Late half (after  {str(median_date)[:10]}): "
                  f"mean={late.mean():.3f}, std={late.std():.3f}, n={len(late)}")

        print(f"\nImprovement rate: {improvement.get('improvement_per_year', 'N/A'):.4f}/year "
              f"(R²={improvement.get('r_squared', 'N/A'):.3f})")

        results["benchmarks"][bench_name] = {
            "total_runs": len(df),
            "unique_models": int(df["model"].nunique()),
            "frontier_steps": len(frontier),
            "date_range": {
                "start": str(df["date"].min().date()),
                "end": str(df["date"].max().date()),
            },
            "changepoints_binary_seg": significant_cps,
            "changepoints_cusum_count": len(changepoints_cusum),
            "improvement_rate": improvement,
            "frontier_scores": {
                "min": float(scores.min()),
                "max": float(scores.max()),
                "mean": float(scores.mean()),
                "std": float(scores.std()),
            },
        }

    # Summary
    total_sig_cps = sum(
        len([cp for cp in b.get("changepoints_binary_seg", []) if cp.get("significant")])
        for b in results["benchmarks"].values()
        if isinstance(b, dict) and "changepoints_binary_seg" in b
    )

    results["summary"] = {
        "benchmarks_analyzed": len(results["benchmarks"]),
        "total_significant_changepoints": total_sig_cps,
        "finding": (
            f"Found {total_sig_cps} statistically significant change points "
            f"across {len(results['benchmarks'])} benchmarks. "
            "These represent moments where the frontier capability trajectory "
            "showed a discontinuous jump."
        ),
    }

    return results


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    csv_path = project_root / "data" / "raw" / "epoch_ai_benchmark_runs.csv"

    if not csv_path.exists():
        print(f"ERROR: Data file not found: {csv_path}")
        exit(1)

    print("=" * 60)
    print("EXPERIMENT 4: CHANGE-POINT DETECTION")
    print("=" * 60)

    results = run_experiment(csv_path)

    # Save results
    output_path = project_root / "data" / "experiments" / "experiment_4_changepoint_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"SUMMARY: {results['summary']['finding']}")
    print(f"Results saved to: {output_path}")
