"""
Power Analysis for Change-Point Detection on AI Benchmark Time Series

Motivation:
    Experiment 4 found ZERO statistically significant change points across 4 AI
    benchmarks using binary segmentation. A natural peer-review concern: with only
    7-19 frontier data points per benchmark, did we have sufficient statistical
    power to detect a real change point even if one existed?

Method:
    Monte Carlo simulation. For each benchmark's sample size and noise level:
    1. Generate synthetic time series = linear trend + Gaussian noise + known step jump
    2. Apply the same binary segmentation algorithm used in Experiment 4
    3. Record whether the method detects ANY change point (liberal) or detects
       a change point within +/-1 of the true location (strict)
    4. Repeat 10,000 times per configuration
    5. Vary jump magnitude to construct a power curve
    6. Identify minimum detectable effect (MDE) at 80% power

References:
    - Page (1954) CUSUM; Scott & Knott (1974) cluster analysis
    - Truong, Oudre, Vayer (2020) ruptures library / selective review
    - Experiment 4 results: experiment_4_changepoint_results.json

Author: Power analysis supplement for Experiment 4
Date: 2026-02-20
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Try to import ruptures; fall back to custom implementation if unavailable
# ---------------------------------------------------------------------------
try:
    import ruptures as rpt
    HAS_RUPTURES = True
except ImportError:
    HAS_RUPTURES = False


# =============================================================================
# BINARY SEGMENTATION (matches Experiment 4 implementation)
# =============================================================================

def binary_segmentation_custom(
    scores: np.ndarray,
    min_segment: int = 2,
    penalty: float = 2.0,
) -> List[int]:
    """
    Binary segmentation for change-point detection.

    Identical to the implementation used in Experiment 4: recursively splits
    the series at the point maximizing reduction in total squared error,
    accepting splits only when the improvement exceeds penalty * log(n).

    Args:
        scores: 1-D array of observed values.
        min_segment: Minimum number of observations per segment.
        penalty: Multiplier for the BIC-like log(n) penalty term.

    Returns:
        Sorted list of change-point indices (positions where a new segment
        begins).
    """
    n = len(scores)
    if n < 2 * min_segment:
        return []

    def segment_cost(s: np.ndarray) -> float:
        if len(s) == 0:
            return 0.0
        return float(np.sum((s - np.mean(s)) ** 2))

    total_cost = segment_cost(scores)
    best_improvement = 0.0
    best_split = -1

    for i in range(min_segment, n - min_segment):
        left_cost = segment_cost(scores[:i])
        right_cost = segment_cost(scores[i:])
        improvement = total_cost - (left_cost + right_cost)
        if improvement > best_improvement:
            best_improvement = improvement
            best_split = i

    if best_split >= 0 and best_improvement > penalty * np.log(n):
        left_cps = binary_segmentation_custom(scores[:best_split], min_segment, penalty)
        right_cps = [
            cp + best_split
            for cp in binary_segmentation_custom(scores[best_split:], min_segment, penalty)
        ]
        return sorted(left_cps + [best_split] + right_cps)

    return []


def binary_segmentation_ruptures(
    scores: np.ndarray,
    min_size: int = 2,
    pen: Optional[float] = None,
) -> List[int]:
    """
    Binary segmentation via the ruptures library (L2 cost model).

    Args:
        scores: 1-D array of observed values.
        min_size: Minimum segment length.
        pen: Penalty value. If None, uses BIC: log(n) * variance.

    Returns:
        List of internal change-point indices (excluding the terminal n).
    """
    if not HAS_RUPTURES:
        raise ImportError("ruptures is not installed")

    n = len(scores)
    if pen is None:
        sigma2 = float(np.var(scores))
        pen = np.log(n) * sigma2

    algo = rpt.Binseg(model="l2", min_size=min_size).fit(scores.reshape(-1, 1))
    breakpoints = algo.predict(pen=pen)
    # ruptures returns breakpoints including terminal index n; remove it
    return [bp for bp in breakpoints if bp < n]


# =============================================================================
# SYNTHETIC DATA GENERATION
# =============================================================================

def generate_synthetic_series(
    n: int,
    slope: float,
    noise_std: float,
    jump_size: float,
    jump_location: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """
    Generate a synthetic time series with a known change point.

    Model:
        y(t) = intercept + slope * t + noise + jump * I(t >= jump_location)

    The time axis is normalized to [0, 1] so that `slope` represents
    the total expected improvement over the series length. This makes
    jump_size directly comparable to the overall trend magnitude.

    Args:
        n: Number of observations.
        slope: Total linear increase over the series (in score units).
        noise_std: Standard deviation of Gaussian noise.
        jump_size: Magnitude of the step-function jump at `jump_location`.
        jump_location: Index where the jump occurs.
        rng: Numpy RandomState for reproducibility.

    Returns:
        1-D array of length n.
    """
    t = np.linspace(0, 1, n)
    trend = slope * t
    noise = rng.normal(0, noise_std, n)
    jump = np.zeros(n)
    jump[jump_location:] = jump_size
    # Start at a plausible intercept (0.3) so scores stay in [0, 1] range
    series = 0.3 + trend + noise + jump
    return series


# =============================================================================
# SINGLE-TRIAL DETECTION
# =============================================================================

def detect_changepoint(
    series: np.ndarray,
    min_segment: int = 2,
    penalty: float = 2.0,
    use_ruptures: bool = False,
) -> Tuple[bool, List[int]]:
    """
    Run change-point detection on a single series and return whether
    any change point was detected.

    Args:
        series: 1-D array.
        min_segment: Minimum segment size.
        penalty: BIC-like penalty multiplier.
        use_ruptures: If True and ruptures is available, use it.

    Returns:
        (detected, changepoints) where detected is True if at least one
        change point was found.
    """
    if use_ruptures and HAS_RUPTURES:
        sigma2 = float(np.var(series))
        pen = np.log(len(series)) * sigma2
        cps = binary_segmentation_ruptures(series, min_size=min_segment, pen=pen)
    else:
        cps = binary_segmentation_custom(series, min_segment=min_segment, penalty=penalty)

    return len(cps) > 0, cps


# =============================================================================
# POWER ANALYSIS (MONTE CARLO)
# =============================================================================

def power_analysis(
    n: int,
    slope: float,
    noise_std: float,
    jump_sizes: List[float],
    n_simulations: int = 10_000,
    min_segment: int = 2,
    penalty: float = 2.0,
    use_ruptures: bool = False,
    seed: int = 42,
) -> Dict:
    """
    Monte Carlo power analysis for binary segmentation change-point detection.

    For each jump size, generates `n_simulations` synthetic series with a
    known change point at the midpoint, runs detection, and records:
      - power_any: fraction where ANY change point is detected
      - power_near: fraction where a detected change point is within +/-1
        of the true location
      - power_exact: fraction where the true location is detected exactly

    Also runs a null (jump_size=0) condition to estimate the false positive
    rate under the same penalty.

    Args:
        n: Series length (number of frontier data points).
        slope: Total linear improvement over the series.
        noise_std: Gaussian noise standard deviation.
        jump_sizes: List of jump magnitudes to test.
        n_simulations: Number of Monte Carlo trials per condition.
        min_segment: Minimum segment length for binary segmentation.
        penalty: BIC-like penalty multiplier.
        use_ruptures: Whether to use the ruptures library.
        seed: Random seed.

    Returns:
        Dict with power curves and minimum detectable effects.
    """
    rng = np.random.RandomState(seed)
    jump_location = n // 2
    results = {"n": n, "jump_location": jump_location, "conditions": []}

    # --- Null condition (false positive rate) ---
    fp_count = 0
    for _ in range(n_simulations):
        series = generate_synthetic_series(n, slope, noise_std, 0.0, jump_location, rng)
        detected, _ = detect_changepoint(series, min_segment, penalty, use_ruptures)
        if detected:
            fp_count += 1
    false_positive_rate = fp_count / n_simulations
    results["false_positive_rate"] = false_positive_rate

    # --- Power at each jump size ---
    for jump in jump_sizes:
        any_count = 0
        near_count = 0
        exact_count = 0

        for _ in range(n_simulations):
            series = generate_synthetic_series(n, slope, noise_std, jump, jump_location, rng)
            detected, cps = detect_changepoint(series, min_segment, penalty, use_ruptures)

            if detected:
                any_count += 1
                # Check if any detected CP is near the true location
                for cp in cps:
                    if cp == jump_location:
                        exact_count += 1
                        near_count += 1
                        break
                    elif abs(cp - jump_location) <= 1:
                        near_count += 1
                        break

        power_any = any_count / n_simulations
        power_near = near_count / n_simulations
        power_exact = exact_count / n_simulations

        results["conditions"].append({
            "jump_size": jump,
            "power_any_detection": round(power_any, 4),
            "power_near_true_location": round(power_near, 4),
            "power_exact_location": round(power_exact, 4),
            "n_simulations": n_simulations,
        })

    # --- Minimum detectable effect at 80% power ---
    mde_any = None
    mde_near = None
    for cond in results["conditions"]:
        if mde_any is None and cond["power_any_detection"] >= 0.80:
            mde_any = cond["jump_size"]
        if mde_near is None and cond["power_near_true_location"] >= 0.80:
            mde_near = cond["jump_size"]

    results["mde_any_detection_80pct"] = mde_any
    results["mde_near_location_80pct"] = mde_near

    return results


# =============================================================================
# BENCHMARK CONFIGURATIONS (from Experiment 4 results)
# =============================================================================

BENCHMARK_CONFIGS = {
    "GPQA Diamond": {
        "n": 16,
        "slope_per_year": 0.245,
        "r_squared": 0.936,
        "time_span_years": 980 / 365.25,
        "frontier_std": 0.181,
        # Residual std estimated from R^2: residual_var = (1 - R^2) * total_var
        # total_var = frontier_std^2, so residual_std = frontier_std * sqrt(1 - R^2)
        "noise_std_estimate": 0.181 * np.sqrt(1 - 0.936),  # ~0.046
    },
    "MATH Level 5": {
        "n": 16,
        "slope_per_year": 0.433,
        "r_squared": 0.847,
        "time_span_years": 786 / 365.25,
        "frontier_std": 0.253,
        "noise_std_estimate": 0.253 * np.sqrt(1 - 0.847),  # ~0.099
    },
    "AIME 2024-2025": {
        "n": 19,
        "slope_per_year": 0.451,
        "r_squared": 0.831,
        "time_span_years": 1003 / 365.25,
        "frontier_std": 0.379,
        "noise_std_estimate": 0.379 * np.sqrt(1 - 0.831),  # ~0.156
    },
    "SWE-Bench Verified": {
        "n": 7,
        "slope_per_year": 0.279,
        "r_squared": 0.963,
        "time_span_years": 466 / 365.25,
        "frontier_std": 0.118,
        "noise_std_estimate": 0.118 * np.sqrt(1 - 0.963),  # ~0.023
    },
}

# The total slope over the series is slope_per_year * time_span_years
for cfg in BENCHMARK_CONFIGS.values():
    cfg["total_slope"] = cfg["slope_per_year"] * cfg["time_span_years"]


# =============================================================================
# MAIN
# =============================================================================

def run_full_power_analysis() -> Dict:
    """
    Run power analysis for all four benchmarks from Experiment 4.

    Returns the complete results dict.
    """
    jump_sizes = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    n_simulations = 10_000

    # Also test a few additional sample sizes for the general curve
    extra_sample_sizes = [10, 25, 50, 100]

    all_results = {
        "experiment": "Power Analysis for Change-Point Detection (Supplement to Experiment 4)",
        "date": datetime.now().isoformat(),
        "method": "Monte Carlo simulation with binary segmentation (L2 cost, BIC penalty)",
        "n_simulations_per_condition": n_simulations,
        "jump_sizes_tested": jump_sizes,
        "detection_algorithm": "ruptures Binseg" if HAS_RUPTURES else "custom binary segmentation (matching Experiment 4)",
        "penalty": "BIC: penalty_multiplier * log(n), penalty_multiplier=2.0",
        "min_segment": 2,
        "benchmark_analyses": {},
        "general_sample_size_analysis": {},
    }

    print("=" * 72)
    print("POWER ANALYSIS FOR CHANGE-POINT DETECTION")
    print("Supplement to Experiment 4")
    print("=" * 72)
    print(f"\nDetection method: {'ruptures Binseg (L2)' if HAS_RUPTURES else 'Custom binary segmentation'}")
    print(f"Simulations per condition: {n_simulations:,}")
    print(f"Jump sizes tested: {jump_sizes}")
    print()

    # --- Per-benchmark analysis ---
    for bench_name, cfg in BENCHMARK_CONFIGS.items():
        print(f"\n{'─' * 72}")
        print(f"  {bench_name}")
        print(f"  n={cfg['n']}, total_slope={cfg['total_slope']:.3f}, "
              f"noise_std={cfg['noise_std_estimate']:.4f}, R²={cfg['r_squared']:.3f}")
        print(f"{'─' * 72}")

        result = power_analysis(
            n=cfg["n"],
            slope=cfg["total_slope"],
            noise_std=cfg["noise_std_estimate"],
            jump_sizes=jump_sizes,
            n_simulations=n_simulations,
            min_segment=2,
            penalty=2.0,
            use_ruptures=False,  # Match Experiment 4's custom implementation
            seed=42,
        )

        # Store benchmark metadata alongside the power results
        result["benchmark_config"] = {
            "slope_per_year": cfg["slope_per_year"],
            "total_slope": cfg["total_slope"],
            "noise_std": cfg["noise_std_estimate"],
            "r_squared": cfg["r_squared"],
            "time_span_years": round(cfg["time_span_years"], 2),
        }

        all_results["benchmark_analyses"][bench_name] = result

        # Print table
        print(f"\n  False positive rate (jump=0): {result['false_positive_rate']:.4f}")
        print()
        print(f"  {'Jump Size':>10}  {'Power (any)':>12}  {'Power (near)':>13}  {'Power (exact)':>14}")
        print(f"  {'─' * 10}  {'─' * 12}  {'─' * 13}  {'─' * 14}")
        for cond in result["conditions"]:
            marker = " <-- 80%" if cond["power_any_detection"] >= 0.80 and (
                cond is result["conditions"][0] or
                result["conditions"][result["conditions"].index(cond) - 1]["power_any_detection"] < 0.80
            ) else ""
            print(f"  {cond['jump_size']:>10.2f}  {cond['power_any_detection']:>12.4f}  "
                  f"{cond['power_near_true_location']:>13.4f}  {cond['power_exact_location']:>14.4f}{marker}")

        mde_any = result.get("mde_any_detection_80pct")
        mde_near = result.get("mde_near_location_80pct")
        print(f"\n  MDE at 80% power (any detection): "
              f"{mde_any:.2f}" if mde_any else "\n  MDE at 80% power (any detection): >0.30 (not reached)")
        print(f"  MDE at 80% power (near true loc):  "
              f"{mde_near:.2f}" if mde_near else f"  MDE at 80% power (near true loc):  >0.30 (not reached)")

    # --- General sample-size analysis (using moderate noise) ---
    print(f"\n\n{'=' * 72}")
    print("GENERAL SAMPLE SIZE vs. POWER (noise_std=0.05, slope=0.30)")
    print("=" * 72)

    general_noise = 0.05
    general_slope = 0.30
    all_sample_sizes = sorted(set([cfg["n"] for cfg in BENCHMARK_CONFIGS.values()] + extra_sample_sizes))

    for n_size in all_sample_sizes:
        result = power_analysis(
            n=n_size,
            slope=general_slope,
            noise_std=general_noise,
            jump_sizes=jump_sizes,
            n_simulations=n_simulations,
            min_segment=2,
            penalty=2.0,
            use_ruptures=False,
            seed=42 + n_size,
        )
        all_results["general_sample_size_analysis"][f"n={n_size}"] = result

        mde = result.get("mde_any_detection_80pct")
        mde_str = f"{mde:.2f}" if mde else ">0.30"
        powers = [c["power_any_detection"] for c in result["conditions"]]
        print(f"  n={n_size:>3d}  |  FPR={result['false_positive_rate']:.3f}  |  "
              f"MDE(80%)={mde_str:>5s}  |  Power at jumps: "
              + "  ".join(f"{p:.2f}" for p in powers))

    # --- Interpretation ---
    print(f"\n\n{'=' * 72}")
    print("INTERPRETATION")
    print("=" * 72)
    print()

    for bench_name, cfg in BENCHMARK_CONFIGS.items():
        result = all_results["benchmark_analyses"][bench_name]
        mde = result.get("mde_any_detection_80pct")
        n = cfg["n"]
        noise = cfg["noise_std_estimate"]
        if mde:
            print(f"  {bench_name} (n={n}):")
            print(f"    Noise std: {noise:.4f}, MDE: {mde:.2f}")
            print(f"    A jump < {mde:.2f} score units would go undetected >20% of the time.")
            print(f"    Jump/noise ratio at MDE: {mde/noise:.1f}x the noise level.")
        else:
            print(f"  {bench_name} (n={n}):")
            print(f"    Noise std: {noise:.4f}")
            print(f"    Even a 0.30-point jump would go undetected >20% of the time.")
            print(f"    With this sample size and noise, binary segmentation has")
            print(f"    very limited power for change-point detection.")
        print()

    print("  Key takeaway:")
    print("  The null result in Experiment 4 (zero change points) is CONSISTENT")
    print("  with two interpretations:")
    print("    (a) There truly are no discontinuities in frontier AI trajectories, OR")
    print("    (b) Discontinuities exist but are smaller than our minimum detectable")
    print("        effect, given the small sample sizes (n=7-19).")
    print()
    print("  For reference, Epoch AI's April 2024 analysis reported a potential")
    print("  discontinuity on their COMPOSITE index (aggregating many benchmarks),")
    print("  which would boost signal-to-noise. Individual benchmarks analyzed")
    print("  separately, as in our study, have substantially less power.")
    print()

    return all_results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    results = run_full_power_analysis()

    # Save results
    project_root = Path(__file__).parent.parent.parent
    output_path = project_root / "data" / "experiments" / "power_analysis_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResults saved to: {output_path}")
    print("Done.")
