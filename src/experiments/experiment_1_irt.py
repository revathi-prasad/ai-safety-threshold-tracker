"""
Experiment 1: Item Response Theory Applied to AI Benchmark Data

Question: Does applying IRT to capability benchmarks reveal measurement quality
issues? Specifically:
- Do different benchmarks measure the same latent "ability"?
- Are benchmark scores as reported (raw accuracy) misleading about model ranking?
- Can IRT identify models that are suspiciously over- or under-performing?

Adaptation: We don't have individual item-level responses (which is what traditional
IRT requires). Instead, we adapt IRT concepts to work with:
- Multiple BENCHMARK scores per model (treating benchmarks as "items")
- The key insight: if two benchmarks measure the same thing, models should rank
  similarly on both. IRT can quantify how well they agree.

Methods:
1. Cross-benchmark rank correlation analysis
2. Latent ability estimation (factor analysis on benchmark scores)
3. Model-benchmark residual analysis (which models over/underperform?)
4. Benchmark discrimination analysis (which benchmarks differentiate models best?)

Data: Epoch AI benchmark_runs.csv (695 runs, 119 models, 10 benchmarks)
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import stats


# =============================================================================
# DATA PREPARATION
# =============================================================================

def build_model_benchmark_matrix(csv_path: Path) -> Tuple[pd.DataFrame, Dict]:
    """
    Build a matrix of model × benchmark scores.

    Each cell is the BEST score a model achieved on that benchmark.
    Models with scores on fewer than 2 benchmarks are excluded.
    """
    import csv as csv_module

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv_module.DictReader(f)
        for row in reader:
            task = row.get("task", "").strip()
            score_str = row.get("best_score", row.get("Best score (across scorers)", ""))
            model = row.get("Model", "Unknown")
            org = row.get("Organization", "Unknown")

            try:
                score = float(score_str)
            except (ValueError, TypeError):
                continue

            rows.append({
                "model": model,
                "benchmark": task,
                "score": score,
                "organization": org,
            })

    df = pd.DataFrame(rows)

    # Pivot: model × benchmark, taking best score per model per benchmark
    matrix = df.pivot_table(
        index="model", columns="benchmark", values="score", aggfunc="max"
    )

    # Filter: keep only models with 2+ benchmark scores
    matrix = matrix.dropna(thresh=2)

    # Filter: keep only benchmarks with 10+ models
    matrix = matrix.loc[:, matrix.count() >= 10]

    # Model metadata
    model_meta = df.drop_duplicates("model").set_index("model")[["organization"]]

    return matrix, {"total_models": len(matrix), "benchmarks": list(matrix.columns)}


# =============================================================================
# ANALYSIS 1: Cross-Benchmark Rank Correlations
# =============================================================================

def rank_correlation_analysis(matrix: pd.DataFrame) -> Dict:
    """
    Compute pairwise Spearman rank correlations between benchmarks.

    If benchmarks measure the same "ability", they should correlate highly.
    Low correlations suggest benchmarks measure different constructs.
    """
    # Only use models present in both benchmarks for each pair
    benchmarks = matrix.columns.tolist()
    n = len(benchmarks)

    correlations = pd.DataFrame(np.ones((n, n)), index=benchmarks, columns=benchmarks)
    p_values = pd.DataFrame(np.zeros((n, n)), index=benchmarks, columns=benchmarks)
    shared_models = pd.DataFrame(np.zeros((n, n), dtype=int), index=benchmarks, columns=benchmarks)

    for i in range(n):
        for j in range(i + 1, n):
            bi, bj = benchmarks[i], benchmarks[j]
            # Get models with scores on both
            mask = matrix[[bi, bj]].notna().all(axis=1)
            shared = mask.sum()
            shared_models.loc[bi, bj] = shared
            shared_models.loc[bj, bi] = shared

            if shared >= 5:
                rho, p = stats.spearmanr(matrix.loc[mask, bi], matrix.loc[mask, bj])
                correlations.loc[bi, bj] = rho
                correlations.loc[bj, bi] = rho
                p_values.loc[bi, bj] = p
                p_values.loc[bj, bi] = p
            else:
                correlations.loc[bi, bj] = np.nan
                correlations.loc[bj, bi] = np.nan

    return {
        "correlations": correlations,
        "p_values": p_values,
        "shared_models": shared_models,
    }


# =============================================================================
# ANALYSIS 2: Latent Ability Estimation
# =============================================================================

def estimate_latent_ability(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate a latent "ability" score for each model using PCA/factor analysis.

    If benchmarks measure a common underlying ability, the first principal component
    should explain a large fraction of variance.
    """
    # Standardize each benchmark (z-scores)
    standardized = (matrix - matrix.mean()) / matrix.std()

    # Fill NaN with 0 (neutral) for PCA
    filled = standardized.fillna(0)

    # PCA using SVD
    U, S, Vt = np.linalg.svd(filled.values, full_matrices=False)

    # Variance explained
    explained_variance = (S ** 2) / np.sum(S ** 2)

    # First PC scores = latent ability estimate
    pc1_scores = U[:, 0] * S[0]

    # Loadings (how much each benchmark loads on PC1)
    loadings = Vt[0, :]

    results = pd.DataFrame({
        "model": matrix.index,
        "latent_ability_pc1": pc1_scores,
    }).set_index("model")

    # Add original benchmark percentile ranks
    for col in matrix.columns:
        results[f"rank_{col}"] = matrix[col].rank(pct=True, na_option="keep")

    results["raw_mean_rank"] = matrix.rank(pct=True, na_option="keep").mean(axis=1)

    return results, {
        "explained_variance": explained_variance.tolist()[:5],
        "pc1_explained": float(explained_variance[0]),
        "pc2_explained": float(explained_variance[1]) if len(explained_variance) > 1 else 0,
        "loadings": {col: float(loadings[i]) for i, col in enumerate(matrix.columns)},
    }


# =============================================================================
# ANALYSIS 3: Residual Analysis
# =============================================================================

def residual_analysis(matrix: pd.DataFrame,
                      latent_scores: pd.DataFrame) -> pd.DataFrame:
    """
    Find models that over- or under-perform relative to their latent ability.

    Large positive residuals = model does better on this benchmark than expected.
    Large negative residuals = model does worse than expected.
    Suspicious patterns: model aces one benchmark but fails others.
    """
    residuals = pd.DataFrame(index=matrix.index, columns=matrix.columns)

    for col in matrix.columns:
        # For models with scores on this benchmark
        mask = matrix[col].notna()
        if mask.sum() < 5:
            continue

        scores = matrix.loc[mask, col]
        abilities = latent_scores.loc[mask, "latent_ability_pc1"]

        # Linear regression: expected_score = a + b * ability
        slope, intercept, _, _, _ = stats.linregress(abilities, scores)
        predicted = intercept + slope * abilities
        residuals.loc[mask, col] = scores - predicted

    return residuals


# =============================================================================
# ANALYSIS 4: Benchmark Discrimination
# =============================================================================

def benchmark_discrimination(matrix: pd.DataFrame) -> Dict:
    """
    How well does each benchmark discriminate between models?

    A good benchmark has high variance in scores and differentiates
    high-ability from low-ability models.
    """
    results = {}
    for col in matrix.columns:
        scores = matrix[col].dropna()
        if len(scores) < 5:
            continue

        results[col] = {
            "n_models": len(scores),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "range": float(scores.max() - scores.min()),
            # Coefficient of variation (higher = more discriminating)
            "cv": float(scores.std() / scores.mean()) if scores.mean() > 0 else 0,
            # Interquartile range
            "iqr": float(scores.quantile(0.75) - scores.quantile(0.25)),
        }

    return results


# =============================================================================
# ANALYSIS 5: Rank Reordering (Key PSN-IRT Finding)
# =============================================================================

def rank_reordering_analysis(matrix: pd.DataFrame,
                              latent_scores: pd.DataFrame) -> Dict:
    """
    Do model rankings change when using latent ability vs raw benchmark scores?

    This is the key finding from PSN-IRT (arXiv:2505.15055):
    they found 23-31% rank reorderings. We test if this holds.
    """
    results = {}
    for col in matrix.columns:
        mask = matrix[col].notna()
        if mask.sum() < 10:
            continue

        raw_ranks = matrix.loc[mask, col].rank(ascending=False)
        ability_ranks = latent_scores.loc[mask, "latent_ability_pc1"].rank(ascending=False)

        # Count rank changes
        rank_changes = (raw_ranks - ability_ranks).abs()
        n_reordered = (rank_changes > 0).sum()
        pct_reordered = n_reordered / len(raw_ranks) * 100

        # Kendall's tau
        tau, p_tau = stats.kendalltau(raw_ranks, ability_ranks)

        results[col] = {
            "n_models": int(mask.sum()),
            "n_reordered": int(n_reordered),
            "pct_reordered": float(pct_reordered),
            "mean_rank_change": float(rank_changes.mean()),
            "max_rank_change": float(rank_changes.max()),
            "kendall_tau": float(tau),
            "kendall_p": float(p_tau),
        }

    return results


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_experiment(csv_path: Path) -> Dict:
    """Run the full IRT analysis."""
    results = {
        "experiment": "Experiment 1: IRT-Inspired Analysis of AI Benchmarks",
        "date": datetime.now().isoformat(),
        "data_source": str(csv_path),
        "method": "Cross-benchmark correlation + PCA latent ability + residual analysis + rank reordering",
        "note": "Adapted IRT concepts to aggregate benchmark scores (not individual items)",
    }

    # Build matrix
    print("Building model × benchmark matrix...")
    matrix, meta = build_model_benchmark_matrix(csv_path)
    results["data"] = meta
    print(f"  Matrix: {matrix.shape[0]} models × {matrix.shape[1]} benchmarks")

    # Analysis 1: Rank correlations
    print("\nAnalysis 1: Cross-benchmark rank correlations...")
    corr_results = rank_correlation_analysis(matrix)
    corr_df = corr_results["correlations"]
    shared_df = corr_results["shared_models"]

    print(f"\nPairwise Spearman correlations (benchmarks with 10+ shared models):")
    print(f"{'Benchmark A':<35} {'Benchmark B':<35} {'rho':<8} {'n':<6}")
    print("-" * 84)

    corr_pairs = []
    for i, bi in enumerate(corr_df.columns):
        for j, bj in enumerate(corr_df.columns):
            if j > i:
                rho = corr_df.loc[bi, bj]
                n = shared_df.loc[bi, bj]
                if not np.isnan(rho) and n >= 10:
                    corr_pairs.append((bi, bj, rho, n))

    corr_pairs.sort(key=lambda x: x[2], reverse=True)
    for bi, bj, rho, n in corr_pairs:
        print(f"  {bi:<33} {bj:<33} {rho:>6.3f}  {int(n):<4}")

    results["rank_correlations"] = [
        {"benchmark_a": bi, "benchmark_b": bj, "rho": float(rho), "n_shared": int(n)}
        for bi, bj, rho, n in corr_pairs
    ]

    # Analysis 2: Latent ability
    print("\nAnalysis 2: Latent ability estimation (PCA)...")
    latent_scores, pca_meta = estimate_latent_ability(matrix)
    results["pca"] = pca_meta
    print(f"  PC1 explains {pca_meta['pc1_explained']*100:.1f}% of variance")
    if pca_meta["pc2_explained"] > 0:
        print(f"  PC2 explains {pca_meta['pc2_explained']*100:.1f}% of variance")
    print(f"  Loadings:")
    for bench, loading in sorted(pca_meta["loadings"].items(), key=lambda x: abs(x[1]), reverse=True):
        print(f"    {bench:<35} {loading:>6.3f}")

    # Analysis 3: Residuals
    print("\nAnalysis 3: Residual analysis (over/underperforming models)...")
    residuals = residual_analysis(matrix, latent_scores)

    # Find extreme residuals
    extreme_residuals = []
    for col in residuals.columns:
        col_res = residuals[col].dropna()
        if len(col_res) < 5:
            continue
        threshold = col_res.std() * 2
        outliers = col_res[col_res.abs() > threshold]
        for model, res in outliers.items():
            extreme_residuals.append({
                "model": model,
                "benchmark": col,
                "residual": float(res),
                "direction": "overperforms" if res > 0 else "underperforms",
            })

    extreme_residuals.sort(key=lambda x: abs(x["residual"]), reverse=True)
    if extreme_residuals:
        print(f"  Top outliers (|residual| > 2 std):")
        for er in extreme_residuals[:10]:
            print(f"    {er['model']:<30} {er['direction']:<15} on {er['benchmark']:<30} "
                  f"(residual={er['residual']:.3f})")

    results["extreme_residuals"] = extreme_residuals[:20]

    # Analysis 4: Discrimination
    print("\nAnalysis 4: Benchmark discrimination...")
    disc = benchmark_discrimination(matrix)
    print(f"{'Benchmark':<35} {'CV':<8} {'Range':<8} {'IQR':<8} {'n':<6}")
    print("-" * 65)
    for bench in sorted(disc.keys(), key=lambda b: disc[b]["cv"], reverse=True):
        d = disc[bench]
        print(f"  {bench:<33} {d['cv']:<8.3f} {d['range']:<8.3f} {d['iqr']:<8.3f} {d['n_models']:<4}")

    results["discrimination"] = disc

    # Analysis 5: Rank reordering
    print("\nAnalysis 5: Rank reordering (raw vs latent ability)...")
    reorder = rank_reordering_analysis(matrix, latent_scores)
    print(f"{'Benchmark':<35} {'% Reordered':<14} {'Mean Δrank':<12} {'Kendall τ':<10}")
    print("-" * 71)
    for bench in sorted(reorder.keys(), key=lambda b: reorder[b]["pct_reordered"], reverse=True):
        r = reorder[bench]
        print(f"  {bench:<33} {r['pct_reordered']:<14.1f} {r['mean_rank_change']:<12.1f} "
              f"{r['kendall_tau']:<10.3f}")

    results["rank_reordering"] = reorder

    # Average reordering
    if reorder:
        avg_reorder = np.mean([r["pct_reordered"] for r in reorder.values()])
        results["summary"] = {
            "average_rank_reordering_pct": float(avg_reorder),
            "pc1_variance_explained": pca_meta["pc1_explained"],
            "n_extreme_residuals": len(extreme_residuals),
            "key_finding": (
                f"Average rank reordering: {avg_reorder:.1f}% when using latent ability vs raw scores. "
                f"PC1 explains {pca_meta['pc1_explained']*100:.1f}% of variance across benchmarks. "
                f"Found {len(extreme_residuals)} extreme residuals (potential measurement anomalies)."
            ),
        }
        print(f"\n{'='*60}")
        print(f"KEY FINDING: {results['summary']['key_finding']}")

    return results


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    csv_path = project_root / "data" / "raw" / "epoch_ai_benchmark_runs.csv"

    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found")
        exit(1)

    results = run_experiment(csv_path)

    output_path = project_root / "data" / "experiments" / "experiment_1_irt_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")
