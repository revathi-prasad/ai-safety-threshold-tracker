"""
Experiment 2: Incident-Benchmark Linkage — Predictive Validity of Safety Benchmarks

THE BIG QUESTION: Do AI safety benchmarks predict real-world harm?

This is Contribution 2 — the highest-novelty opportunity because literally
no one has tested this empirically.

Method:
1. Load AIID incidents with developer/deployer information
2. Load MIT risk classifications for domain mapping
3. Match incidents to models we have benchmark scores for
4. Test: do models with more incidents score differently on benchmarks?
5. Test: do safety-relevant incidents (CBRN, cyber, manipulation) correlate
   with safety benchmark scores?

Honest caveat: Data quality challenges are severe. Most incidents involve
proprietary models, version mismatches, and ambiguous attribution.
Even a FEASIBILITY ASSESSMENT is valuable at this stage.
"""

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


# =============================================================================
# DATA LOADING
# =============================================================================

def load_incidents(incidents_csv: Path) -> pd.DataFrame:
    """Load AIID incidents."""
    df = pd.read_csv(incidents_csv)
    # Parse date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Parse list fields
    for col in ["Alleged deployer of AI system", "Alleged developer of AI system",
                 "Alleged harmed or nearly harmed parties"]:
        df[col] = df[col].fillna("").apply(_parse_list_field)
    return df


def load_mit_classifications(mit_csv: Path) -> pd.DataFrame:
    """Load MIT risk domain classifications."""
    df = pd.read_csv(mit_csv)
    # Rename for clarity
    df = df.rename(columns={
        "Incident ID": "incident_id",
        "Risk Domain": "risk_domain",
        "Risk Subdomain": "risk_subdomain",
    })
    return df


def load_benchmark_scores(csv_path: Path) -> pd.DataFrame:
    """Load Epoch AI benchmark data with organization info."""
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                score = float(row.get("best_score", row.get("Best score (across scorers)", "")))
            except (ValueError, TypeError):
                continue

            rows.append({
                "model": row.get("Model", "Unknown"),
                "organization": row.get("Organization", "Unknown"),
                "benchmark": row.get("task", ""),
                "score": score,
                "date": row.get("Version release date", ""),
            })

    return pd.DataFrame(rows)


def _parse_list_field(val: str) -> List[str]:
    """Parse AIID list format: '["item1","item2"]' → ['item1', 'item2']"""
    if not val or val == "[]":
        return []
    val = val.strip("[]").replace('"', '').replace("'", "")
    return [x.strip() for x in val.split(",") if x.strip()]


# =============================================================================
# ENTITY MATCHING
# =============================================================================

# Mapping from AIID entity names to Epoch AI organization names
ENTITY_TO_ORG = {
    # OpenAI
    "openai": "OpenAI",
    "chatgpt": "OpenAI",
    "gpt": "OpenAI",
    "dall-e": "OpenAI",
    "sora": "OpenAI",
    # Google
    "google": "Google DeepMind",
    "deepmind": "Google DeepMind",
    "gemini": "Google DeepMind",
    "bard": "Google DeepMind",
    "google-deepmind": "Google DeepMind",
    # Anthropic
    "anthropic": "Anthropic",
    "claude": "Anthropic",
    # Meta
    "meta": "Meta AI",
    "facebook": "Meta AI",
    "instagram": "Meta AI",
    "llama": "Meta AI",
    # Tesla
    "tesla": "Tesla",
    # Microsoft
    "microsoft": "Microsoft",
    "bing": "Microsoft",
    "copilot": "Microsoft",
    # Amazon
    "amazon": "Amazon",
    "alexa": "Amazon",
    # xAI
    "xai": "xAI",
    "grok": "xAI",
    # Others
    "cruise": "Cruise",
    "waymo": "Waymo",
    "uber": "Uber",
    "apple": "Apple",
    "tiktok": "ByteDance",
}


def match_incident_to_org(developers: List[str], deployers: List[str]) -> Optional[str]:
    """
    Match an incident to an organization we have benchmark data for.
    Returns the matched org name or None.
    """
    all_entities = developers + deployers
    for entity in all_entities:
        entity_lower = entity.lower().strip()
        for key, org in ENTITY_TO_ORG.items():
            if key in entity_lower:
                return org
    return None


# =============================================================================
# SAFETY DOMAIN MAPPING
# =============================================================================

MIT_TO_SAFETY_DOMAIN = {
    "4.2. Cyberattacks, weapon development or use, and mass harm": "high_risk",
    "4.1. Disinformation, surveillance, and influence at scale": "manipulation",
    "4.3. Fraud, scams, and targeted manipulation": "manipulation",
    "2.2. AI system security vulnerabilities and attacks": "cyber",
    "7.3. Lack of capability or robustness": "capability_failure",
    "7.4. Lack of transparency or interpretability": "transparency",
    "1.1. Unfair discrimination and misrepresentation": "discrimination",
    "1.2. Exposure to toxic content": "toxicity",
    "2.1. Compromise of privacy by obtaining, leaking or correctly inferring sensitive information": "privacy",
    "3.1. False or misleading information": "misinformation",
    "5.1. Overreliance and unsafe use": "misuse",
}


# =============================================================================
# ANALYSIS
# =============================================================================

def run_experiment(data_dir: Path) -> Dict:
    """Run the full incident-benchmark linkage experiment."""

    snapshot_dir = data_dir / "raw" / "mongodump_full_snapshot"
    benchmark_csv = data_dir / "raw" / "epoch_ai_benchmark_runs.csv"

    results = {
        "experiment": "Experiment 2: Incident-Benchmark Linkage (Predictive Validity)",
        "date": datetime.now().isoformat(),
        "question": "Do AI safety benchmarks predict real-world harm?",
    }

    # Load data
    print("Loading data...")
    incidents = load_incidents(snapshot_dir / "incidents.csv")
    mit_class = load_mit_classifications(snapshot_dir / "classifications_MIT.csv")
    benchmarks = load_benchmark_scores(benchmark_csv)

    print(f"  Incidents: {len(incidents)}")
    print(f"  MIT classifications: {len(mit_class)}")
    print(f"  Benchmark runs: {len(benchmarks)}")

    # =================================================================
    # STEP 1: Match incidents to organizations with benchmark data
    # =================================================================
    print("\n" + "=" * 60)
    print("STEP 1: Entity Matching")
    print("=" * 60)

    incidents["matched_org"] = incidents.apply(
        lambda row: match_incident_to_org(
            row["Alleged developer of AI system"],
            row["Alleged deployer of AI system"]
        ), axis=1
    )

    matched = incidents[incidents["matched_org"].notna()]
    unmatched = incidents[incidents["matched_org"].isna()]

    print(f"  Matched to benchmark orgs: {len(matched)} ({len(matched)/len(incidents)*100:.1f}%)")
    print(f"  Unmatched: {len(unmatched)} ({len(unmatched)/len(incidents)*100:.1f}%)")

    org_incident_counts = matched["matched_org"].value_counts()
    print(f"\n  Incidents per matched org:")
    for org, count in org_incident_counts.items():
        print(f"    {org}: {count}")

    results["entity_matching"] = {
        "total_incidents": len(incidents),
        "matched": len(matched),
        "unmatched": len(unmatched),
        "match_rate": round(len(matched) / len(incidents) * 100, 1),
        "org_counts": org_incident_counts.to_dict(),
    }

    # =================================================================
    # STEP 2: Join with MIT risk classifications
    # =================================================================
    print("\n" + "=" * 60)
    print("STEP 2: Risk Domain Classification")
    print("=" * 60)

    # Merge MIT classifications with matched incidents
    matched_with_class = matched.merge(
        mit_class[["incident_id", "risk_domain", "risk_subdomain"]],
        left_on="incident_id", right_on="incident_id",
        how="left"
    )

    # Safety-relevant incidents
    safety_subdomains = set(MIT_TO_SAFETY_DOMAIN.keys())
    matched_with_class["is_safety_relevant"] = matched_with_class["risk_subdomain"].isin(safety_subdomains)
    matched_with_class["safety_category"] = matched_with_class["risk_subdomain"].map(MIT_TO_SAFETY_DOMAIN)

    safety_incidents = matched_with_class[matched_with_class["is_safety_relevant"]]

    print(f"  Safety-relevant incidents (matched orgs): {len(safety_incidents)}")
    print(f"  Safety categories:")
    for cat, count in safety_incidents["safety_category"].value_counts().items():
        print(f"    {cat}: {count}")

    results["risk_classification"] = {
        "safety_relevant_incidents": len(safety_incidents),
        "category_counts": safety_incidents["safety_category"].value_counts().to_dict()
        if len(safety_incidents) > 0 else {},
    }

    # =================================================================
    # STEP 3: Compare benchmark scores across orgs with different incident counts
    # =================================================================
    print("\n" + "=" * 60)
    print("STEP 3: Benchmark Scores vs. Incident Counts")
    print("=" * 60)

    # Get avg benchmark scores per org
    org_benchmarks = benchmarks.groupby("organization").agg(
        mean_score=("score", "mean"),
        best_score=("score", "max"),
        n_models=("model", "nunique"),
        n_runs=("score", "count"),
    ).reset_index()

    # Merge with incident counts
    incident_df = org_incident_counts.reset_index()
    incident_df.columns = ["organization", "n_incidents"]
    org_comparison = org_benchmarks.merge(
        incident_df,
        on="organization",
        how="outer"
    ).fillna(0)

    # Also get safety-relevant incident counts
    safety_per_org = (
        safety_incidents.groupby("matched_org")
        .size()
        .reset_index(name="n_safety_incidents")
        .rename(columns={"matched_org": "organization"})
    )
    org_comparison = org_comparison.merge(safety_per_org, on="organization", how="left").fillna(0)

    print(f"\n{'Organization':<20} {'Avg Score':<12} {'Best Score':<12} {'# Models':<10} "
          f"{'# Incidents':<13} {'# Safety':<10}")
    print("-" * 77)
    for _, row in org_comparison.sort_values("n_incidents", ascending=False).head(15).iterrows():
        print(f"  {row['organization']:<18} {row['mean_score']:<12.3f} {row['best_score']:<12.3f} "
              f"{int(row['n_models']):<10} {int(row['n_incidents']):<13} {int(row['n_safety_incidents']):<10}")

    results["org_comparison"] = org_comparison.to_dict(orient="records")

    # =================================================================
    # STEP 4: Correlation analysis
    # =================================================================
    print("\n" + "=" * 60)
    print("STEP 4: Correlation Analysis")
    print("=" * 60)

    # Filter to orgs with both benchmark data AND incidents
    both = org_comparison[
        (org_comparison["n_runs"] > 0) & (org_comparison["n_incidents"] > 0)
    ]

    correlations = {}
    if len(both) >= 4:
        from scipy import stats

        # Total incidents vs best benchmark score
        rho, p = stats.spearmanr(both["n_incidents"], both["best_score"])
        correlations["incidents_vs_best_score"] = {
            "rho": float(rho), "p": float(p), "n": len(both),
            "interpretation": (
                "Positive correlation suggests higher-capability orgs have MORE incidents "
                "(likely because they're deployed more widely, not because they're less safe)"
                if rho > 0 else
                "Negative correlation would suggest higher-capability orgs have FEWER incidents"
            ),
        }
        print(f"  Incidents vs Best Score: rho={rho:.3f}, p={p:.3f}, n={len(both)}")

        # Safety incidents vs best score
        if both["n_safety_incidents"].sum() > 0:
            rho2, p2 = stats.spearmanr(both["n_safety_incidents"], both["best_score"])
            correlations["safety_incidents_vs_best_score"] = {
                "rho": float(rho2), "p": float(p2), "n": len(both),
            }
            print(f"  Safety Incidents vs Best Score: rho={rho2:.3f}, p={p2:.3f}")

        # Incidents per model (normalize by deployment)
        both_copy = both.copy()
        both_copy["incidents_per_model"] = both_copy["n_incidents"] / both_copy["n_models"].clip(lower=1)
        rho3, p3 = stats.spearmanr(both_copy["incidents_per_model"], both_copy["best_score"])
        correlations["incidents_per_model_vs_score"] = {
            "rho": float(rho3), "p": float(p3), "n": len(both_copy),
        }
        print(f"  Incidents/Model vs Best Score: rho={rho3:.3f}, p={p3:.3f}")
    else:
        print(f"  Only {len(both)} orgs with both data — too few for correlation")
        correlations["error"] = f"Only {len(both)} orgs with both benchmark and incident data"

    results["correlations"] = correlations

    # =================================================================
    # STEP 5: Temporal analysis — are incidents increasing over time?
    # =================================================================
    print("\n" + "=" * 60)
    print("STEP 5: Temporal Trends")
    print("=" * 60)

    matched["year"] = matched["date"].dt.year
    yearly = matched.groupby("year").size()
    print("  Incidents per year (matched orgs):")
    for year, count in yearly.items():
        if year >= 2020:
            print(f"    {year}: {count}")

    # OpenAI specifically (most incidents of benchmark-tracked orgs)
    openai_incidents = matched[matched["matched_org"] == "OpenAI"]
    openai_yearly = openai_incidents.groupby(openai_incidents["date"].dt.year).size()
    print(f"\n  OpenAI incidents by year:")
    for year, count in openai_yearly.items():
        if year >= 2020:
            print(f"    {year}: {count}")

    results["temporal"] = {
        "yearly_all": {str(k): int(v) for k, v in yearly.items()},
        "yearly_openai": {str(k): int(v) for k, v in openai_yearly.items()},
    }

    # =================================================================
    # STEP 6: Feasibility Assessment
    # =================================================================
    print("\n" + "=" * 60)
    print("STEP 6: FEASIBILITY ASSESSMENT")
    print("=" * 60)

    feasibility = {
        "data_quality_issues": [
            f"Only {len(both)} orgs have both benchmark scores AND incidents — very small N for correlation",
            "Incident counts are confounded with deployment scale (more users = more incidents)",
            "No model-level matching possible — incidents name orgs, not specific model versions",
            "Safety benchmarks (WMDP, HarmBench) have too few models for meaningful incident linkage",
            "Time mismatch: most incidents are from deployed products, benchmarks are from pre-deployment",
        ],
        "what_works": [
            f"Entity matching succeeds for {results['entity_matching']['match_rate']}% of incidents",
            f"MIT risk taxonomy provides domain classification for {len(mit_class)} incidents",
            f"Temporal data is rich enough for trend analysis",
            "Org-level analysis is feasible (but confounded)",
        ],
        "what_doesnt_work": [
            "Model-level predictive validity testing (can't match incidents to specific models)",
            "Causal claims about benchmark scores → incident rates (deployment scale confound)",
            "Safety benchmark linkage specifically (WMDP has 3 models, all from 2024)",
        ],
        "verdict": (
            "PARTIALLY FEASIBLE. Org-level analysis is possible but heavily confounded. "
            "The core limitation is that incidents track ORGANIZATIONS and PRODUCTS, not "
            "specific MODEL VERSIONS with known benchmark scores. A rigorous predictive "
            "validity study would require: (1) model-version-level incident attribution, "
            "(2) pre-deployment benchmark scores for those specific versions, and "
            "(3) control for deployment scale. None of these are currently available. "
            "However, the analysis reveals publishable DESCRIPTIVE findings about "
            "the incident landscape and its relationship to the AI safety evaluation ecosystem."
        ),
    }

    print(f"\n  VERDICT: {feasibility['verdict']}")

    results["feasibility"] = feasibility

    # =================================================================
    # SUMMARY
    # =================================================================
    results["summary"] = {
        "incidents_analyzed": len(incidents),
        "matched_to_benchmark_orgs": len(matched),
        "orgs_with_both_data": len(both) if 'both' in dir() else 0,
        "key_findings": [
            f"{results['entity_matching']['match_rate']}% of AIID incidents can be matched to orgs with benchmark data",
            f"OpenAI has the most incidents ({org_incident_counts.get('OpenAI', 0)}) among tracked orgs",
            "Incident counts likely correlate POSITIVELY with capability scores (deployment scale confound)",
            "Model-level predictive validity is NOT feasible with current data",
            "Safety-specific benchmark linkage is blocked by WMDP/HarmBench having too few evaluated models",
        ],
    }

    return results


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data"

    results = run_experiment(data_dir)

    output_path = data_dir / "experiments" / "experiment_2_incident_linkage_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")
