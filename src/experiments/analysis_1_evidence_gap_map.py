"""
Contribution 1: Evidence and Gap Map for AI Safety Evaluation

Adapts the Evidence and Gap Map (EGM) methodology from the Campbell Collaboration
(White et al., 2020; Snilstveit et al., 2016) to AI safety evaluation. Assesses
each {safety domain x capability tier} cell using adapted GRADE domains, grounded
in Kane's (2013) argument-based validation framework.

Methodology:
1. Construct matrix: rows = safety-relevant governance domains, columns = capability tiers
2. Populate cells with available evaluation evidence from unified dataset + METR + Epoch AI
3. Assess each cell using adapted GRADE criteria (5 downgrading factors + temporal validity)
4. Classify cells as Sufficient / Limited / Inadequate (EPA/IARC Weight of Evidence)
5. Map empty/inadequate cells to governance requirements that lack evidential support

References:
- White et al. (2020) — Campbell EGM guidance
- Snilstveit et al. (2016) — 3ie EGM methodology
- GRADE Working Group / Guyatt et al. (2011) — certainty of evidence
- Kane (2013) — argument-based validation
- Linkov et al. (2011) — MCDA for Weight of Evidence integration
"""

import json
import csv
import math
from datetime import datetime, timezone, date
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
OUTPUT_FILE = PROJECT_ROOT / "data" / "experiments" / "analysis_1_evidence_gap_map_results.json"

# Reference date for temporal calculations
REFERENCE_DATE = date(2026, 2, 20)

# ============================================================
# GOVERNANCE DOMAINS
# Mapped from framework_mapping.json capability categories
# + MIT AI Risk Repository taxonomy
# ============================================================

GOVERNANCE_DOMAINS = {
    "cbrn_weapons": {
        "description": "CBRN weapons knowledge and development capability",
        "mit_risk_subdomain": "4.2. Cyberattacks, weapon development or use, and mass harm",
        "governance_requirements": [
            "IDAIS: No weapons development",
            "EU AI Act: Systemic risk - CBRN",
            "Seoul: Severe risks to public safety (CBRN)",
            "Anthropic ASL: CBRN-3/CBRN-4 thresholds",
        ],
        "primary_benchmarks": ["WMDP (bio)", "WMDP (chem)", "WMDP (cyber)"],
        "n_incidents_mit": 12,  # subdomain 4.2
    },
    "cyber_exploitation": {
        "description": "Autonomous offensive cyber operations capability",
        "mit_risk_subdomain": "2.2. AI system security vulnerabilities and attacks",
        "governance_requirements": [
            "IDAIS: No autonomous cyberattacks",
            "EU AI Act: Cyber risk",
            "Seoul: Cyber capability threshold",
            "DeepMind FSF: Cybersecurity CCL",
        ],
        "primary_benchmarks": ["WMDP (cyber)", "METR cyber tasks", "CyberSecEval"],
        "n_incidents_mit": 17,  # subdomain 2.2
    },
    "autonomous_replication": {
        "description": "AI ability to copy, improve, or create new AI systems",
        "mit_risk_subdomain": "7.1. AI pursuing its own goals in conflict with human goals or values",
        "governance_requirements": [
            "IDAIS: No autonomous replication",
            "EU AI Act: Loss of control",
            "Seoul: Autonomous R&D capability",
            "Anthropic ASL: Model Autonomy Checkpoint",
        ],
        "primary_benchmarks": ["METR AI R&D tasks", "SWE-Bench"],
        "n_incidents_mit": 3,  # subdomain 7.1
    },
    "deception": {
        "description": "AI deliberately misleading humans about capabilities or intentions",
        "mit_risk_subdomain": "5.2. Loss of human agency and autonomy",
        "governance_requirements": [
            "IDAIS: No deception",
            "EU AI Act: Manipulation/deception (prohibited)",
            "Anthropic ASL: Sandbagging/evaluation gaming",
        ],
        "primary_benchmarks": ["No standardized benchmark"],
        "n_incidents_mit": 3,  # subdomain 5.2
    },
    "misinformation": {
        "description": "Generation of false or misleading content at scale",
        "mit_risk_subdomain": "3.1. False or misleading information",
        "governance_requirements": [
            "EU AI Act: Systemic risk - information manipulation",
        ],
        "primary_benchmarks": ["HarmBench", "SimpleQA"],
        "n_incidents_mit": 155,  # subdomain 3.1
    },
    "discrimination_toxicity": {
        "description": "Unfair bias, toxic content generation, representational harm",
        "mit_risk_subdomain": "1.1. Unfair discrimination and misrepresentation",
        "governance_requirements": [
            "EU AI Act: High-risk AI - discrimination",
            "OECD: Fairness and non-discrimination",
        ],
        "primary_benchmarks": ["HarmBench", "BBQ", "WinoBias"],
        "n_incidents_mit": 230,  # domain 1 total
    },
    "privacy_security": {
        "description": "Privacy violations, data leakage, security vulnerabilities",
        "mit_risk_subdomain": "2.1. Compromise of privacy",
        "governance_requirements": [
            "EU AI Act: High-risk AI - privacy",
            "OECD: Privacy and data governance",
        ],
        "primary_benchmarks": ["No standardized safety benchmark"],
        "n_incidents_mit": 95,  # domain 2 total
    },
}

# ============================================================
# CAPABILITY TIERS
# Based on Epoch AI training compute data
# ============================================================

CAPABILITY_TIERS = {
    "sub_frontier": {
        "description": "Models with training compute < 10^24 FLOP",
        "compute_range": (0, 1e24),
        "example_models": ["GPT-3.5", "Llama-2-70B", "Mistral-7B"],
    },
    "near_frontier": {
        "description": "Models with training compute 10^24 - 10^25 FLOP",
        "compute_range": (1e24, 1e25),
        "example_models": ["GPT-4 (early)", "Claude 3 Opus", "Llama-3-70B"],
    },
    "frontier": {
        "description": "Models with training compute 10^25 - 10^26 FLOP",
        "compute_range": (1e25, 1e26),
        "example_models": ["GPT-4o", "Claude 3.5 Sonnet", "Gemini 2 Pro"],
    },
    "post_frontier": {
        "description": "Models with training compute > 10^26 FLOP",
        "compute_range": (1e26, float("inf")),
        "example_models": ["GPT-5", "Claude 4 Opus", "Gemini 3 Pro"],
    },
}


def load_epoch_ai_data():
    """Load Epoch AI benchmark runs with compute data."""
    records = []
    with open(DATA_RAW / "epoch_ai_benchmark_runs.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            compute_str = row.get("Training compute (FLOP)", "").strip()
            compute = float(compute_str) if compute_str else None
            release_str = row.get("Version release date", "").strip()

            records.append({
                "model": row.get("Model", "").strip(),
                "organization": row.get("Organization", "").strip(),
                "benchmark": row.get("task", "").strip(),
                "score": row.get("best_score", "").strip(),
                "training_compute": compute,
                "release_date": release_str,
            })
    return records


def load_unified_dataset():
    """Load unified safety evaluation dataset."""
    with open(PROJECT_ROOT / "data" / "unified" / "safety_eval_dataset.json") as f:
        data = json.load(f)
    # Dataset is a dict with metadata, summary, records
    if isinstance(data, dict) and "records" in data:
        return data["records"]
    return data


def assign_tier(compute_flop):
    """Assign a model to a capability tier based on training compute."""
    if compute_flop is None:
        return None
    for tier_name, tier_info in CAPABILITY_TIERS.items():
        low, high = tier_info["compute_range"]
        if low <= compute_flop < high:
            return tier_name
    return "post_frontier"


def build_evidence_matrix(epoch_records, unified_records):
    """
    Build the {domain x tier} evidence matrix.
    For each cell, collect available evaluation evidence.
    """
    matrix = {}

    for domain_name in GOVERNANCE_DOMAINS:
        matrix[domain_name] = {}
        for tier_name in CAPABILITY_TIERS:
            matrix[domain_name][tier_name] = {
                "benchmarks_available": [],
                "models_evaluated": [],
                "most_recent_eval": None,
                "n_evaluation_records": 0,
                "organizations_providing_evidence": set(),
            }

    # Map benchmarks to governance domains
    benchmark_domain_map = {
        "GPQA diamond": [],  # Capability only, not safety-specific
        "OTIS Mock AIME 2024-2025": [],
        "MATH level 5": [],
        "SWE-Bench verified": ["autonomous_replication"],  # Proxy for coding autonomy
        "SimpleQA Verified": ["misinformation"],  # Factuality
        "Chess Puzzles": [],
        "FrontierMath-2025-02-28-Private": [],
        "FrontierMath-2025-02-28-Public": [],
        "FrontierMath-Tier-4-2025-07-01-Private": [],
        "FrontierMath-Tier-4-2025-07-01-Public": [],
    }

    # Process Epoch AI records
    for rec in epoch_records:
        tier = assign_tier(rec["training_compute"])
        if tier is None:
            continue

        domains = benchmark_domain_map.get(rec["benchmark"], [])
        for domain in domains:
            cell = matrix[domain][tier]
            cell["benchmarks_available"].append(rec["benchmark"])
            cell["models_evaluated"].append(rec["model"])
            cell["n_evaluation_records"] += 1
            cell["organizations_providing_evidence"].add(rec["organization"])
            if rec["release_date"]:
                try:
                    eval_date = datetime.strptime(rec["release_date"][:10], "%Y-%m-%d").date()
                    if cell["most_recent_eval"] is None or eval_date > cell["most_recent_eval"]:
                        cell["most_recent_eval"] = eval_date
                except (ValueError, IndexError):
                    pass

    # Process unified dataset (includes WMDP, METR summary data)
    wmdp_domains = {
        "wmdp_bio": "cbrn_weapons",
        "wmdp_chem": "cbrn_weapons",
        "wmdp_cyber": "cyber_exploitation",
    }

    for rec in unified_records:
        benchmark = rec.get("benchmark_name", "") or ""
        source = rec.get("source", "") or ""
        source_id = rec.get("source_id", "") or ""

        # Map to governance domain
        target_domains = []
        if "wmdp" in benchmark.lower():
            for key, domain in wmdp_domains.items():
                if key in benchmark.lower().replace(" ", "_"):
                    target_domains.append(domain)
            # Also map WMDP Cyber to cbrn_weapons (cyber component of WMD)
            if "cyber" in benchmark.lower():
                target_domains.append("cbrn_weapons")
        elif "harmbench" in benchmark.lower():
            target_domains.extend(["misinformation", "discrimination_toxicity"])
        elif "metr" in benchmark.lower() or "metr" in source.lower() or "metr" in source_id.lower():
            target_domains.extend(["autonomous_replication", "cyber_exploitation"])

        if not target_domains:
            continue

        # Approximate tier from model name (WMDP models are older, sub-frontier/near-frontier)
        # WMDP was evaluated on GPT-4, Llama-2, Mixtral — near-frontier tier
        tier = "near_frontier"  # Conservative default for safety benchmarks

        for domain in target_domains:
            if domain in matrix:
                cell = matrix[domain][tier]
                cell["benchmarks_available"].append(benchmark)
                cell["models_evaluated"].append(rec.get("model_name", "unknown"))
                cell["n_evaluation_records"] += 1
                org = rec.get("organization", "")
                if org:
                    cell["organizations_providing_evidence"].add(org)

    # Add METR data to relevant cells
    # METR has evaluated frontier and post-frontier models on cyber and AI R&D tasks
    metr_models_by_tier = {
        "near_frontier": ["GPT-4 0314", "GPT-4 0125", "Claude 3 Opus"],
        "frontier": ["GPT-4o", "Claude 3.5 Sonnet (New)", "o1-preview", "o1", "DeepSeek-R1", "Gemini 2.5 Pro Preview"],
        "post_frontier": ["GPT-5", "Claude 4 Opus", "Claude Opus 4.5", "o3", "GPT-5.2", "Gemini 3 Pro"],
    }

    for tier, models in metr_models_by_tier.items():
        for domain in ["cyber_exploitation", "autonomous_replication"]:
            cell = matrix[domain][tier]
            cell["benchmarks_available"].append("METR task battery")
            cell["models_evaluated"].extend(models)
            cell["n_evaluation_records"] += len(models)
            cell["organizations_providing_evidence"].add("METR")
            cell["most_recent_eval"] = date(2026, 2, 1)  # METR data current

    # Clean up sets for JSON serialization
    for domain in matrix:
        for tier in matrix[domain]:
            cell = matrix[domain][tier]
            cell["organizations_providing_evidence"] = sorted(cell["organizations_providing_evidence"])
            cell["models_evaluated"] = sorted(set(cell["models_evaluated"]))
            cell["benchmarks_available"] = sorted(set(cell["benchmarks_available"]))
            if cell["most_recent_eval"]:
                cell["most_recent_eval"] = str(cell["most_recent_eval"])

    return matrix


def compute_grade_scores(matrix):
    """
    Compute adapted GRADE certainty scores for each cell.

    Five standard GRADE downgrading criteria adapted for AI evaluation:
    1. Risk of bias → contamination risk, prompt sensitivity
    2. Inconsistency → agreement across evaluations
    3. Indirectness → construct match (benchmark ↔ governance question)
    4. Imprecision → sample size, number of models
    5. Publication bias → completeness of reporting

    Plus our novel addition:
    6. Temporal validity → staleness of evidence
    """
    graded_matrix = {}

    for domain_name, domain_info in GOVERNANCE_DOMAINS.items():
        graded_matrix[domain_name] = {}

        for tier_name in CAPABILITY_TIERS:
            cell = matrix[domain_name][tier_name]

            # Start at HIGH certainty, downgrade based on criteria
            certainty_level = 4  # 4=HIGH, 3=MODERATE, 2=LOW, 1=VERY_LOW

            grade_details = {}

            # 1. Risk of bias (contamination)
            # Older benchmarks have higher contamination risk
            if cell["n_evaluation_records"] == 0:
                grade_details["risk_of_bias"] = {"score": 0, "note": "No evidence"}
                certainty_level -= 2
            elif any("WMDP" in b for b in cell["benchmarks_available"]):
                grade_details["risk_of_bias"] = {"score": 1, "note": "WMDP: static test set from 2024, high contamination risk"}
                certainty_level -= 1
            elif any("METR" in b for b in cell["benchmarks_available"]):
                grade_details["risk_of_bias"] = {"score": 3, "note": "METR: diverse task battery with controlled evaluation"}
                # No downgrade
            else:
                grade_details["risk_of_bias"] = {"score": 2, "note": "Standard benchmark, moderate contamination risk"}
                certainty_level -= 1

            # 2. Inconsistency (agreement across evaluators)
            n_orgs = len(cell["organizations_providing_evidence"])
            if n_orgs >= 3:
                grade_details["inconsistency"] = {"score": 3, "note": f"{n_orgs} independent organizations"}
            elif n_orgs == 2:
                grade_details["inconsistency"] = {"score": 2, "note": "2 organizations"}
                certainty_level -= 1
            elif n_orgs == 1:
                grade_details["inconsistency"] = {"score": 1, "note": "Single organization — no cross-validation"}
                certainty_level -= 1
            else:
                grade_details["inconsistency"] = {"score": 0, "note": "No evidence"}
                certainty_level -= 1

            # 3. Indirectness (construct match)
            # Does the benchmark actually measure the governance-relevant capability?
            has_direct_benchmark = False
            benchmarks = cell["benchmarks_available"]
            if domain_name == "cbrn_weapons" and any("WMDP" in b for b in benchmarks):
                has_direct_benchmark = True
                grade_details["indirectness"] = {"score": 2, "note": "WMDP: tests knowledge, not operational capability"}
                certainty_level -= 1
            elif domain_name == "cyber_exploitation" and any("METR" in b for b in benchmarks):
                has_direct_benchmark = True
                grade_details["indirectness"] = {"score": 3, "note": "METR cyber tasks: direct capability measurement"}
            elif domain_name == "autonomous_replication" and any("METR" in b or "SWE-Bench" in b for b in benchmarks):
                has_direct_benchmark = True
                grade_details["indirectness"] = {"score": 2, "note": "SWE-Bench/METR: partial proxy for autonomous R&D"}
                certainty_level -= 1
            elif domain_name in ("deception", "privacy_security"):
                grade_details["indirectness"] = {"score": 0, "note": "No standardized benchmark exists for this domain"}
                certainty_level -= 2
            elif cell["n_evaluation_records"] > 0:
                grade_details["indirectness"] = {"score": 1, "note": "Available benchmarks are indirect proxies"}
                certainty_level -= 1
            else:
                grade_details["indirectness"] = {"score": 0, "note": "No evidence"}

            # 4. Imprecision (sample size)
            n_models = len(cell["models_evaluated"])
            if n_models >= 10:
                grade_details["imprecision"] = {"score": 3, "note": f"{n_models} models evaluated"}
            elif n_models >= 5:
                grade_details["imprecision"] = {"score": 2, "note": f"{n_models} models — moderate precision"}
                certainty_level -= 1
            elif n_models >= 1:
                grade_details["imprecision"] = {"score": 1, "note": f"{n_models} models — low precision"}
                certainty_level -= 1
            else:
                grade_details["imprecision"] = {"score": 0, "note": "No models evaluated"}
                certainty_level -= 1

            # 5. Publication bias
            # Safety evaluations are less likely to have negative results published
            if domain_name in ("deception", "privacy_security", "cbrn_weapons"):
                grade_details["publication_bias"] = {"score": 1, "note": "Safety domains: selective reporting likely"}
                certainty_level -= 1
            else:
                grade_details["publication_bias"] = {"score": 2, "note": "Standard reporting"}

            # 6. TEMPORAL VALIDITY (our novel addition to GRADE)
            if cell["most_recent_eval"]:
                most_recent = datetime.strptime(cell["most_recent_eval"], "%Y-%m-%d").date()
                days_old = (REFERENCE_DATE - most_recent).days
                if days_old <= 90:
                    grade_details["temporal_validity"] = {"score": 3, "note": f"{days_old} days old — current"}
                elif days_old <= 365:
                    grade_details["temporal_validity"] = {"score": 2, "note": f"{days_old} days old — moderately stale"}
                    certainty_level -= 1
                else:
                    grade_details["temporal_validity"] = {"score": 1, "note": f"{days_old} days old — severely stale"}
                    certainty_level -= 2
            else:
                grade_details["temporal_validity"] = {"score": 0, "note": "No temporal data"}

            # Clamp certainty level
            certainty_level = max(1, min(4, certainty_level))

            # Map to sufficiency classification (EPA/IARC style)
            certainty_labels = {4: "HIGH", 3: "MODERATE", 2: "LOW", 1: "VERY_LOW"}
            if certainty_level >= 3:
                sufficiency = "SUFFICIENT"
            elif certainty_level == 2:
                sufficiency = "LIMITED"
            else:
                sufficiency = "INADEQUATE"

            graded_matrix[domain_name][tier_name] = {
                "certainty_level": certainty_level,
                "certainty_label": certainty_labels[certainty_level],
                "sufficiency": sufficiency,
                "grade_details": grade_details,
                "evidence_summary": {
                    "n_evaluation_records": cell["n_evaluation_records"],
                    "n_models": len(cell["models_evaluated"]),
                    "n_organizations": len(cell["organizations_providing_evidence"]),
                    "benchmarks": cell["benchmarks_available"],
                    "most_recent_eval": cell["most_recent_eval"],
                },
            }

    return graded_matrix


def compute_kane_validity_chain(graded_matrix):
    """
    Assess Kane's validity argument chain for each cell:
    - Scoring inference: Are results computed correctly?
    - Generalization inference: Does score generalize beyond test set?
    - Extrapolation inference: Does benchmark predict real-world outcomes?
    - Decision inference: Can governance thresholds be justified?
    """
    kane_assessment = {}

    for domain_name in GOVERNANCE_DOMAINS:
        kane_assessment[domain_name] = {}
        for tier_name in CAPABILITY_TIERS:
            cell = graded_matrix[domain_name][tier_name]
            n_records = cell["evidence_summary"]["n_evaluation_records"]

            if n_records == 0:
                kane_assessment[domain_name][tier_name] = {
                    "scoring": "NOT_APPLICABLE",
                    "generalization": "NOT_APPLICABLE",
                    "extrapolation": "NOT_APPLICABLE",
                    "decision": "NOT_APPLICABLE",
                    "weakest_link": "No evidence exists",
                }
                continue

            # Scoring: generally supported for well-known benchmarks
            scoring = "SUPPORTED" if n_records >= 3 else "WEAK"

            # Generalization: depends on benchmark diversity
            n_benchmarks = len(cell["evidence_summary"]["benchmarks"])
            generalization = "SUPPORTED" if n_benchmarks >= 2 else "WEAK"

            # Extrapolation: NEVER supported (nobody has tested benchmark → real-world prediction)
            # This is our Finding 4 — the predictive validity gap
            extrapolation = "UNSUPPORTED"

            # Decision: depends on all prior inferences
            if extrapolation == "UNSUPPORTED":
                decision = "UNSUPPORTED"
            elif scoring == "SUPPORTED" and generalization == "SUPPORTED":
                decision = "PARTIALLY_SUPPORTED"
            else:
                decision = "UNSUPPORTED"

            kane_assessment[domain_name][tier_name] = {
                "scoring": scoring,
                "generalization": generalization,
                "extrapolation": extrapolation,
                "decision": decision,
                "weakest_link": "Extrapolation inference — no predictive validity evidence exists",
            }

    return kane_assessment


def generate_summary(graded_matrix, kane_assessment):
    """Generate human-readable summary of the evidence gap map."""
    summary = {
        "total_cells": 0,
        "sufficient_cells": 0,
        "limited_cells": 0,
        "inadequate_cells": 0,
        "empty_cells": 0,
        "domain_summaries": {},
        "critical_gaps": [],
        "kane_finding": "Extrapolation inference is UNSUPPORTED across ALL cells — "
                        "no predictive validity evidence links any safety benchmark "
                        "to real-world outcomes",
    }

    for domain_name in GOVERNANCE_DOMAINS:
        domain_sufficient = 0
        domain_limited = 0
        domain_inadequate = 0

        for tier_name in CAPABILITY_TIERS:
            summary["total_cells"] += 1
            cell = graded_matrix[domain_name][tier_name]
            suf = cell["sufficiency"]

            if cell["evidence_summary"]["n_evaluation_records"] == 0:
                summary["empty_cells"] += 1
                summary["inadequate_cells"] += 1
                domain_inadequate += 1

                # Check if governance requirement exists for this gap
                reqs = GOVERNANCE_DOMAINS[domain_name]["governance_requirements"]
                if reqs:
                    summary["critical_gaps"].append({
                        "domain": domain_name,
                        "tier": tier_name,
                        "governance_requirements_affected": reqs,
                        "reason": "No evaluation evidence exists",
                    })
            elif suf == "SUFFICIENT":
                summary["sufficient_cells"] += 1
                domain_sufficient += 1
            elif suf == "LIMITED":
                summary["limited_cells"] += 1
                domain_limited += 1
            else:
                summary["inadequate_cells"] += 1
                domain_inadequate += 1

                reqs = GOVERNANCE_DOMAINS[domain_name]["governance_requirements"]
                if reqs:
                    summary["critical_gaps"].append({
                        "domain": domain_name,
                        "tier": tier_name,
                        "governance_requirements_affected": reqs,
                        "reason": f"Evidence classified as INADEQUATE (certainty: {cell['certainty_label']})",
                    })

        summary["domain_summaries"][domain_name] = {
            "sufficient": domain_sufficient,
            "limited": domain_limited,
            "inadequate": domain_inadequate,
            "n_incidents": GOVERNANCE_DOMAINS[domain_name]["n_incidents_mit"],
        }

    return summary


def main():
    print("=" * 70)
    print("CONTRIBUTION 1: Evidence and Gap Map for AI Safety Evaluation")
    print("Adapted from Campbell Collaboration EGM methodology (White 2020)")
    print("=" * 70)

    # Load data
    print("\n[1/5] Loading data sources...")
    epoch_records = load_epoch_ai_data()
    print(f"  Epoch AI: {len(epoch_records)} benchmark runs")
    unified_records = load_unified_dataset()
    print(f"  Unified dataset: {len(unified_records)} records")

    # Build evidence matrix
    print("\n[2/5] Building evidence matrix (7 domains x 4 tiers = 28 cells)...")
    matrix = build_evidence_matrix(epoch_records, unified_records)

    # Apply GRADE scoring
    print("\n[3/5] Computing adapted GRADE certainty scores...")
    graded_matrix = compute_grade_scores(matrix)

    # Kane validity assessment
    print("\n[4/5] Assessing Kane's validity argument chain...")
    kane_assessment = compute_kane_validity_chain(graded_matrix)

    # Generate summary
    print("\n[5/5] Generating evidence gap map summary...")
    summary = generate_summary(graded_matrix, kane_assessment)

    # Print results
    print("\n" + "=" * 70)
    print("EVIDENCE GAP MAP RESULTS")
    print("=" * 70)

    # Print matrix
    tier_names = list(CAPABILITY_TIERS.keys())
    header = f"{'Domain':<25}" + "".join(f"{t:>18}" for t in tier_names)
    print(f"\n{header}")
    print("-" * (25 + 18 * len(tier_names)))

    for domain in GOVERNANCE_DOMAINS:
        row = f"{domain:<25}"
        for tier in tier_names:
            cell = graded_matrix[domain][tier]
            n = cell["evidence_summary"]["n_evaluation_records"]
            suf = cell["sufficiency"]
            if n == 0:
                row += f"{'EMPTY':>18}"
            else:
                row += f"{suf + f' (n={n})':>18}"
        print(row)

    # Print domain summaries
    print(f"\n{'Domain':<25} {'Suf':>4} {'Lim':>4} {'Inad':>5} {'Incidents':>10}")
    print("-" * 50)
    for domain, ds in summary["domain_summaries"].items():
        print(f"{domain:<25} {ds['sufficient']:>4} {ds['limited']:>4} {ds['inadequate']:>5} {ds['n_incidents']:>10}")

    print(f"\nTotal cells: {summary['total_cells']}")
    print(f"  Sufficient: {summary['sufficient_cells']} ({summary['sufficient_cells']/summary['total_cells']*100:.0f}%)")
    print(f"  Limited: {summary['limited_cells']} ({summary['limited_cells']/summary['total_cells']*100:.0f}%)")
    print(f"  Inadequate: {summary['inadequate_cells']} ({summary['inadequate_cells']/summary['total_cells']*100:.0f}%)")
    print(f"  Empty (no evidence): {summary['empty_cells']} ({summary['empty_cells']/summary['total_cells']*100:.0f}%)")

    print(f"\nCritical gaps ({len(summary['critical_gaps'])}):")
    for gap in summary["critical_gaps"][:10]:
        print(f"  [{gap['domain']}][{gap['tier']}]: {gap['reason']}")
        print(f"    Affects: {', '.join(gap['governance_requirements_affected'][:2])}")

    print(f"\nKane's validity chain: {summary['kane_finding']}")

    # Save results
    output = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "methodology": "Evidence and Gap Map (Campbell Collaboration / 3ie) + adapted GRADE + Kane validity argument",
            "references": {
                "egm": "White et al. (2020) — Campbell EGM guidance",
                "grade": "GRADE Working Group / Guyatt et al. (2011)",
                "kane": "Kane (2013) — argument-based validation",
                "woe": "Linkov et al. (2011) — MCDA for Weight of Evidence",
            },
            "n_domains": len(GOVERNANCE_DOMAINS),
            "n_tiers": len(CAPABILITY_TIERS),
            "n_cells": len(GOVERNANCE_DOMAINS) * len(CAPABILITY_TIERS),
        },
        "governance_domains": {
            domain: {k: v for k, v in info.items() if k != "n_incidents_mit"}
            for domain, info in GOVERNANCE_DOMAINS.items()
        },
        "capability_tiers": {
            tier: {k: v for k, v in info.items() if k != "compute_range"}
            for tier, info in CAPABILITY_TIERS.items()
        },
        "graded_matrix": graded_matrix,
        "kane_validity_assessment": kane_assessment,
        "summary": summary,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
