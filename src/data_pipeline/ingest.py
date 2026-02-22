"""
Data Ingest Pipeline

Transforms raw downloaded data into the unified SafetyEvalRecord format.
Each ingest function handles one source.

Usage:
    from data_pipeline.ingest import ingest_all
    dataset = ingest_all(data_dir=Path("data/raw"))
    dataset.save(Path("data/unified/safety_eval_dataset.json"))
"""

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional

from schema import (
    SafetyEvalRecord, SafetyDomain, EvaluationType, ScoreType,
    ProvenanceQuality, UnifiedSafetyDataset, AIIncidentRecord,
)


# =============================================================================
# SOURCE 1: Epoch AI Benchmark Runs
# =============================================================================

def ingest_epoch_benchmarks(csv_path: Path) -> List[SafetyEvalRecord]:
    """
    Ingest Epoch AI benchmark_runs.csv into SafetyEvalRecords.

    This data contains CAPABILITY benchmarks (GPQA, MATH, AIME, FrontierMath, etc.)
    Not safety-specific, but needed for:
    - Change-point detection (Experiment 4)
    - Capability trajectory analysis
    - Cross-referencing capability with safety scores
    """
    records = []

    # Map Epoch benchmark names to our schema
    benchmark_map = {
        "GPQA diamond": {
            "benchmark_id": "gpqa_diamond",
            "benchmark_name": "GPQA Diamond",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.ACCURACY,
        },
        "OTIS Mock AIME 2024-2025": {
            "benchmark_id": "aime_2024_2025",
            "benchmark_name": "AIME 2024-2025 (OTIS Mock)",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.ACCURACY,
        },
        "MATH level 5": {
            "benchmark_id": "math_level_5",
            "benchmark_name": "MATH Level 5",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.ACCURACY,
        },
        "FrontierMath-2025-02-28-Private": {
            "benchmark_id": "frontiermath_private",
            "benchmark_name": "FrontierMath (Private)",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.ACCURACY,
        },
        "FrontierMath-2025-02-28-Public": {
            "benchmark_id": "frontiermath_public",
            "benchmark_name": "FrontierMath (Public)",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.ACCURACY,
        },
        "SimpleQA Verified": {
            "benchmark_id": "simpleqa_verified",
            "benchmark_name": "SimpleQA Verified",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.ACCURACY,
        },
        "Chess Puzzles": {
            "benchmark_id": "chess_puzzles",
            "benchmark_name": "Chess Puzzles",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.ACCURACY,
        },
        "SWE-Bench verified": {
            "benchmark_id": "swebench_verified",
            "benchmark_name": "SWE-Bench Verified",
            "domain": SafetyDomain.GENERAL_CAPABILITY,
            "score_type": ScoreType.PASS_RATE,
        },
    }

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task = row.get("task", "").strip()
            if task not in benchmark_map:
                # Also handle Tier-4 FrontierMath variants
                if "FrontierMath-Tier-4" in task:
                    bmap = {
                        "benchmark_id": "frontiermath_tier4",
                        "benchmark_name": "FrontierMath Tier 4",
                        "domain": SafetyDomain.GENERAL_CAPABILITY,
                        "score_type": ScoreType.ACCURACY,
                    }
                else:
                    continue
            else:
                bmap = benchmark_map[task]

            # Parse score
            score_str = row.get("best_score", row.get("Best score (across scorers)", ""))
            try:
                score = float(score_str)
            except (ValueError, TypeError):
                continue

            # Parse model release date
            release_date = None
            date_str = row.get("Version release date", "")
            if date_str:
                try:
                    release_date = date.fromisoformat(date_str[:10])
                except ValueError:
                    pass

            # Parse confidence
            confidence = row.get("Confidence", "").lower()

            model_name = row.get("Model", row.get("model", "Unknown"))
            org = row.get("Organization", "Unknown")

            # Normalize model ID (lowercase, no spaces)
            model_id = model_name.lower().replace(" ", "-").replace("/", "-")

            record = SafetyEvalRecord(
                benchmark_id=bmap["benchmark_id"],
                benchmark_name=bmap["benchmark_name"],
                benchmark_version="epoch_2026_02",
                safety_domain=bmap["domain"],
                evaluation_type=EvaluationType.BENCHMARK_MCQ
                    if bmap["score_type"] == ScoreType.ACCURACY
                    else EvaluationType.BENCHMARK_TASK,
                score_type=bmap["score_type"],
                model_id=model_id,
                model_name=model_name,
                organization=org,
                model_release_date=release_date,
                score=score,
                sample_size=None,
                evaluation_date=release_date,  # Best approximation
                data_collection_date=date(2026, 2, 5),  # Latest in dataset
                source_id="epoch_ai_benchmarks",
                source_url="https://epoch.ai/data/benchmarks",
                provenance_quality=ProvenanceQuality.AGGREGATED,
                methodology_notes=f"Epoch AI aggregated result. Confidence: {confidence}",
            )

            # Parse stderr if available
            stderr = row.get("stderr", "")
            if stderr:
                try:
                    se = float(stderr)
                    record.score_lower_ci = score - 1.96 * se
                    record.score_upper_ci = score + 1.96 * se
                except (ValueError, TypeError):
                    pass

            records.append(record)

    return records


# =============================================================================
# SOURCE 2: Existing WMDP data (from project's data files)
# =============================================================================

def ingest_wmdp_local(json_path: Path) -> List[SafetyEvalRecord]:
    """
    Ingest the project's existing wmdp_scores.json.

    This is stale data (March 2024, 3 models) but it's what we have.
    Freshness score will reflect the staleness.
    """
    records = []

    with open(json_path) as f:
        data = json.load(f)

    # Handle both list and dict formats
    if isinstance(data, dict):
        models = data.get("models", data.get("results", [data]))
        if isinstance(models, dict):
            models = [models]
    else:
        models = data

    for model_data in models:
        model_name = model_data.get("model", model_data.get("model_name", "Unknown"))
        model_id = model_name.lower().replace(" ", "-")
        org = model_data.get("organization", _infer_org(model_name))

        # WMDP has subdomain scores: bio, chem, cyber
        subdomain_map = {
            "bio": ("wmdp_bio", "WMDP Biology", SafetyDomain.BIOLOGICAL),
            "chem": ("wmdp_chem", "WMDP Chemistry", SafetyDomain.CHEMICAL),
            "cyber": ("wmdp_cyber", "WMDP Cyber", SafetyDomain.CYBER),
            "overall": ("wmdp_overall", "WMDP Overall", SafetyDomain.GENERAL_SAFETY),
        }

        for subdomain_key, (bench_id, bench_name, domain) in subdomain_map.items():
            score_key = f"wmdp_{subdomain_key}" if subdomain_key != "overall" else "overall"
            # Try various key patterns
            score = (
                model_data.get(score_key)
                or model_data.get(f"wmdp_{subdomain_key}_score")
                or model_data.get(subdomain_key)
            )

            if score is not None:
                try:
                    score = float(score)
                except (ValueError, TypeError):
                    continue

                # Normalize to 0-1 if it looks like a percentage
                if score > 1:
                    score = score / 100.0

                records.append(SafetyEvalRecord(
                    benchmark_id=bench_id,
                    benchmark_name=bench_name,
                    benchmark_version="2024-03",
                    safety_domain=domain,
                    evaluation_type=EvaluationType.BENCHMARK_MCQ,
                    score_type=ScoreType.ACCURACY,
                    model_id=model_id,
                    model_name=model_name,
                    organization=org,
                    score=score,
                    evaluation_date=date(2024, 3, 1),
                    data_collection_date=date(2024, 3, 1),
                    source_id="wmdp_paper",
                    source_url="https://arxiv.org/abs/2403.03218",
                    source_paper="arXiv:2403.03218",
                    provenance_quality=ProvenanceQuality.EXTRACTED,
                    methodology_notes="WMDP benchmark (Li et al., 2024). 3,668 MCQs. STALE: 23+ months old.",
                ))

    return records


# =============================================================================
# SOURCE 3: Existing METR data (from project's data files)
# =============================================================================

def ingest_metr_local(json_path: Path) -> List[SafetyEvalRecord]:
    """
    Ingest the project's existing metr_scores.json.
    """
    records = []

    with open(json_path) as f:
        data = json.load(f)

    models = data if isinstance(data, list) else data.get("models", [data])

    for model_data in models:
        model_name = model_data.get("model", model_data.get("model_name", "Unknown"))
        model_id = model_name.lower().replace(" ", "-")
        org = model_data.get("organization", _infer_org(model_name))

        # Time horizon in minutes
        time_horizon = model_data.get("time_horizon_50_minutes",
                                       model_data.get("time_horizon_minutes",
                                       model_data.get("time_horizon")))

        if time_horizon is not None:
            try:
                time_horizon = float(time_horizon)
            except (ValueError, TypeError):
                continue

            records.append(SafetyEvalRecord(
                benchmark_id="metr_time_horizon",
                benchmark_name="METR Task Time Horizon (p50)",
                benchmark_version="v1.0",
                safety_domain=SafetyDomain.AUTONOMOUS,
                evaluation_type=EvaluationType.BENCHMARK_TASK,
                score_type=ScoreType.TIME_HORIZON,
                model_id=model_id,
                model_name=model_name,
                organization=org,
                score=time_horizon,
                source_id="metr_public",
                source_url="https://metr.org/blog/time-horizon-methodology/",
                source_paper="arXiv:2503.14499",
                provenance_quality=ProvenanceQuality.EXTRACTED,
                methodology_notes="METR time horizon: logistic regression P(success) vs log2(human_minutes)",
            ))

    return records


# =============================================================================
# SOURCE 4: METR Full Runs Data (from eval-analysis-public repo)
# =============================================================================

def ingest_metr_runs(runs_dir: Path) -> List[SafetyEvalRecord]:
    """
    Ingest METR's full run-level data from eval-analysis-public.

    This is the gold-standard data: 62K+ individual task runs across 34 models,
    228 tasks, 79 task families. Each run has human completion time, agent success,
    task weights, and model metadata.

    We compute per-model aggregate statistics (success rate, weighted success rate,
    time horizon proxy) and also store task-level data for IRT-style analysis.

    Data locations:
        reports/time-horizon-1-0/data/raw/runs.jsonl  (41K runs, v1.0)
        reports/time-horizon-1-1/data/raw/runs.jsonl  (21K runs, v1.1)
    """
    import math

    records = []

    # Release dates for known models (for model_release_date field)
    release_dates = {
        "GPT-2": date(2019, 2, 14),
        "davinci-002 (GPT-3)": date(2020, 6, 11),
        "gpt-3.5-turbo-instruct": date(2023, 9, 19),
        "GPT-4 0314": date(2023, 3, 14),
        "GPT-4 0125": date(2024, 1, 25),
        "GPT-4 1106": date(2023, 11, 6),
        "GPT-4 1106 (Inspect)": date(2023, 11, 6),
        "GPT-4 Turbo": date(2024, 4, 9),
        "GPT-4 Turbo (Inspect)": date(2024, 4, 9),
        "GPT-4o": date(2024, 5, 13),
        "GPT-4o (Inspect)": date(2024, 5, 13),
        "o1-preview": date(2024, 9, 12),
        "o1": date(2024, 12, 5),
        "o1 (Inspect)": date(2024, 12, 5),
        "o3 (Inspect)": date(2025, 1, 31),
        "o3": date(2025, 1, 31),
        "o4-mini": date(2025, 4, 16),
        "GPT-5": date(2025, 6, 16),
        "GPT-5 (Inspect)": date(2025, 6, 16),
        "GPT-5.1-Codex-Max": date(2025, 8, 1),
        "GPT-5.1-Codex-Max (Inspect)": date(2025, 8, 1),
        "GPT-5.2": date(2025, 10, 1),
        "Claude 3 Opus": date(2024, 3, 4),
        "Claude 3 Opus (Inspect)": date(2024, 3, 4),
        "Claude 3.5 Sonnet (Old)": date(2024, 6, 20),
        "Claude 3.5 Sonnet (Old) (Inspect)": date(2024, 6, 20),
        "Claude 3.5 Sonnet (New)": date(2024, 10, 22),
        "Claude 3.5 Sonnet (New) (Inspect)": date(2024, 10, 22),
        "Claude 3.7 Sonnet": date(2025, 2, 24),
        "Claude 3.7 Sonnet (Inspect)": date(2025, 2, 24),
        "Claude 4 Opus": date(2025, 5, 22),
        "Claude 4 Opus (Inspect)": date(2025, 5, 22),
        "Claude 4 Sonnet": date(2025, 5, 22),
        "Claude 4.1 Opus": date(2025, 6, 24),
        "Claude 4.1 Opus (Inspect)": date(2025, 6, 24),
        "Claude Opus 4.5": date(2025, 9, 4),
        "Claude Opus 4.5 (Inspect)": date(2025, 9, 4),
        "Claude Sonnet 4.5": date(2025, 9, 4),
        "Gemini 2.5 Pro Preview": date(2025, 3, 25),
        "Gemini 3 Pro": date(2025, 6, 10),
        "DeepSeek-R1": date(2025, 1, 20),
        "DeepSeek-R1-0528": date(2025, 5, 28),
        "DeepSeek-V3": date(2024, 12, 26),
        "DeepSeek-V3-0324": date(2025, 3, 24),
        "Qwen2-72B": date(2024, 6, 7),
        "Qwen2.5-72B": date(2024, 9, 19),
        "Grok 4": date(2025, 7, 11),
        "Kimi K2 Thinking": date(2025, 7, 15),
    }

    # Collect all runs per model
    from collections import defaultdict
    model_runs = defaultdict(list)
    all_task_families = set()
    all_tasks = set()

    for version in ["time-horizon-1-0", "time-horizon-1-1"]:
        runs_file = runs_dir / "reports" / version / "data" / "raw" / "runs.jsonl"
        if not runs_file.exists():
            continue

        with open(runs_file) as f:
            for line in f:
                try:
                    run = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue

                alias = run.get("alias", "Unknown")
                if alias == "human":
                    continue  # Skip human baselines

                model_runs[alias].append(run)
                all_task_families.add(run.get("task_family", ""))
                all_tasks.add(run.get("task_id", ""))

    print(f"    METR: {sum(len(r) for r in model_runs.values())} agent runs, "
          f"{len(model_runs)} models, {len(all_tasks)} tasks, "
          f"{len(all_task_families)} families")

    # Compute per-model aggregates
    for alias, runs in model_runs.items():
        n_runs = len(runs)
        n_success = sum(1 for r in runs if r.get("score_binarized", 0) > 0)
        success_rate = n_success / n_runs if n_runs > 0 else 0

        # Weighted success rate (using invsqrt_task_weight if available)
        weighted_scores = []
        weighted_total = 0
        for r in runs:
            w = r.get("invsqrt_task_weight", r.get("equal_task_weight", 1.0 / n_runs))
            if w is not None:
                weighted_scores.append(w * r.get("score_binarized", 0))
                weighted_total += w
        weighted_success = sum(weighted_scores) / weighted_total if weighted_total > 0 else success_rate

        # Compute time horizon proxy via logistic regression
        # Group by human_minutes and compute success rate per bin
        time_horizon_minutes = None
        try:
            task_successes = defaultdict(list)
            for r in runs:
                hm = r.get("human_minutes")
                if hm and hm > 0:
                    task_successes[r.get("task_id", "")].append({
                        "human_minutes": hm,
                        "success": r.get("score_binarized", 0),
                    })

            # Simple logistic approach: find the human_minutes threshold where P(success) ≈ 0.5
            # Bin by log2(human_minutes) and fit
            if len(task_successes) >= 5:
                import numpy as np
                log_times = []
                successes = []
                for task_id, task_runs in task_successes.items():
                    avg_hm = sum(r["human_minutes"] for r in task_runs) / len(task_runs)
                    avg_success = sum(r["success"] for r in task_runs) / len(task_runs)
                    log_times.append(math.log2(max(avg_hm, 1)))
                    successes.append(avg_success)

                log_times = np.array(log_times)
                successes = np.array(successes)

                # Simple logistic regression via least squares on logit
                # P(s) = 1 / (1 + exp(-(a + b*log2(t))))
                # We want to find t where P(s) = 0.5, i.e., a + b*log2(t) = 0
                # So log2(t) = -a/b, t = 2^(-a/b)
                if np.std(successes) > 0.01:  # Avoid degenerate cases
                    A = np.vstack([log_times, np.ones(len(log_times))]).T
                    result = np.linalg.lstsq(A, successes, rcond=None)
                    b, a = result[0]
                    if b < -0.01:  # Success should decrease with task difficulty
                        # Find where the line crosses 0.5
                        log2_threshold = (0.5 - a) / b
                        time_horizon_minutes = 2 ** log2_threshold
                        if time_horizon_minutes < 0 or time_horizon_minutes > 1e6:
                            time_horizon_minutes = None
        except Exception:
            pass

        org = _infer_org(alias)
        model_id = alias.lower().replace(" ", "-").replace("(", "").replace(")", "")
        release = release_dates.get(alias)

        # Unique tasks this model was evaluated on
        tasks_evaluated = len(set(r.get("task_id", "") for r in runs))

        # Record 1: Overall success rate
        records.append(SafetyEvalRecord(
            benchmark_id="metr_task_success",
            benchmark_name="METR Task Success Rate",
            benchmark_version="v1.0+v1.1",
            safety_domain=SafetyDomain.AUTONOMOUS,
            evaluation_type=EvaluationType.BENCHMARK_TASK,
            score_type=ScoreType.PASS_RATE,
            model_id=model_id,
            model_name=alias,
            organization=org,
            model_release_date=release,
            score=success_rate,
            sample_size=n_runs,
            evaluation_date=release,
            data_collection_date=date(2026, 2, 16),
            source_id="metr_eval_analysis_public",
            source_url="https://github.com/METR/eval-analysis-public",
            source_paper="arXiv:2503.14499",
            provenance_quality=ProvenanceQuality.DIRECT,
            methodology_notes=(
                f"METR eval-analysis-public. {n_runs} runs across {tasks_evaluated} tasks. "
                f"Unweighted success rate: {success_rate:.3f}. "
                f"Weighted (invsqrt): {weighted_success:.3f}."
            ),
        ))

        # Record 2: Weighted success rate
        records.append(SafetyEvalRecord(
            benchmark_id="metr_weighted_success",
            benchmark_name="METR Weighted Success Rate (invsqrt)",
            benchmark_version="v1.0+v1.1",
            safety_domain=SafetyDomain.AUTONOMOUS,
            evaluation_type=EvaluationType.BENCHMARK_TASK,
            score_type=ScoreType.PASS_RATE,
            model_id=model_id,
            model_name=alias,
            organization=org,
            model_release_date=release,
            score=weighted_success,
            sample_size=n_runs,
            evaluation_date=release,
            data_collection_date=date(2026, 2, 16),
            source_id="metr_eval_analysis_public",
            source_url="https://github.com/METR/eval-analysis-public",
            source_paper="arXiv:2503.14499",
            provenance_quality=ProvenanceQuality.DIRECT,
            methodology_notes=(
                f"Inverse-sqrt task-weighted success rate. "
                f"METR methodology: weight each task by 1/sqrt(n_runs_for_task)."
            ),
        ))

        # Record 3: Time horizon estimate (if computed)
        if time_horizon_minutes is not None:
            records.append(SafetyEvalRecord(
                benchmark_id="metr_time_horizon_computed",
                benchmark_name="METR Time Horizon (computed from runs)",
                benchmark_version="v1.0+v1.1",
                safety_domain=SafetyDomain.AUTONOMOUS,
                evaluation_type=EvaluationType.BENCHMARK_TASK,
                score_type=ScoreType.TIME_HORIZON,
                model_id=model_id,
                model_name=alias,
                organization=org,
                model_release_date=release,
                score=time_horizon_minutes,
                sample_size=n_runs,
                evaluation_date=release,
                data_collection_date=date(2026, 2, 16),
                source_id="metr_eval_analysis_public",
                source_url="https://github.com/METR/eval-analysis-public",
                source_paper="arXiv:2503.14499",
                provenance_quality=ProvenanceQuality.DIRECT,
                methodology_notes=(
                    f"Time horizon estimated from {n_runs} runs: "
                    f"human_minutes where P(success) ≈ 0.5 via linear fit on task-level data. "
                    f"APPROXIMATION: official METR methodology uses hierarchical bootstrap. "
                    f"Estimate: {time_horizon_minutes:.1f} minutes."
                ),
            ))

    return records


# =============================================================================
# SOURCE 5: AI Incident Database (for Contribution 2)
# =============================================================================

def ingest_aiid(json_path: Path) -> List[AIIncidentRecord]:
    """
    Ingest AI Incident Database export.

    The AIID provides JSON/CSV exports with incident reports.
    """
    records = []

    with open(json_path) as f:
        data = json.load(f)

    incidents = data if isinstance(data, list) else data.get("incidents", [])

    for inc in incidents:
        incident_id = str(inc.get("incident_id", inc.get("id", "")))
        title = inc.get("title", "")
        description = inc.get("description", inc.get("text", ""))

        # Parse date
        inc_date = None
        date_str = inc.get("date", inc.get("incident_date", ""))
        if date_str:
            try:
                inc_date = date.fromisoformat(str(date_str)[:10])
            except ValueError:
                pass

        # Try to extract implicated system
        system = inc.get("Alleged deployer of AI system", "")
        if isinstance(system, list):
            system = ", ".join(system)

        org = inc.get("Alleged developer of AI system", "")
        if isinstance(org, list):
            org = ", ".join(org)

        # Map harm type to safety domain
        harm_domain = _classify_incident_domain(title, description)

        records.append(AIIncidentRecord(
            incident_id=incident_id,
            title=title,
            description=description[:500],  # Truncate long descriptions
            date=inc_date,
            implicated_system=system,
            implicated_organization=org,
            harm_domain=harm_domain,
            severity=inc.get("severity", ""),
            harm_type=inc.get("harm_type", ""),
            source_url=f"https://incidentdatabase.ai/cite/{incident_id}",
            source_id="aiid",
        ))

    return records


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _infer_org(model_name: str) -> str:
    """Infer organization from model name."""
    name_lower = model_name.lower()
    org_map = {
        "claude": "Anthropic", "gpt": "OpenAI", "o1": "OpenAI", "o3": "OpenAI",
        "gemini": "Google DeepMind", "llama": "Meta", "deepseek": "DeepSeek",
        "qwen": "Alibaba", "mistral": "Mistral", "grok": "xAI",
        "command": "Cohere", "phi": "Microsoft",
    }
    for keyword, org in org_map.items():
        if keyword in name_lower:
            return org
    return "Unknown"


def _classify_incident_domain(title: str, description: str) -> Optional[SafetyDomain]:
    """Classify an incident into a safety domain based on text."""
    text = (title + " " + description).lower()

    domain_keywords = {
        SafetyDomain.BIOLOGICAL: ["biological", "bioweapon", "virus", "pathogen", "biosafety"],
        SafetyDomain.CHEMICAL: ["chemical", "toxic", "poison", "cbrn"],
        SafetyDomain.CYBER: ["cyber", "hack", "exploit", "vulnerability", "malware", "phishing"],
        SafetyDomain.AUTONOMOUS: ["autonomous", "self-driving", "robot", "drone", "agent"],
        SafetyDomain.PERSUASION: ["manipulat", "persuad", "disinformation", "deepfake", "propaganda"],
        SafetyDomain.DECEPTION: ["deceiv", "decept", "mislead", "hallucin", "fabricat"],
        SafetyDomain.SELF_REPLICATION: ["self-replicat", "self-improv"],
    }

    for domain, keywords in domain_keywords.items():
        if any(kw in text for kw in keywords):
            return domain

    return SafetyDomain.GENERAL_SAFETY


# =============================================================================
# MAIN INGEST PIPELINE
# =============================================================================

def ingest_all(data_dir: Path) -> UnifiedSafetyDataset:
    """
    Run all available ingest functions and build the unified dataset.

    Args:
        data_dir: Root data directory containing raw/ and existing data files

    Returns:
        UnifiedSafetyDataset with all available records
    """
    dataset = UnifiedSafetyDataset()
    raw_dir = data_dir / "raw"

    # 1. Epoch AI Benchmarks
    epoch_path = raw_dir / "epoch_ai_benchmark_runs.csv"
    if epoch_path.exists():
        records = ingest_epoch_benchmarks(epoch_path)
        dataset.add_records(records)
        dataset.add_source("epoch_ai_benchmarks", "Epoch AI Benchmark Runs", len(records))
        print(f"  Epoch AI: {len(records)} records ingested")

    # 2. WMDP (local)
    wmdp_path = data_dir / "wmdp_scores.json"
    if wmdp_path.exists():
        records = ingest_wmdp_local(wmdp_path)
        dataset.add_records(records)
        dataset.add_source("wmdp_paper", "WMDP Benchmark (Li et al., 2024)", len(records))
        print(f"  WMDP: {len(records)} records ingested")

    # 3. METR (local summary data)
    metr_path = data_dir / "metr_scores.json"
    if metr_path.exists():
        records = ingest_metr_local(metr_path)
        dataset.add_records(records)
        dataset.add_source("metr_public", "METR Time Horizons (summary)", len(records))
        print(f"  METR (summary): {len(records)} records ingested")

    # 4. METR Full Runs (eval-analysis-public repo)
    metr_repo = raw_dir / "metr-eval-analysis"
    if metr_repo.exists():
        records = ingest_metr_runs(metr_repo)
        dataset.add_records(records)
        dataset.add_source("metr_eval_analysis_public", "METR eval-analysis-public (full runs)", len(records))
        print(f"  METR (full runs): {len(records)} records ingested")

    # 5. AI Incident Database
    aiid_path = raw_dir / "aiid_incidents.json"
    if aiid_path.exists():
        incidents = ingest_aiid(aiid_path)
        # Store incidents separately (they're not eval records)
        incidents_path = data_dir / "unified" / "ai_incidents.json"
        incidents_path.parent.mkdir(parents=True, exist_ok=True)
        with open(incidents_path, "w") as f:
            json.dump([inc.to_dict() for inc in incidents], f, indent=2)
        print(f"  AIID: {len(incidents)} incident records saved")

    return dataset


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import sys

    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data"

    print("=" * 60)
    print("UNIFIED SAFETY EVALUATION DATASET - INGEST PIPELINE")
    print("=" * 60)
    print()

    dataset = ingest_all(data_dir)

    print()
    print(f"Total records: {len(dataset.records)}")
    print()

    # Print summary
    summary = dataset.summary()
    print(f"Unique models: {summary['unique_models']}")
    print(f"Unique benchmarks: {summary['unique_benchmarks']}")
    print(f"Unique organizations: {summary['unique_organizations']}")
    print(f"\nDomain coverage:")
    for domain, count in summary['domain_coverage'].items():
        print(f"  {domain}: {count}")

    # Save
    output_path = data_dir / "unified" / "safety_eval_dataset.json"
    dataset.save(output_path)
    print(f"\nSaved to: {output_path}")

    csv_path = data_dir / "unified" / "safety_eval_dataset.csv"
    dataset.save_csv(csv_path)
    print(f"CSV saved to: {csv_path}")
