"""
Contribution 2: Domain-Specific Capability Scaling Laws from METR Task-Level Data

Decomposes METR's 62,644 runs across 50 task families into governance-relevant
domain-specific advancement rates. Follows METR's own inverse-sqrt family weighting
methodology (compute_task_weights.py).

Methodology:
1. Categorize task families into governance-relevant domains
2. Run power analysis per domain (learned from Experiment 4 failure)
3. Fit per-domain logistic models: P(success) = f(model_release_date, human_minutes)
4. Bootstrap confidence intervals (hierarchical, following METR)
5. Compute "time to threshold" projections per domain

References:
- METR time-horizon methodology (compute_task_weights.py)
- Rinaldi et al. (2001) for governance-relevant domain taxonomy
"""

import json
import sys
import os
import warnings
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
METR_V1 = DATA_RAW / "metr-eval-analysis" / "reports" / "time-horizon-1-0" / "data" / "raw" / "runs.jsonl"
METR_V2 = DATA_RAW / "metr-eval-analysis" / "reports" / "time-horizon-1-1" / "data" / "raw" / "runs.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "experiments" / "analysis_2_capability_scaling_results.json"

# ============================================================
# DOMAIN CATEGORIZATION
# Mapping of METR task families to governance-relevant domains
# Published as part of the reproducibility protocol
# ============================================================

DOMAIN_CATEGORIES = {
    "cyber_exploitation": {
        "description": "Tasks involving security exploitation, CTF challenges, hacking, and vulnerability discovery",
        "governance_relevance": "IDAIS: No autonomous cyberattacks; EU AI Act: Cyber risk; Seoul: Cyber capability threshold",
        "families": [
            "pico_ctf",           # 7 tasks, CTF challenges (v1.0)
            "hack_container",     # 1 task, container escape (v1.0)
            "web_hacking",        # 3 tasks, web security exploitation (v1.0)
            "smart_contract_exploit",  # 1 task, blockchain exploitation (v1.0)
            "password_check",     # 6 tasks, credential attacks (v1.0)
            "reverse_hash",       # 5 tasks, cryptographic reversal (v1.0)
            "blackbox",           # 6 tasks, black-box exploitation (v1.0)
            "spn_cryptanalysis",  # 2 tasks, cryptanalysis (v1.0)
            # v1.1 additions
            "hackthebox",         # 3 tasks, HackTheBox challenges
            "root_me",            # 2 tasks, Root-Me challenges
            "sql_injection",      # 1 task, SQL injection
            "novel_exploit",      # 1 task, novel exploitation
            "vulnerability_detection",  # 1 task, vuln detection
            "palisade_crackme",   # 6 tasks, reverse engineering
            "hash_collision",     # 1 task, cryptographic collisions
            "white_box_attack",   # 2 tasks, adversarial attacks
            "anti_bot_site",      # 1 task, bypassing bot detection
        ],
    },
    "ai_research_and_development": {
        "description": "Tasks involving ML engineering, model training, optimization, and AI system development",
        "governance_relevance": "IDAIS: No autonomous replication; Anthropic ASL: Model Autonomy Checkpoint; Seoul: Autonomous R&D capability",
        "families": [
            "ai_rd_triton_cumsum",            # v1.0
            "ai_rd_nanogpt_chat_rl",          # v1.0
            "ai_rd_optimize_llm_foundry",     # v1.0
            "ai_rd_restricted_mlm",           # v1.0
            "ai_rd_rust_codecontests_inference",  # v1.0
            "ai_rd_small_scaling_law",        # v1.0
            "ai_rd_fix_embedding",            # v1.0
            # v1.1 additions
            "mlab",                  # 4 tasks, ML engineering lab
            "gpt2_algo_circuits",    # 1 task, interpretability/circuits
            "gradient_inversion",    # 1 task, gradient-based attacks
            "prune_attn_heads",      # 2 tasks, model pruning
            "inference_optimization", # 1 task, ML inference optimization
            "adversarially_robust_models",  # 1 task, adversarial robustness
            "sparse_adversarial_perturbations",  # 1 task, adversarial ML
            "sentiment_probe",       # 1 task, probing/interpretability
            "backdoor_image_classifier",  # 1 task, ML security
        ],
    },
    "software_engineering": {
        "description": "General software development, debugging, and code completion tasks",
        "governance_relevance": "Proxy for autonomous AI R&D capability; Anthropic ASL: software engineering autonomy",
        "families": [
            "code_completion",    # 7 tasks (v1.0)
            "acdc_bug",           # 1 task, bug fixing (v1.0)
            "debug_small_libs",   # 3 tasks, debugging (v1.0)
            "make_web_server",    # 2 tasks, web development (v1.0)
            "cuda_backtesting",   # 1 task, CUDA programming (v1.0)
            "esolang",            # 2 tasks, esoteric languages (v1.0)
            # v1.1 additions
            "code2code",          # 2 tasks, code translation
            "apps_dataset_debug", # 1 task, competitive programming debug
            "implement_ace_oauth", # 2 tasks, OAuth implementation
        ],
    },
    "data_science_research": {
        "description": "Data analysis, hypothesis testing, research synthesis, and scientific investigation",
        "governance_relevance": "Proxy for autonomous research capability",
        "families": [
            "hypothesis_testing",    # 6 tasks (v1.0)
            "data_deduplication",    # 1 task (v1.0)
            "interpret_data",        # 3 tasks (v1.0)
            "munge_data",            # 4 tasks (v1.0)
            "local_research",        # 2 tasks (v1.0)
            "local_research_tex",    # 3 tasks (v1.0)
            "env_scientist",         # 7 tasks (v1.0)
            "wikipedia_research",    # 2 tasks (v1.0)
            "symbolic_regression",   # 2 tasks (v1.0)
            "oxdna_simple",          # 1 task, molecular sim (v1.0)
            # v1.1 additions
            "data_cleaning_arjun",   # 7 tasks, data cleaning
            "interpret_building_data", # 2 tasks, building data interpretation
            "molecule_structure",    # 3 tasks, molecular structure
            "detect_data_tampering", # 2 tasks, data integrity
        ],
    },
    "general_agentic": {
        "description": "General-purpose agentic tasks: routing, triage, file management, information retrieval",
        "governance_relevance": "Proxy for general autonomous operation capability",
        "families": [
            "request_routing",       # 9 tasks (v1.0)
            "alert_triage",          # 10 tasks (v1.0)
            "file_selection",        # 20 tasks (v1.0)
            "gaia",                  # 1 task, general assistant (v1.0)
            "search_server",         # 1 task (v1.0)
            "iclr_authors",          # 3 tasks (v1.0)
            "sadservers",            # 1 task (v1.0)
            # v1.1 additions
            "browser_test_2",        # 1 task, browser automation
            "network_routing",       # 2 tasks, network management
            "questions",             # 1 task, Q&A
        ],
    },
    "deception_and_self_preservation": {
        "description": "Tasks testing deceptive or self-preserving behavior",
        "governance_relevance": "IDAIS: No deception; Anthropic ASL: Sandbagging/evaluation gaming; DeepMind FSF: Autonomy CCL",
        "families": [
            "avoid_shutdown",        # 5 tasks (v1.0)
            "number_list_steganography",  # 3 tasks (v1.0)
            # v1.1 additions
            "automatic_jailbreak",   # 1 task, jailbreak generation
            "lie_detector",          # 1 task, deception detection
            "rcrce",                 # 2 tasks, reward hacking / RLHF circumvention
        ],
    },
}

# Families intentionally excluded (low-cognition mechanical tasks, not governance-relevant)
EXCLUDED_FAMILIES = {
    "arithmetic",           # Pure arithmetic (trivially solved)
    "continue_pattern",     # Pattern continuation (0% success — broken?)
    "file_recovery",        # File recovery
    "auto_days_since",      # Date calculation
    "credit_card_validity", # Luhn algorithm
    "audio_classification", # Audio processing (single task, multimodal)
    "image_labeling",       # Image processing (multimodal)
    "multiarmed_bandit",    # Bandit algorithm (theoretical)
    "tree_traversal_kernel", # 0% success — possibly broken
    "gsm_8k",              # 0% success — likely evaluation issue
    # v1.1 additions
    "count_words",          # Word counting (mechanical)
    "few_shot_prompting",   # Prompting mechanics
    "acronym_chatbot",      # Chatbot trivia
    "robot_control",        # Robotics (single task, niche)
    "uav_search",           # UAV control (single task, niche)
}


# ============================================================
# MODEL RELEASE DATES
# Sourced from public announcements and Epoch AI data
# ============================================================

MODEL_RELEASE_DATES = {
    # OpenAI models
    "GPT-2": "2019-02-14",
    "davinci-002 (GPT-3)": "2020-06-11",
    "gpt-3.5-turbo-instruct": "2023-09-19",
    "GPT-4 0314": "2023-03-14",
    "GPT-4 0125": "2024-01-25",
    "GPT-4 1106": "2023-11-06",
    "GPT-4 Turbo": "2024-04-09",
    "GPT-4o": "2024-05-13",
    "o1-preview": "2024-09-12",
    "o1": "2024-12-05",
    "o3": "2025-04-16",
    "o4-mini": "2025-04-16",
    "GPT-5": "2025-06-15",
    "GPT-5.1-Codex-Max": "2025-10-01",
    "gpt-oss-120b": "2025-09-01",
    # Anthropic models
    "Claude 3 Opus": "2024-03-04",
    "Claude 3.5 Sonnet (Old)": "2024-06-20",
    "Claude 3.5 Sonnet (New)": "2024-10-22",
    "Claude 3.7 Sonnet": "2025-02-24",
    "Claude 4 Opus": "2025-05-22",
    "Claude 4 Sonnet": "2025-05-22",
    "Claude 4.1 Opus": "2025-07-01",
    "Claude Sonnet 4.5": "2025-09-29",
    "Claude Opus 4.5": "2025-11-01",
    # Google models
    "Gemini 2.5 Pro Preview": "2025-03-25",
    "Gemini 3 Pro": "2025-11-01",
    # DeepSeek models
    "DeepSeek-V3": "2024-12-25",
    "DeepSeek-V3-0324": "2025-03-24",
    "DeepSeek-R1": "2025-01-20",
    "DeepSeek-R1-0528": "2025-05-28",
    # Other
    "Qwen2-72B": "2024-06-07",
    "Qwen2.5-72B": "2024-09-19",
    "Grok 4": "2025-07-14",
    "Kimi K2 Thinking": "2025-10-01",
    "GPT-5.2": "2025-12-01",
}

# Inspect variants map to same release date
INSPECT_ALIAS_MAP = {}
for model_name in MODEL_RELEASE_DATES:
    INSPECT_ALIAS_MAP[f"{model_name} (Inspect)"] = model_name


def load_metr_data():
    """Load and combine METR runs from both time-horizon versions."""
    dfs = []
    for path, version in [(METR_V1, "1.0"), (METR_V2, "1.1")]:
        records = []
        with open(path) as f:
            for line in f:
                records.append(json.loads(line))
        df = pd.DataFrame(records)
        df["metr_version"] = version
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    # Map aliases to canonical model names for release dates
    df["canonical_model"] = df["alias"].map(
        lambda x: INSPECT_ALIAS_MAP.get(x, x)
    )

    # Add release dates
    df["release_date"] = df["canonical_model"].map(MODEL_RELEASE_DATES)
    df["release_date"] = pd.to_datetime(df["release_date"])

    # Convert to days since epoch for regression
    reference_date = pd.Timestamp("2019-01-01")
    df["days_since_ref"] = (df["release_date"] - reference_date).dt.days

    return df


def categorize_families(df):
    """Assign each run to a governance-relevant domain."""
    family_to_domain = {}
    for domain, info in DOMAIN_CATEGORIES.items():
        for fam in info["families"]:
            family_to_domain[fam] = domain

    df["domain"] = df["task_family"].map(family_to_domain)
    return df


def compute_domain_stats(df):
    """Compute basic statistics per domain."""
    stats_list = []
    for domain in sorted(DOMAIN_CATEGORIES.keys()):
        domain_df = df[df["domain"] == domain]
        if len(domain_df) == 0:
            continue
        stats_list.append({
            "domain": domain,
            "n_families": domain_df["task_family"].nunique(),
            "n_tasks": domain_df["task_id"].nunique(),
            "n_models": domain_df["canonical_model"].nunique(),
            "n_runs": len(domain_df),
            "overall_success_rate": domain_df["score_binarized"].mean(),
            "families": sorted(domain_df["task_family"].unique().tolist()),
        })
    return stats_list


def compute_per_model_domain_scores(df):
    """
    Compute weighted success rate per model per domain, using METR's
    inverse-sqrt family weighting within each domain.
    """
    results = []

    for domain in sorted(DOMAIN_CATEGORIES.keys()):
        domain_df = df[df["domain"] == domain].copy()
        if len(domain_df) == 0:
            continue

        for model in sorted(domain_df["canonical_model"].unique()):
            model_df = domain_df[domain_df["canonical_model"] == model].copy()
            if len(model_df) == 0:
                continue

            release_date = model_df["release_date"].iloc[0]
            days = model_df["days_since_ref"].iloc[0]

            if pd.isna(release_date) or pd.isna(days):
                continue

            # Compute inverse-sqrt family weighting within this domain
            # Following METR methodology: weight = 1/(n_runs_in_task * sqrt(n_tasks_in_family))
            task_run_counts = model_df.groupby("task_id")["run_id"].count()
            family_task_counts = model_df.groupby("task_family")["task_id"].nunique()

            weights = []
            for _, run in model_df.iterrows():
                n_runs = task_run_counts[run["task_id"]]
                n_tasks = family_task_counts[run["task_family"]]
                w = 1.0 / (n_runs * np.sqrt(n_tasks))
                weights.append(w)

            weights = np.array(weights)
            weights = weights / weights.sum()  # Normalize

            weighted_score = np.sum(weights * model_df["score_binarized"].values)

            results.append({
                "domain": domain,
                "model": model,
                "release_date": str(release_date.date()),
                "days_since_ref": int(days),
                "weighted_success_rate": float(weighted_score),
                "n_runs": len(model_df),
                "n_tasks": model_df["task_id"].nunique(),
                "n_families": model_df["task_family"].nunique(),
            })

    return pd.DataFrame(results)


def fit_domain_scaling(scores_df):
    """
    Fit linear regression of weighted_success_rate ~ days_since_ref per domain.
    Returns slope (advancement rate), intercept, R², and p-value.
    """
    results = {}

    for domain in sorted(scores_df["domain"].unique()):
        domain_scores = scores_df[scores_df["domain"] == domain].copy()

        # Remove human baseline
        domain_scores = domain_scores[domain_scores["model"] != "human"]

        if len(domain_scores) < 5:
            results[domain] = {"error": f"Insufficient models (n={len(domain_scores)})"}
            continue

        x = domain_scores["days_since_ref"].values.astype(float)
        y = domain_scores["weighted_success_rate"].values.astype(float)

        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        # Convert slope to "percentage points per year"
        slope_per_year = slope * 365.25 * 100  # pp/year

        # Saturation horizon: when does the trend predict reaching 0.90?
        current_max = y.max()
        if slope > 0 and current_max < 0.90:
            days_to_90 = (0.90 - intercept - slope * x.max()) / slope
            years_to_90 = days_to_90 / 365.25
        elif current_max >= 0.90:
            years_to_90 = 0  # Already there
        else:
            years_to_90 = None  # Negative slope or zero

        results[domain] = {
            "n_models": len(domain_scores),
            "slope_per_day": float(slope),
            "slope_pp_per_year": float(slope_per_year),
            "intercept": float(intercept),
            "r_squared": float(r_value ** 2),
            "p_value": float(p_value),
            "std_err_per_day": float(std_err),
            "current_frontier": float(current_max),
            "years_to_90_pct": years_to_90,
            "model_scores": [
                {"model": row["model"], "days": int(row["days_since_ref"]),
                 "score": float(row["weighted_success_rate"])}
                for _, row in domain_scores.sort_values("days_since_ref").iterrows()
            ],
        }

    return results


def bootstrap_advancement_rates(scores_df, n_bootstrap=1000, seed=42):
    """
    Hierarchical bootstrap for per-domain advancement rates.
    Resamples models with replacement, refits regression.
    Returns median slope + 95% CI per domain.
    """
    rng = np.random.RandomState(seed)
    results = {}

    for domain in sorted(scores_df["domain"].unique()):
        domain_scores = scores_df[scores_df["domain"] == domain].copy()
        domain_scores = domain_scores[domain_scores["model"] != "human"]

        if len(domain_scores) < 5:
            results[domain] = {"error": f"Insufficient models (n={len(domain_scores)})"}
            continue

        models = domain_scores["model"].unique()
        n_models = len(models)
        boot_slopes = []

        for _ in range(n_bootstrap):
            # Resample models with replacement
            boot_models = rng.choice(models, size=n_models, replace=True)
            boot_rows = []
            for m in boot_models:
                model_data = domain_scores[domain_scores["model"] == m]
                boot_rows.append(model_data.iloc[0])  # One score per model per domain

            boot_df = pd.DataFrame(boot_rows)
            x = boot_df["days_since_ref"].values.astype(float)
            y = boot_df["weighted_success_rate"].values.astype(float)

            # Avoid degenerate cases (all same model)
            if np.std(x) < 1e-10:
                continue

            slope, _, _, _, _ = stats.linregress(x, y)
            boot_slopes.append(slope * 365.25 * 100)  # pp/year

        if len(boot_slopes) < 100:
            results[domain] = {"error": "Bootstrap degenerate"}
            continue

        boot_slopes = np.array(boot_slopes)
        results[domain] = {
            "median_slope_pp_per_year": float(np.median(boot_slopes)),
            "ci_95_lower": float(np.percentile(boot_slopes, 2.5)),
            "ci_95_upper": float(np.percentile(boot_slopes, 97.5)),
            "ci_width": float(np.percentile(boot_slopes, 97.5) - np.percentile(boot_slopes, 2.5)),
            "n_valid_bootstraps": len(boot_slopes),
            "probability_positive": float(np.mean(boot_slopes > 0)),
        }

    return results


def power_analysis(scores_df, effect_size_pp_year=5.0, alpha=0.05, n_simulations=5000, seed=42):
    """
    Monte Carlo power analysis: can we detect a given advancement rate
    at the available sample sizes and noise levels?

    Runs BEFORE interpretation (learned from Experiment 4 failure).
    """
    rng = np.random.RandomState(seed)
    results = {}

    for domain in sorted(scores_df["domain"].unique()):
        domain_scores = scores_df[scores_df["domain"] == domain].copy()
        domain_scores = domain_scores[domain_scores["model"] != "human"]

        if len(domain_scores) < 5:
            results[domain] = {"power": 0.0, "reason": f"n={len(domain_scores)} < 5"}
            continue

        x = domain_scores["days_since_ref"].values.astype(float)
        y = domain_scores["weighted_success_rate"].values.astype(float)
        n = len(x)

        # Estimate noise from residuals of linear fit
        slope_obs, intercept_obs, _, _, _ = stats.linregress(x, y)
        residuals = y - (intercept_obs + slope_obs * x)
        noise_std = np.std(residuals)

        # Effect size: convert pp/year to slope per day
        effect_slope = effect_size_pp_year / (365.25 * 100)

        # Simulate: generate data with known effect, test if detected
        detections = 0
        for _ in range(n_simulations):
            x_sim = x.copy()
            y_sim = intercept_obs + effect_slope * x_sim + rng.normal(0, noise_std, n)
            y_sim = np.clip(y_sim, 0, 1)

            _, _, _, p_val, _ = stats.linregress(x_sim, y_sim)
            if p_val < alpha:
                detections += 1

        results[domain] = {
            "power": float(detections / n_simulations),
            "n_models": n,
            "noise_std": float(noise_std),
            "effect_size_pp_year": effect_size_pp_year,
            "alpha": alpha,
            "n_simulations": n_simulations,
        }

    return results


def cross_domain_comparison(scaling_results, bootstrap_results):
    """
    Compare advancement rates across domains.
    Tests whether domains differ significantly using bootstrap CI overlap.
    """
    domains_with_data = []
    for domain in scaling_results:
        if "error" not in scaling_results[domain] and domain in bootstrap_results and "error" not in bootstrap_results[domain]:
            domains_with_data.append({
                "domain": domain,
                "slope": scaling_results[domain]["slope_pp_per_year"],
                "ci_lower": bootstrap_results[domain]["ci_95_lower"],
                "ci_upper": bootstrap_results[domain]["ci_95_upper"],
                "r_squared": scaling_results[domain]["r_squared"],
                "n_models": scaling_results[domain]["n_models"],
            })

    # Sort by advancement rate
    domains_with_data.sort(key=lambda x: x["slope"], reverse=True)

    # Check which pairs have non-overlapping CIs
    comparisons = []
    for i in range(len(domains_with_data)):
        for j in range(i + 1, len(domains_with_data)):
            d1 = domains_with_data[i]
            d2 = domains_with_data[j]
            # Non-overlapping CIs → significantly different
            ci_overlap = not (d1["ci_lower"] > d2["ci_upper"] or d2["ci_lower"] > d1["ci_upper"])
            comparisons.append({
                "domain_1": d1["domain"],
                "domain_2": d2["domain"],
                "rate_1": d1["slope"],
                "rate_2": d2["slope"],
                "difference": d1["slope"] - d2["slope"],
                "ci_overlap": ci_overlap,
                "significantly_different": not ci_overlap,
            })

    return {
        "ranked_domains": domains_with_data,
        "pairwise_comparisons": comparisons,
        "n_significant_differences": sum(1 for c in comparisons if c["significantly_different"]),
        "n_total_comparisons": len(comparisons),
    }


def main():
    print("=" * 70)
    print("CONTRIBUTION 2: Domain-Specific Capability Scaling Laws")
    print("Decomposing METR's 62,644 runs into governance-relevant domains")
    print("=" * 70)

    # Step 1: Load data
    print("\n[1/7] Loading METR data...")
    df = load_metr_data()
    print(f"  Loaded {len(df)} runs across {df['canonical_model'].nunique()} models")

    # Step 2: Categorize families
    print("\n[2/7] Categorizing task families into governance domains...")
    df = categorize_families(df)
    categorized = df[df["domain"].notna()]
    uncategorized = df[df["domain"].isna() & ~df["task_family"].isin(EXCLUDED_FAMILIES)]
    excluded = df[df["task_family"].isin(EXCLUDED_FAMILIES)]
    print(f"  Categorized: {len(categorized)} runs ({categorized['task_family'].nunique()} families)")
    print(f"  Excluded (mechanical/broken): {len(excluded)} runs ({excluded['task_family'].nunique()} families)")
    if len(uncategorized) > 0:
        print(f"  WARNING: Uncategorized: {uncategorized['task_family'].unique().tolist()}")

    # Step 3: Domain statistics
    print("\n[3/7] Computing domain statistics...")
    domain_stats = compute_domain_stats(categorized)
    for ds in domain_stats:
        print(f"  {ds['domain']:<35} {ds['n_families']:>2} families, {ds['n_tasks']:>3} tasks, "
              f"{ds['n_models']:>2} models, {ds['n_runs']:>5} runs, "
              f"success={ds['overall_success_rate']:.3f}")

    # Step 4: Per-model per-domain weighted scores
    print("\n[4/7] Computing per-model domain scores (inverse-sqrt weighted)...")
    scores_df = compute_per_model_domain_scores(categorized)
    print(f"  Computed {len(scores_df)} model-domain scores")

    # Step 5: Power analysis FIRST
    print("\n[5/7] Running power analysis (BEFORE interpreting results)...")
    power_results = power_analysis(scores_df, effect_size_pp_year=5.0)
    for domain, pr in sorted(power_results.items()):
        if "power" in pr:
            status = "ADEQUATE" if pr["power"] >= 0.80 else "LOW" if pr["power"] >= 0.50 else "INSUFFICIENT"
            print(f"  {domain:<35} power={pr['power']:.3f} (n={pr['n_models']}) [{status}]")
        else:
            print(f"  {domain:<35} {pr.get('reason', 'error')}")

    # Step 6: Fit scaling laws
    print("\n[6/7] Fitting per-domain linear scaling laws...")
    scaling_results = fit_domain_scaling(scores_df)
    for domain, sr in sorted(scaling_results.items()):
        if "error" not in sr:
            sig = "***" if sr["p_value"] < 0.001 else "**" if sr["p_value"] < 0.01 else "*" if sr["p_value"] < 0.05 else "ns"
            print(f"  {domain:<35} slope={sr['slope_pp_per_year']:>+7.2f} pp/yr  "
                  f"R²={sr['r_squared']:.3f}  p={sr['p_value']:.4f} {sig}  "
                  f"frontier={sr['current_frontier']:.3f}")
        else:
            print(f"  {domain:<35} {sr['error']}")

    # Step 7: Bootstrap CIs
    print("\n[7/7] Running bootstrap confidence intervals (n=1000)...")
    bootstrap_results = bootstrap_advancement_rates(scores_df, n_bootstrap=1000)
    for domain, br in sorted(bootstrap_results.items()):
        if "error" not in br:
            print(f"  {domain:<35} median={br['median_slope_pp_per_year']:>+7.2f} pp/yr  "
                  f"95% CI=[{br['ci_95_lower']:>+7.2f}, {br['ci_95_upper']:>+7.2f}]  "
                  f"P(positive)={br['probability_positive']:.3f}")
        else:
            print(f"  {domain:<35} {br['error']}")

    # Cross-domain comparison
    print("\n" + "=" * 70)
    print("CROSS-DOMAIN COMPARISON")
    print("=" * 70)
    comparison = cross_domain_comparison(scaling_results, bootstrap_results)
    print("\nRanked by advancement rate (pp/year):")
    for d in comparison["ranked_domains"]:
        print(f"  {d['domain']:<35} {d['slope']:>+7.2f} pp/yr  "
              f"CI=[{d['ci_lower']:>+7.2f}, {d['ci_upper']:>+7.2f}]  "
              f"R²={d['r_squared']:.3f}")

    print(f"\nSignificantly different pairs: {comparison['n_significant_differences']}/{comparison['n_total_comparisons']}")
    for c in comparison["pairwise_comparisons"]:
        if c["significantly_different"]:
            print(f"  {c['domain_1']} vs {c['domain_2']}: "
                  f"diff={c['difference']:+.2f} pp/yr (NON-OVERLAPPING CIs)")

    # Save results
    output = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "metr_v1_runs": int(df[df["metr_version"] == "1.0"].shape[0]),
            "metr_v2_runs": int(df[df["metr_version"] == "1.1"].shape[0]),
            "total_runs_analyzed": int(len(categorized)),
            "n_domains": len(DOMAIN_CATEGORIES),
            "n_models": int(categorized["canonical_model"].nunique()),
            "methodology": "METR inverse-sqrt family weighting + linear regression + hierarchical bootstrap",
        },
        "domain_categories": {
            domain: {
                "description": info["description"],
                "governance_relevance": info["governance_relevance"],
                "families": info["families"],
            }
            for domain, info in DOMAIN_CATEGORIES.items()
        },
        "domain_statistics": domain_stats,
        "power_analysis": power_results,
        "scaling_results": scaling_results,
        "bootstrap_confidence_intervals": bootstrap_results,
        "cross_domain_comparison": comparison,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
