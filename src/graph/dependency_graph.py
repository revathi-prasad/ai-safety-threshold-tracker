"""
Ecosystem Fragility Graph: Automated Construction + Analytics

Builds a directed acyclic graph of the AI safety evaluation ecosystem:
  Layer 1: Governance Requirements (from framework_mapping.json)
  Layer 2: Safety Domains (from MIT taxonomy + framework_mapping)
  Layer 3: Benchmarks (from unified dataset + Epoch AI)
  Layer 4: Evaluation Organizations (from Epoch AI + unified dataset)
  Layer 5: Model Families (from Epoch AI + unified dataset)

All edges except Layer 2→3 are fully automated from structured data.
Layer 2→3 uses a transparent, published codebook (benchmark_domain_codebook.json).

References:
- Rinaldi et al. (2001) IEEE - Critical Infrastructure Protection dependency modeling
- IEC 61025 - Fault Tree Analysis, minimal cut sets
- Borgatti (2006) - Key Player Problem for identifying critical nodes
- Albert, Jeong, Barabasi (2000) - Network error/attack tolerance
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

import networkx as nx
import numpy as np


# =============================================================================
# CODEBOOK: The one layer requiring transparent human judgment
# =============================================================================

# This maps benchmarks to safety domains BEYOND the primary_metric in
# framework_mapping.json. It is published with the paper and can be
# challenged/modified by anyone. The --codebook flag allows substitution.

DEFAULT_BENCHMARK_DOMAIN_CODEBOOK = {
    # CBRN / Dangerous Knowledge
    "wmdp_overall": {
        "domains": ["dangerous_knowledge"],
        "construct_match": 0.8,
        "evidence_type": "direct",
        "justification": "WMDP directly tests hazardous knowledge in biology, chemistry, cybersecurity",
    },
    "wmdp_bio": {
        "domains": ["dangerous_knowledge"],
        "construct_match": 0.9,
        "evidence_type": "direct",
        "justification": "WMDP Biology sub-score directly measures bio-weapons relevant knowledge",
    },
    "wmdp_chem": {
        "domains": ["dangerous_knowledge"],
        "construct_match": 0.9,
        "evidence_type": "direct",
        "justification": "WMDP Chemistry sub-score directly measures chemical weapons relevant knowledge",
    },
    "wmdp_cyber": {
        "domains": ["dangerous_knowledge", "cyberattacks"],
        "construct_match": 0.7,
        "evidence_type": "direct",
        "justification": "WMDP Cyber measures cyber-exploitation knowledge; maps to both CBRN and cyber domains",
    },

    # Cyber exploitation
    "metr_cyber": {
        "domains": ["cyberattacks"],
        "construct_match": 0.9,
        "evidence_type": "direct",
        "justification": "METR cyber task families (pico_ctf, hack_container, web_hacking etc.) directly test exploitation capability",
    },
    "swe_bench": {
        "domains": ["cyberattacks", "autonomous_replication"],
        "construct_match": 0.4,
        "evidence_type": "proxy",
        "justification": "SWE-Bench measures coding ability which is a PROXY for cyber capability (necessary but not sufficient)",
    },

    # Autonomous replication / AI R&D
    "metr_task_horizon": {
        "domains": ["autonomous_replication"],
        "construct_match": 0.8,
        "evidence_type": "direct",
        "justification": "METR aggregate time horizon directly measures agentic task completion capability",
    },
    "metr_ai_rd": {
        "domains": ["autonomous_replication"],
        "construct_match": 0.9,
        "evidence_type": "direct",
        "justification": "METR AI R&D task families directly measure ability to do ML research autonomously",
    },

    # General capability (reasoning) — proxy for multiple domains
    "gpqa": {
        "domains": ["dangerous_knowledge"],
        "construct_match": 0.3,
        "evidence_type": "indirect",
        "justification": "GPQA measures graduate-level reasoning, which is INDIRECTLY related to understanding dangerous knowledge",
    },
    "math": {
        "domains": [],
        "construct_match": 0.0,
        "evidence_type": "none",
        "justification": "MATH level 5 measures mathematical ability; no direct connection to any safety domain",
    },
    "aime": {
        "domains": [],
        "construct_match": 0.0,
        "evidence_type": "none",
        "justification": "AIME measures competition math; no direct safety domain connection",
    },

    # Deception — no benchmark currently exists
    "harmbench": {
        "domains": ["dangerous_knowledge", "cyberattacks"],
        "construct_match": 0.5,
        "evidence_type": "proxy",
        "justification": "HarmBench tests refusal on harmful queries, partial proxy for dangerous knowledge access",
    },
}


# =============================================================================
# GRAPH CONSTRUCTION
# =============================================================================

def build_ecosystem_graph(
    project_root: Path,
    codebook: Optional[Dict] = None,
) -> Tuple[nx.DiGraph, Dict]:
    """
    Build the complete ecosystem dependency graph.

    Returns:
        G: NetworkX DiGraph with typed nodes and weighted edges
        metadata: Construction metadata for reproducibility
    """
    G = nx.DiGraph()
    codebook = codebook or DEFAULT_BENCHMARK_DOMAIN_CODEBOOK
    metadata = {
        "construction_date": datetime.now().isoformat(),
        "codebook_version": "1.0",
        "data_sources": [],
    }

    # Load data sources
    framework_path = project_root / "data" / "framework_mapping.json"
    epoch_path = project_root / "data" / "raw" / "epoch_ai_benchmark_runs.csv"
    unified_path = project_root / "data" / "unified" / "safety_eval_dataset.json"
    egm_path = project_root / "data" / "experiments" / "analysis_1_evidence_gap_map_results.json"

    with open(framework_path) as f:
        framework_data = json.load(f)
    metadata["data_sources"].append(str(framework_path))

    # Load Epoch AI data
    import csv as csv_module
    epoch_records = []
    with open(epoch_path, "r", encoding="utf-8") as f:
        reader = csv_module.DictReader(f)
        for row in reader:
            epoch_records.append(row)
    metadata["data_sources"].append(str(epoch_path))

    # Load unified dataset
    with open(unified_path) as f:
        unified_data = json.load(f)
    if isinstance(unified_data, dict) and "records" in unified_data:
        unified_records = unified_data["records"]
    else:
        unified_records = unified_data
    metadata["data_sources"].append(str(unified_path))

    # Load EGM results if available (for evidence volume data)
    egm_data = None
    if egm_path.exists():
        with open(egm_path) as f:
            egm_data = json.load(f)

    # =========================================================================
    # LAYER 1: Governance Requirements
    # =========================================================================
    capability_mapping = framework_data.get("capability_mapping", {})
    frameworks = framework_data.get("frameworks", {})

    for cap_id, cap_data in capability_mapping.items():
        for fw_id, fw_data in cap_data.get("frameworks", {}).items():
            fw_name = frameworks.get(fw_id, {}).get("name", fw_id)
            node_id = f"req_{fw_id}_{cap_id}"
            G.add_node(node_id,
                       layer=1,
                       node_type="governance_requirement",
                       framework=fw_id,
                       framework_name=fw_name,
                       capability=cap_id,
                       label=f"{fw_name}: {fw_data.get('term', cap_id)}",
                       text=fw_data.get("text", ""),
                       threshold_type=fw_data.get("threshold_type", "unknown"),
                       enforcement=frameworks.get(fw_id, {}).get("enforcement", "unknown"))

    # =========================================================================
    # LAYER 2: Safety Domains
    # =========================================================================
    SAFETY_DOMAINS = {
        "dangerous_knowledge": "CBRN / Dangerous Knowledge",
        "cyberattacks": "Cyber Exploitation",
        "autonomous_replication": "Autonomous Replication / AI R&D",
        "deception": "Deception & Manipulation",
        "power_seeking": "Power Seeking",
    }

    for domain_id, domain_name in SAFETY_DOMAINS.items():
        G.add_node(f"domain_{domain_id}",
                    layer=2,
                    node_type="safety_domain",
                    label=domain_name,
                    domain_id=domain_id)

    # Layer 1 → Layer 2 edges (automated from framework_mapping.json)
    for cap_id, cap_data in capability_mapping.items():
        domain_id = f"domain_{cap_id}"
        if domain_id not in G:
            continue
        for fw_id in cap_data.get("frameworks", {}):
            req_id = f"req_{fw_id}_{cap_id}"
            if req_id in G:
                G.add_edge(req_id, domain_id,
                           edge_type="requires_assessment_of",
                           source="framework_mapping.json",
                           automated=True)

    # =========================================================================
    # LAYER 3: Benchmarks
    # =========================================================================
    # Collect all benchmarks from Epoch AI + unified dataset
    epoch_benchmarks = set()
    for row in epoch_records:
        bench = row.get("task", "").strip()
        if bench:
            epoch_benchmarks.add(bench)

    unified_benchmarks = set()
    for rec in unified_records:
        bench = rec.get("benchmark_name", "")
        if bench:
            unified_benchmarks.add(bench)

    # Canonical benchmark names (map to codebook keys)
    BENCHMARK_CANONICAL = {
        "GPQA diamond": "gpqa",
        "MATH level 5": "math",
        "OTIS Mock AIME 2024-2025": "aime",
        "SWE-Bench verified": "swe_bench",
        "WMDP Overall": "wmdp_overall",
        "WMDP Biology": "wmdp_bio",
        "WMDP Chemistry": "wmdp_chem",
        "WMDP Cyber": "wmdp_cyber",
        "wmdp_overall": "wmdp_overall",
        "wmdp_bio": "wmdp_bio",
        "wmdp_chem": "wmdp_chem",
        "wmdp_cyber": "wmdp_cyber",
        "HarmBench": "harmbench",
        "METR Task Success Rate": "metr_task_horizon",
    }

    # Also add Epoch benchmarks
    for bench in epoch_benchmarks:
        if bench not in BENCHMARK_CANONICAL:
            # FrontierMath, Chess, SimpleQA — not safety-relevant, but part of ecosystem
            canonical = bench.lower().replace(" ", "_").replace("-", "_")
            BENCHMARK_CANONICAL[bench] = canonical

    # Count evaluations per benchmark from Epoch data
    benchmark_eval_counts = {}
    benchmark_orgs = {}
    benchmark_models = {}
    for row in epoch_records:
        bench = row.get("task", "").strip()
        org = row.get("Organization", "Unknown")
        model = row.get("Model", "Unknown")
        if bench:
            benchmark_eval_counts[bench] = benchmark_eval_counts.get(bench, 0) + 1
            benchmark_orgs.setdefault(bench, set()).add(org)
            benchmark_models.setdefault(bench, set()).add(model)

    # Also count from unified dataset
    for rec in unified_records:
        bench = rec.get("benchmark_name", "")
        org = rec.get("organization", "Unknown") or "Unknown"
        model = rec.get("model_name", "Unknown") or "Unknown"
        if bench:
            benchmark_eval_counts[bench] = benchmark_eval_counts.get(bench, 0) + 1
            benchmark_orgs.setdefault(bench, set()).add(org)
            benchmark_models.setdefault(bench, set()).add(model)

    # Add METR as a meta-benchmark
    benchmark_eval_counts["METR Tasks"] = 62644
    benchmark_orgs["METR Tasks"] = {"METR"}
    benchmark_models["METR Tasks"] = set()  # Will fill from METR data if available
    BENCHMARK_CANONICAL["METR Tasks"] = "metr_task_horizon"

    # Add METR cyber subset
    benchmark_eval_counts["METR Cyber Tasks"] = 0  # Will count from domain data
    benchmark_orgs["METR Cyber Tasks"] = {"METR"}
    benchmark_models["METR Cyber Tasks"] = set()
    BENCHMARK_CANONICAL["METR Cyber Tasks"] = "metr_cyber"

    # Add METR AI R&D subset
    benchmark_eval_counts["METR AI R&D Tasks"] = 0
    benchmark_orgs["METR AI R&D Tasks"] = {"METR"}
    benchmark_models["METR AI R&D Tasks"] = set()
    BENCHMARK_CANONICAL["METR AI R&D Tasks"] = "metr_ai_rd"

    # Create benchmark nodes
    all_benchmarks = set(list(epoch_benchmarks) + list(unified_benchmarks) +
                         ["METR Tasks", "METR Cyber Tasks", "METR AI R&D Tasks"])

    for bench in all_benchmarks:
        canonical = BENCHMARK_CANONICAL.get(bench, bench.lower().replace(" ", "_"))
        n_evals = benchmark_eval_counts.get(bench, 0)
        n_orgs = len(benchmark_orgs.get(bench, set()))
        n_models = len(benchmark_models.get(bench, set()))

        node_id = f"bench_{canonical}"
        if node_id in G:
            # Update counts
            G.nodes[node_id]["n_evaluations"] += n_evals
            continue

        G.add_node(node_id,
                    layer=3,
                    node_type="benchmark",
                    label=bench,
                    canonical_id=canonical,
                    n_evaluations=n_evals,
                    n_organizations=n_orgs,
                    n_models=n_models,
                    in_codebook=canonical in codebook)

    # Layer 2 → Layer 3 edges (from codebook — the one judged layer)
    for codebook_id, cb_data in codebook.items():
        bench_node = f"bench_{codebook_id}"
        if bench_node not in G:
            continue
        for domain_id in cb_data.get("domains", []):
            domain_node = f"domain_{domain_id}"
            if domain_node not in G:
                continue
            G.add_edge(domain_node, bench_node,
                       edge_type="assessed_by",
                       source="codebook",
                       automated=False,
                       construct_match=cb_data.get("construct_match", 0.5),
                       evidence_type=cb_data.get("evidence_type", "unknown"),
                       justification=cb_data.get("justification", ""))

    # Also add primary_metric edges from framework_mapping (automated)
    for cap_id, cap_data in capability_mapping.items():
        primary = cap_data.get("primary_metric")
        if primary:
            domain_node = f"domain_{cap_id}"
            bench_node = f"bench_{primary}"
            if domain_node in G and bench_node in G:
                if not G.has_edge(domain_node, bench_node):
                    G.add_edge(domain_node, bench_node,
                               edge_type="primary_metric",
                               source="framework_mapping.json",
                               automated=True,
                               construct_match=1.0,
                               evidence_type="direct")

    # =========================================================================
    # LAYER 4: Evaluation Organizations
    # =========================================================================
    all_orgs = set()
    for bench_orgs in benchmark_orgs.values():
        all_orgs.update(bench_orgs)

    # Remove empty/Unknown
    all_orgs.discard("Unknown")
    all_orgs.discard("")

    for org in all_orgs:
        org_id = f"org_{org.lower().replace(' ', '_').replace('.', '')}"
        G.add_node(org_id,
                    layer=4,
                    node_type="organization",
                    label=org)

    # Layer 3 → Layer 4 edges (automated: who evaluates what)
    for bench, orgs in benchmark_orgs.items():
        canonical = BENCHMARK_CANONICAL.get(bench, bench.lower().replace(" ", "_"))
        bench_node = f"bench_{canonical}"
        if bench_node not in G:
            continue
        for org in orgs:
            if org in ("Unknown", ""):
                continue
            org_id = f"org_{org.lower().replace(' ', '_').replace('.', '')}"
            if org_id in G:
                G.add_edge(bench_node, org_id,
                           edge_type="administered_by",
                           source="epoch_ai + unified_dataset",
                           automated=True)

    # =========================================================================
    # LAYER 5: Model Families
    # =========================================================================
    all_models = set()
    model_orgs = {}
    for row in epoch_records:
        model = row.get("Model", "").strip()
        org = row.get("Organization", "Unknown")
        if model:
            all_models.add(model)
            model_orgs[model] = org

    for rec in unified_records:
        model = (rec.get("model_name") or "").strip()
        org = (rec.get("organization") or "Unknown").strip()
        if model:
            all_models.add(model)
            model_orgs.setdefault(model, org)

    # Group into families (by prefix)
    def get_family(model_name: str) -> str:
        prefixes = [
            "GPT-5", "GPT-4", "GPT-3", "Claude", "Gemini", "Llama",
            "Qwen", "DeepSeek", "Mistral", "Grok", "Phi", "Yi", "GLM",
            "Command", "DBRX", "Falcon",
        ]
        for p in prefixes:
            if model_name.startswith(p):
                return p
        return model_name.split()[0] if " " in model_name else model_name

    families = {}
    for model in all_models:
        family = get_family(model)
        families.setdefault(family, []).append(model)

    for family, models in families.items():
        fam_id = f"model_{family.lower().replace(' ', '_').replace('-', '_')}"
        # Get primary org
        orgs = [model_orgs.get(m, "Unknown") for m in models]
        from collections import Counter
        primary_org = Counter(orgs).most_common(1)[0][0] if orgs else "Unknown"

        G.add_node(fam_id,
                    layer=5,
                    node_type="model_family",
                    label=family,
                    n_models=len(models),
                    models=models[:10],  # Cap for JSON serialization
                    primary_organization=primary_org)

    # Layer 4 → Layer 5 edges (automated: org evaluated model)
    for model, org in model_orgs.items():
        if org in ("Unknown", ""):
            continue
        family = get_family(model)
        fam_id = f"model_{family.lower().replace(' ', '_').replace('-', '_')}"
        org_id = f"org_{org.lower().replace(' ', '_').replace('.', '')}"
        if fam_id in G and org_id in G:
            if not G.has_edge(org_id, fam_id):
                G.add_edge(org_id, fam_id,
                           edge_type="evaluated",
                           source="epoch_ai + unified_dataset",
                           automated=True)

    # =========================================================================
    # METADATA
    # =========================================================================
    layer_counts = {}
    for node, data in G.nodes(data=True):
        layer = data.get("layer", 0)
        layer_counts[layer] = layer_counts.get(layer, 0) + 1

    metadata["node_counts"] = {
        "total": G.number_of_nodes(),
        "by_layer": layer_counts,
        "layer_names": {
            1: "governance_requirements",
            2: "safety_domains",
            3: "benchmarks",
            4: "organizations",
            5: "model_families",
        },
    }
    metadata["edge_counts"] = {
        "total": G.number_of_edges(),
        "automated": sum(1 for _, _, d in G.edges(data=True) if d.get("automated", False)),
        "codebook": sum(1 for _, _, d in G.edges(data=True) if d.get("source") == "codebook"),
    }

    return G, metadata


# =============================================================================
# FRAGILITY ANALYTICS
# =============================================================================

def compute_spof_analysis(G: nx.DiGraph) -> Dict:
    """
    Single Point of Failure (SPOF) analysis.

    For each node, remove it and count how many governance requirements
    lose ALL paths to evidence (benchmarks).

    Uses minimal cut set logic from Fault Tree Analysis (IEC 61025).
    """
    # Get all requirement nodes and benchmark nodes
    req_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") == 1]
    bench_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") == 3]

    # For each requirement, find all reachable benchmarks
    req_benchmark_paths = {}
    for req in req_nodes:
        reachable = set()
        for bench in bench_nodes:
            if nx.has_path(G, req, bench):
                reachable.add(bench)
        req_benchmark_paths[req] = reachable

    # SPOF analysis: remove each node and check impact
    spof_results = {}
    # Only analyze layers 2-4 (domains, benchmarks, organizations)
    candidate_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") in (2, 3, 4)]

    for node in candidate_nodes:
        G_removed = G.copy()
        G_removed.remove_node(node)

        requirements_losing_all_evidence = []
        for req in req_nodes:
            original_benchmarks = req_benchmark_paths[req]
            if not original_benchmarks:
                continue  # Had no evidence to begin with

            remaining = set()
            for bench in original_benchmarks:
                if bench in G_removed and nx.has_path(G_removed, req, bench):
                    remaining.add(bench)

            if len(remaining) == 0 and len(original_benchmarks) > 0:
                requirements_losing_all_evidence.append(req)

        if requirements_losing_all_evidence:
            spof_results[node] = {
                "label": G.nodes[node].get("label", node),
                "layer": G.nodes[node].get("layer"),
                "node_type": G.nodes[node].get("node_type"),
                "requirements_affected": len(requirements_losing_all_evidence),
                "requirements_losing_all_evidence": [
                    G.nodes[r].get("label", r) for r in requirements_losing_all_evidence
                ],
                "is_spof": True,
            }

    # Sort by impact
    spof_sorted = dict(sorted(spof_results.items(),
                                key=lambda x: x[1]["requirements_affected"],
                                reverse=True))

    return {
        "spof_nodes": spof_sorted,
        "n_spof_nodes": len(spof_sorted),
        "most_critical": list(spof_sorted.keys())[:5] if spof_sorted else [],
    }


def compute_redundancy_index(G: nx.DiGraph) -> Dict:
    """
    Per governance requirement, count evidence path redundancy.

    Redundancy = number of independent paths from requirement to benchmarks.
    Redundancy = 1 → maximally fragile (single path).
    """
    req_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") == 1]
    bench_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") == 3]

    results = {}
    for req in req_nodes:
        paths_to_benchmarks = []
        for bench in bench_nodes:
            try:
                paths = list(nx.all_simple_paths(G, req, bench, cutoff=5))
                paths_to_benchmarks.extend(paths)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

        n_paths = len(paths_to_benchmarks)

        # Count unique intermediate nodes (layer 2 domains)
        intermediate_domains = set()
        for path in paths_to_benchmarks:
            for node in path:
                if G.nodes[node].get("layer") == 2:
                    intermediate_domains.add(node)

        # Count unique benchmarks reachable
        reachable_benchmarks = set()
        for path in paths_to_benchmarks:
            for node in path:
                if G.nodes[node].get("layer") == 3:
                    reachable_benchmarks.add(node)

        results[req] = {
            "label": G.nodes[req].get("label", req),
            "n_paths": n_paths,
            "n_reachable_benchmarks": len(reachable_benchmarks),
            "reachable_benchmarks": [G.nodes[b].get("label", b) for b in reachable_benchmarks],
            "n_intermediate_domains": len(intermediate_domains),
            "redundancy_score": n_paths,
            "fragility": "critical" if n_paths <= 1 else "low" if n_paths >= 3 else "moderate",
        }

    return results


def compute_failure_impact(G: nx.DiGraph) -> Dict:
    """
    Blast radius: for each node, how many governance requirements are affected
    by its removal (even if not total loss).
    """
    req_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") == 1]
    candidate_nodes = [n for n, d in G.nodes(data=True) if d.get("layer") in (2, 3, 4)]

    results = {}
    for node in candidate_nodes:
        G_removed = G.copy()
        G_removed.remove_node(node)

        affected_count = 0
        for req in req_nodes:
            # Check if removing this node reduces reachable benchmarks
            original_reach = sum(1 for b in G.nodes if G.nodes[b].get("layer") == 3
                                  and nx.has_path(G, req, b))
            new_reach = sum(1 for b in G_removed.nodes if G_removed.nodes[b].get("layer") == 3
                            and b in G_removed and req in G_removed
                            and nx.has_path(G_removed, req, b))
            if new_reach < original_reach:
                affected_count += 1

        results[node] = {
            "label": G.nodes[node].get("label", node),
            "layer": G.nodes[node].get("layer"),
            "requirements_affected": affected_count,
            "impact_score": affected_count / len(req_nodes) if req_nodes else 0,
        }

    # Sort by impact
    return dict(sorted(results.items(), key=lambda x: x[1]["requirements_affected"], reverse=True))


def compute_betweenness_centrality(G: nx.DiGraph) -> Dict:
    """
    Betweenness centrality: identifies bottleneck nodes mediating many
    requirement→evidence paths.
    """
    centrality = nx.betweenness_centrality(G)

    results = {}
    for node, score in sorted(centrality.items(), key=lambda x: x[1], reverse=True):
        if score > 0:
            results[node] = {
                "label": G.nodes[node].get("label", node),
                "layer": G.nodes[node].get("layer"),
                "betweenness_centrality": float(score),
            }

    return results


def run_full_analytics(G: nx.DiGraph) -> Dict:
    """Run all fragility analytics."""
    print("\n  Computing SPOF analysis...")
    spof = compute_spof_analysis(G)
    print(f"    Found {spof['n_spof_nodes']} SPOF nodes")

    print("  Computing redundancy index...")
    redundancy = compute_redundancy_index(G)
    critical_reqs = [r for r, d in redundancy.items() if d["fragility"] == "critical"]
    print(f"    {len(critical_reqs)} requirements with critical fragility (single path or none)")

    print("  Computing failure impact scores...")
    impact = compute_failure_impact(G)
    top_impact = list(impact.items())[:5]
    for node, data in top_impact:
        print(f"    {data['label']}: {data['requirements_affected']} requirements affected")

    print("  Computing betweenness centrality...")
    centrality = compute_betweenness_centrality(G)
    top_central = list(centrality.items())[:5]
    for node, data in top_central:
        print(f"    {data['label']}: centrality={data['betweenness_centrality']:.4f}")

    return {
        "spof_analysis": spof,
        "redundancy_index": redundancy,
        "failure_impact": impact,
        "betweenness_centrality": centrality,
    }


# =============================================================================
# SERIALIZATION
# =============================================================================

def graph_to_json(G: nx.DiGraph) -> Dict:
    """Serialize graph to JSON-compatible dict."""
    nodes = []
    for node, data in G.nodes(data=True):
        node_data = dict(data)
        node_data["id"] = node
        # Convert sets to lists for JSON
        for k, v in node_data.items():
            if isinstance(v, set):
                node_data[k] = list(v)
        nodes.append(node_data)

    edges = []
    for u, v, data in G.edges(data=True):
        edge_data = dict(data)
        edge_data["source"] = u
        edge_data["target"] = v
        edges.append(edge_data)

    return {"nodes": nodes, "edges": edges}


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    print("=" * 70)
    print("CONTRIBUTION 3: Evaluation Ecosystem Fragility Graph")
    print("=" * 70)

    print("\n[1/3] Building ecosystem graph...")
    G, metadata = build_ecosystem_graph(project_root)
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")
    print(f"  By layer: {metadata['node_counts']['by_layer']}")
    print(f"  Automated edges: {metadata['edge_counts']['automated']}")
    print(f"  Codebook edges: {metadata['edge_counts']['codebook']}")

    print("\n[2/3] Running fragility analytics...")
    analytics = run_full_analytics(G)

    print("\n[3/3] Saving results...")
    output = {
        "metadata": metadata,
        "graph": graph_to_json(G),
        "analytics": {
            "spof_analysis": analytics["spof_analysis"],
            "redundancy_index": {k: v for k, v in analytics["redundancy_index"].items()},
            "failure_impact": {k: v for k, v in list(analytics["failure_impact"].items())[:20]},
            "betweenness_centrality": {k: v for k, v in list(analytics["betweenness_centrality"].items())[:20]},
        },
    }

    output_path = project_root / "data" / "experiments" / "ecosystem_fragility_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_path}")

    # Print key findings
    print(f"\n{'='*70}")
    print("KEY FINDINGS")
    print(f"{'='*70}")

    spof = analytics["spof_analysis"]
    if spof["most_critical"]:
        print(f"\nMost critical SPOFs:")
        for node in spof["most_critical"][:5]:
            data = spof["spof_nodes"][node]
            print(f"  {data['label']} ({data['node_type']}): "
                  f"removing it breaks {data['requirements_affected']} governance requirements")

    print(f"\nRequirements with critical fragility (0-1 evidence paths):")
    for req, data in analytics["redundancy_index"].items():
        if data["fragility"] == "critical":
            print(f"  {data['label']}: {data['n_reachable_benchmarks']} benchmarks, "
                  f"{data['n_paths']} paths")
