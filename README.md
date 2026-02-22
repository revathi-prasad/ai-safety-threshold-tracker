# Auditing the Audit: Evidence Sufficiency, Domain-Specific Scaling, and Structural Fragility in AI Safety Evaluation

AI safety governance increasingly depends on benchmark evaluations, yet the evaluation ecosystem itself has never been systematically assessed as an infrastructure system. We apply three established methodologies from adjacent fields to audit this infrastructure and find that **82% of governance-relevant evidence is rated INADEQUATE** by adapted GRADE criteria.

**Paper:** [arXiv:XXXX.XXXXX](https://arxiv.org/) *(forthcoming)*
**Blog post:** [LessWrong](https://lesswrong.com/) *(forthcoming)*
**Dataset:** [HuggingFace](https://huggingface.co/) *(forthcoming)*

---

## Key Findings

1. **Evidence Gap Map**: 64% of the 28-cell evidence matrix (7 safety domains x 4 capability tiers) is completely empty. 7 governance requirements covering deception and power-seeking have zero benchmark evidence.

2. **Domain-Specific Scaling**: Cyber exploitation capability is advancing at +12.6 pp/yr (95% CI: [9.8, 29.8]), roughly twice the rate of AI R&D capability (+7.3 pp/yr). Decomposed from 62,644 METR task runs across 6 governance-relevant domains.

3. **Ecosystem Fragility**: Every safety domain is a single point of failure. Remove any domain node and its governance requirements lose all evidence. WMDP is the sole evidence source for CBRN evaluation across 4 international governance frameworks.

## Interactive Tool

An interactive Streamlit dashboard lets you explore the evidence gaps, fragility graph, and capability trajectories.

```bash
pip install -r requirements.txt
streamlit run src/Tracker.py
```

Requires Python 3.9+.

## Repository Structure

```
src/
  Tracker.py                    # Main dashboard
  calculations.py               # Research-backed thresholds + evidence metadata
  data_loader.py                # Unified data loading (Epoch AI, METR, EGM, TVI)
  visualizations.py             # Plotly charts
  pages/
    1_Framework_Explainer.py    # Governance framework comparison
    2_Methodology.py            # TVI, GRADE, scaling methodology
    4_Policy_Explorer.py        # Policy requirements + incident cross-reference
    5_Trace_View.py             # Evaluation trace inspection
    6_Ecosystem_Fragility.py    # Interactive dependency graph + failure simulation
    8_Learning_Mode.py          # Educational scenarios
  experiments/
    analysis_1_evidence_gap_map.py        # Contribution 1: EGM + adapted GRADE
    analysis_2_capability_scaling.py      # Contribution 2: Domain-specific METR scaling
    supporting_factor_structure.py        # Supporting: g-factor replication
    experiment_1_irt.py                   # IRT analysis
    experiment_2_incident_linkage.py      # AIID cross-reference
    experiment_3_freshness.py             # Temporal Validity Index
  graph/
    dependency_graph.py         # Contribution 3: Ecosystem fragility analysis
  data_pipeline/
    schema.py                   # Unified data schema with provenance

data/
  unified/
    safety_eval_dataset.json    # 860 records, 152 models, 16 benchmarks
  experiments/                  # All analysis results (JSON)
  framework_mapping.json        # Governance requirement mappings
  raw/
    epoch_ai_benchmark_runs.csv # Epoch AI public data (CC-BY)
```

## Data Sources

| Source | Records | Access |
|--------|---------|--------|
| [Epoch AI](https://epoch.ai/benchmarks) benchmark runs | 695 | Public CSV, CC-BY |
| [METR](https://github.com/METR/eval-analysis-public) task-level runs | 62,644 | Public git repo |
| [WMDP](https://www.wmdp.ai/) published results | 9 | Published paper |
| [AI Incident Database](https://incidentdatabase.ai/) | 1,362 incidents | Public MongoDB dump |

## Methodology

- **Evidence Gap Map**: Adapted GRADE certainty assessment (Guyatt et al. 2011) + Kane's (2013) validity argument framework
- **Domain-Specific Scaling**: METR's inverse-sqrt family weighting, hierarchical bootstrap (1,000 iterations)
- **Ecosystem Fragility**: NetworkX dependency graph, fault tree analysis (IEC 61025), SPOF identification
- **Factor Analysis**: Principal axis factoring with varimax rotation on Epoch AI scoring matrix

## Citation

```bibtex
@article{prasad2026auditing,
  title={Auditing the Audit: Evidence Sufficiency, Domain-Specific Scaling,
         and Structural Fragility in AI Safety Evaluation},
  author={Prasad, Revathi},
  year={2026},
  note={APART Research Technical AI Governance Hackathon}
}
```

## License

MIT

## Acknowledgments

This research was conducted as part of the [APART Research](https://apartresearch.com) Technical AI Governance Hackathon (January 2026). Data from Epoch AI is used under CC-BY license. METR evaluation data is from their public analysis repository.
