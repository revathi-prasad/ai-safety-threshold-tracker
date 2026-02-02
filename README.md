# AI Safety Threshold Tracker

Interactive dashboard for tracking AI capabilities against governance thresholds.

## Installation

```bash
pip install -r requirements.txt
streamlit run src/Tracker.py
```

## Project Structure

```
src/
  Tracker.py          # Main Streamlit app
  calculations.py     # Threshold calculations
  visualizations.py   # Plotly charts
  data_loader.py      # Data loading utilities
  pages/              # Additional pages

data/
  expanded_metrics.json   # Model capability data
  metr_scores.json        # METR task horizon data
  wmdp_scores.json        # WMDP benchmark data
  fli_index.json          # FLI Safety Index data
  framework_mapping.json  # Governance framework mappings
```

## Data Sources

- METR Task Horizon evaluations (metr.org)
- SWE-Bench Verified leaderboard (swebench.com)
- WMDP Benchmark (Li et al., 2024 - arXiv:2403.03218)
- FLI AI Safety Index (futureoflife.org)
- Anthropic System Cards

## Requirements

- Python 3.9+
- Streamlit
- Plotly
- Pandas
