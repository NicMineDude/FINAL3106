# Cluster-Informed Multi-Armed Bandits for Maximizing Click-Through Rate on Amazon PPC Advertisements
Repository for the COMP 3106 final project.

**Nicholas Tarsia-Plouffe** | Student #: 101338195

## Setup

**Environment:** Python 3.10

| Package | Version |
|---------|---------|
| numpy | 1.25.2 |
| matplotlib | 3.7.2 |
| pandas | 2.1.0 |
| sentence-transformers | 6.3.0 |
| scikit-learn | 1.7.2 |

```bash
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model, you will need internet connection to run my program.

## Files

| File | Purpose |
|------|---------|
| `main.py` | Runs everything, preprocessing, clustering, both experiments, plots and summaries |
| `Keywords.py` | Loads the CSV, aggregates and filters keywords, embeds keyword text |
| `KeywordKmeans.py` | k-means clustering, silhouette scores, cluster plots |
| `BanditAlgorithms.py` | Thompson Sampling (plain, global prior, cluster prior), ε-greedy, UCB |
| `click_simulator.py` | Click simulator built from the keywords' CTRs |
| `synthetic_search_queries.csv` | Synthetic data in the same format as the real data |

## Synthetic data
The real dataset is confidential and not included. `synthetic_search_queries.csv` has the same format and lets the full pipeline run. Its CTRs were generated so that keywords in the same product theme have related CTRs, so cluster-informed Thompson Sampling performs better on it than on the real data. The synthetic data was generated with the help of Claude.

**The results in the report come from the real data only.** The `figures/` and `results/` folders in this repository come from a run on the synthetic data, and running the code overwrites them.

## Running
`DATA_PATH` in `main.py` is set to `./synthetic_search_queries.csv` by default. Run from the repository root:

```bash
python -u main.py | tee run_log.txt
```

This produces:
- `figures/`: silhouette scores, cluster plots, cumulative regret for both experiments
- `results/main/` and `results/newkw/` inside of `summary.csv` (mean ± std regret and clicks per method), `config.json` (settings used)

A full run (6 methods × 10 seeds × 2 experiments, T = 50,000) takes a while, and silhouette scoring at the start prints nothing for several minutes. For a quick test, lower `T` and `SEEDS` and set `RUN_SCORING = False` at the top of `main()`. All experiment and tuning settings are constants there too.