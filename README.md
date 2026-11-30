# Cluster-Informed Multi-Armed Bandits for Maximizing Click-Through Rate on Amazon PPC Advertisements
Repository for COMP 3106 Final. 

**Nicholas Tarsia-Plouffe** | Student #: 101338195

## Project Specs

**Environment:** Python 3.10

| Package | Version |
|---------|---------|
| numpy | 1.25.2 |
| scipy | 1.11.3 |
| cvxopt | 1.3.2 |
| matplotlib | 3.7.2 |
| pandas | 2.1.0 |

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Weekly Timeline & Milestones

| Week | Starting | Milestone |
|------|----------|-----------|
| 1 | Nov 9 | Get keyword data from the industry source and confirm its fields and usage permissions. Build the data pipeline and the click simulator. |
| 2 | Nov 16 | Embed keywords with a sentence-embedding model and cluster them with k-means, choosing the number of clusters by silhouette score. Plot the clusters in 2D, coloured by CTR. |
| 3 | Nov 23 | Implement plain Thompson Sampling, ε-greedy and UCB as baselines. Implement the cluster-informed Thompson Sampling and test it in the simulator. |
| 4 | Nov 30 | Run the main comparison and the new-keyword experiment, with keywords added during the run. Test the prior strength and the number of clusters. Produce result figures and start the report. |
| 5 | Dec 7 | Finish the report, prepare the demo, and clean up the repository and documentation, including a synthetic data sample. Demo during the week, with the report and code due Dec 11. |
