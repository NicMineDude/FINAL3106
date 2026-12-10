import os
import csv
import json
import time
from Keywords import Keywords
from KeywordKmeans import KeywordKmeans
from click_simulator import ClickSim
from BanditAlgorithms import (ThompsonSampling, ClusterInformedThompsonSampling, EpsilonGreedy, UCB)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


'''
scoring(keywordKmeans, PLOTTING=False):

    Used for silhouette score analysis on the data set to decide values for k.
    Plot the scores if you choose to do so.

'''
def scoring(keywordKmeans, PLOTTING=False):

    keywordKmeans.silhouette_scoring()

    if (PLOTTING):
        keywordKmeans.plotScores()

'''
clustering_kmeans(keywordKmeans, ctrs, k_values=None, PLOTTING=False)

    Runs kmeans analysis on a list of k values
    Plot it if you choose to do so.

    Return: dict {k: cluster label per keyword}
'''
def clustering_kmeans(keywordKmeans, ctrs, k_values=None, PLOTTING=False):
    clusters = {}
    for k in (k_values or [10, 30, 50, 60]):
        clusters[k] = keywordKmeans.kmeans(k)
        if PLOTTING:
            keywordKmeans.plotKmeans(clusters[k], k, ctrs, f"cluster_{k}")
    return clusters

'''
split_keywords(kws, holdout_frac, seed)

    New keyword experiment, randomly hold back a fraction of keywords.

    Return: (initial keywords, held-back keywords)
'''
def split_keywords(kws, holdout_frac, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(kws))
    n_hold = int(len(kws) * holdout_frac)

    held_back = [kws[i] for i in order[:n_hold]]
    initial = [kws[i] for i in order[n_hold:]]
    return initial, held_back


def make_bandit(name, rng, sim, kws, available, cluster_of, one_cluster, random_cluster_of, m, s, s0, g0, epsilon, ucb_c):
    '''Build a fresh bandit for one run, upon the request of the name variable'''

    if name == "ts":
        return ThompsonSampling(rng, sim, kws, available)
    if name == "global_ts":    # every keyword in one cluster = global prior
        return ClusterInformedThompsonSampling(rng, sim, kws, one_cluster, available,
                                               m=m, s=s, s0=s0, g0=g0)
    if name == "cluster_ts":
        return ClusterInformedThompsonSampling(rng, sim, kws, cluster_of, available,
                                               m=m, s=s, s0=s0, g0=g0)
    if name == "random_ts":    # ablation: same cluster sizes, labels shuffled
        return ClusterInformedThompsonSampling(rng, sim, kws, random_cluster_of, available,
                                               m=m, s=s, s0=s0, g0=g0)
    if name == "egreedy":
        return EpsilonGreedy(rng, sim, kws, available, epsilon=epsilon)
    if name == "ucb":
        return UCB(rng, sim, kws, available, c=ucb_c)
    raise ValueError(f"unknown method {name}")


def plot_regret(experiment, methods, add_at=None):
    '''
        Plot mean cumulative regret per method, with a 95% confidence band.

        experiment: folder name in results/, e.g. "main" or "newkw"
        methods:    method names, e.g. ["ts", "global_ts", "cluster_ts"]
        add_at:     step where new keywords were added (draws a dashed line), or None
    '''
    fig, ax = plt.subplots(figsize=(8, 5))

    for name in methods:
        histories = np.load(f"results/{experiment}/{name}.npy")    # shape (seeds, T)
        cumulative = np.cumsum(histories, axis=1)

        mean = cumulative.mean(axis=0)
        ci = 1.96 * cumulative.std(axis=0) / np.sqrt(len(cumulative))

        ax.plot(mean, label=name)
        ax.fill_between(range(len(mean)), mean - ci, mean + ci, alpha=0.2)

    if add_at is not None:
        ax.axvline(add_at, ls="--", c="grey", label="keywords added")

    ax.set_xlabel("Impressions")
    ax.set_ylabel("Cumulative regret")
    ax.set_title(f"Cumulative regret ({experiment})")
    ax.legend()

    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/regret_{experiment}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def summarize(experiment, methods, add_at=None):
    '''
        Print and save mean ± std of total regret and clicks per method.
        For the new-keyword experiment, also split regret before / after add_at.
        Saved to results/<experiment>/summary.csv
    '''

    # Headers for summary nothing more.
    header = ["method", "regret_mean", "regret_std", "clicks_mean", "clicks_std"]
    if add_at is not None:
        header += ["regret_before_add", "regret_after_add"]


    # This here performs all calculation needed to summarize the models found.
    rows = []
    print(f"\n===== {experiment} summary =====")
    for name in methods:
        histories = np.load(f"results/{experiment}/{name}.npy") 
        clicks = np.load(f"results/{experiment}/{name}_clicks.npy")
        regret = histories.sum(axis=1)

        row = [name, regret.mean(), regret.std(), clicks.mean(), clicks.std()]

        # Cursed, digusting line of code. It just rounds number for one row of summary. 
        line = (f"{name:10s} regret {regret.mean():8.1f} ± {regret.std():6.1f}   "
                f"clicks {clicks.mean():7.1f} ± {clicks.std():6.1f}")

        if add_at is not None:
            before = histories[:, :add_at].sum(axis=1).mean()
            after = histories[:, add_at:].sum(axis=1).mean()
            row += [before, after]
            line += f"   before {before:7.1f}   after {after:7.1f}"

        rows.append(row)
        print(line)

    with open(f"results/{experiment}/summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():

    # ===== the quintessential DATA AND CLUSTERING parameters =====
    DATA_PATH = "./synthetic_search_queries.csv"
    MIN_IMPRESSIONS = 1000        # keywords below this are dropped (noisy CTR)
    MAX_CTR = 0.10                # keywords above this are dropped (likely branded searches)
    RUN_SCORING = True            # True: regenerate the silhouette score plot (slow, ~68 k-means fits)
    PLOT_CLUSTERS = True          # True: regenerate the cluster plots
    K_VALUES = [10, 30, 50, 60]   # k values to cluster with
    K = 30                        # k used by cluster_ts, must be in K_VALUES

    # ===== the bizarre EXPERIMENT parameters =====
    T = 50_000                    # impressions per run
    SEEDS = range(100, 110)       # reporting seeds (tuning used range(3))
    METHODS = ["ts", "global_ts", "cluster_ts", "random_ts", "egreedy", "ucb"]
    RUN_MAIN = True               # all keywords available from the start
    RUN_NEWKW = True              # hold back keywords and add them mid-run
    RANDOM_CLUSTER_SEED = 0       # fixed shuffle for the random_ts ablation

    # ===== the fantastical NEW-KEYWORD EXPERIMENT parameters =====
    HOLDOUT_FRAC = 0.15           # fraction of keywords held back
    ADD_AT = T // 2               # step at which held-back keywords are added
    HOLDOUT_SEED = 0              # fixed, so every method holds back the same keywords

    # ===== the wonderful exciting TUNING parameters =====
    M = 500                       # cluster/global TS: prior strength (pretend impressions per keyword)
    S = 300                       # cluster/global TS: pulls before a cluster's own average counts
    S0 = 100                      # cluster/global TS: pulls before the global average counts
    G0 = 0.003                    # cluster/global TS: starting CTR guess (0.3%)
    EPSILON = 0.05                # epsilon-greedy: exploration probability
    UCB_C = 0.01                  # UCB: exploration bonus scale

    keywords = Keywords(DATA_PATH, min_impr=MIN_IMPRESSIONS, max_ctr=MAX_CTR)
    keywordKmeans = KeywordKmeans(keywords.emb_kws)

    if RUN_SCORING:
        scoring(keywordKmeans, PLOTTING=True)

    # clusters[k] = cluster label per keyword, for each test k.
    # All keywords are clustered up front (text only), so held-back keywords
    # already have a cluster when they are added.
    clusters = clustering_kmeans(keywordKmeans, keywords.ctrs, K_VALUES, PLOTTING=PLOT_CLUSTERS)

    # each arm is a (keyword_text, match_type, ad_group_id) tuple
    kws = [tuple(row) for row in keywords.kw_pairs]
    assert len(set(kws)) == len(kws) == len(keywords.ctrs), "duplicate keywords"
    
    ctrs_dict = dict(zip(kws, keywords.ctrs))

    cluster_of = dict(zip(kws, clusters[K]))
    one_cluster = {kw: 0 for kw in kws}
    shuffled = np.random.default_rng(RANDOM_CLUSTER_SEED).permutation(clusters[K])
    random_cluster_of = dict(zip(kws, shuffled))

    # Determine which experiements should be run.
    experiments = []
    if RUN_MAIN:
        experiments.append(("main", False))
    if RUN_NEWKW:
        experiments.append(("newkw", True))

    for experiment, add_keywords in experiments:

        # If we add keywords during process call split_keywords to gain held_back keywords
        if add_keywords:
            available, held_back = split_keywords(kws, HOLDOUT_FRAC, HOLDOUT_SEED)
            print(f"\n[{experiment}] {len(kws)} arms: {len(available)} at start, "
                  f"{len(held_back)} added at step {ADD_AT}")
        else:
            available, held_back = kws, []
            print(f"\n[{experiment}] {len(kws)} arms, all available from the start")

        os.makedirs(f"results/{experiment}", exist_ok=True)

        # save the settings that produced these results
        config = dict(T=T, seeds=list(SEEDS), methods=METHODS, K=K,
                      min_impressions=MIN_IMPRESSIONS, max_ctr=MAX_CTR, n_arms=len(kws),
                      add_keywords=add_keywords, holdout_frac=HOLDOUT_FRAC, add_at=ADD_AT,
                      holdout_seed=HOLDOUT_SEED, random_cluster_seed=RANDOM_CLUSTER_SEED,
                      M=M, S=S, S0=S0, G0=G0, epsilon=EPSILON, ucb_c=UCB_C)
        
        # a ludicrious amount of parameters being recorded
        with open(f"results/{experiment}/config.json", "w") as f:
            json.dump(config, f, indent=2)

        for name in METHODS:
            
            # one regret history per seed
            histories = []                       
            
            # total clicks per seed
            clicks = []                          

            for seed in SEEDS:

                # We record the runtime of a seed for sanity
                start = time.time()

                # separate random streams for the simulator and the bandit, so the
                # coin flips are independent of the bandit's own random draws
                sim = ClickSim(ctrs_dict, np.random.default_rng([seed, 0]), available)

                # FEED ALL neccessary parameters and return the neccessary bandit class
                bandit = make_bandit(name, np.random.default_rng([seed, 1]), sim, kws, available,
                                     cluster_of, one_cluster, random_cluster_of,
                                     M, S, S0, G0, EPSILON, UCB_C)

                # The amount of impressions (T), perform bandit operations
                for t in range(T):
                    if add_keywords and t == ADD_AT:
                        bandit.add_keywords(held_back)
                    bandit.step()

                # Save regret and clicks for later analysis
                histories.append(bandit.regret_history)
                clicks.append(bandit.total_clicks)

                # Log that the seed has finished
                print(f"{name:10s} seed {seed}: clicks={bandit.total_clicks}  " f"regret={bandit.total_regret:.1f}  ({time.time() - start:.1f}s)")

            # after all seeds for this method
            # We save regret history and click as numpy in order to plot them later for analysis.
            np.save(f"results/{experiment}/{name}.npy", np.array(histories))
            np.save(f"results/{experiment}/{name}_clicks.npy", np.array(clicks))

        add_at = ADD_AT if add_keywords else None
        plot_regret(experiment, METHODS, add_at=add_at)
        summarize(experiment, METHODS, add_at=add_at)

    return

if __name__ == '__main__':
    main()