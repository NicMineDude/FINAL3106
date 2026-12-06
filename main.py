from Keywords import Keywords
from KeywordKmeans import KeywordKmeans
from click_simulator import ClickSim
from BanditAlgorithms import ThompsonSampling, EpsilonGreedy, UCB
import numpy as np

def main():

    keywords = Keywords("./data/search_queries/query-2026-11-09.csv")

    #It works halleluleah
    # print(keywords.kw_pairs, keywords.emb_kws)

    keywordKmeans = KeywordKmeans(keywords.emb_kws)
    k = keywordKmeans.silhouette_scoring()

    print(f"| The Best k value from silouette score is {k} |")

    clusters = keywordKmeans.kmeans(k)

    # some cool plotting
    keywordKmeans.plotKmeans(clusters, k, keywords.ctrs) 


    T = 1000
    kws = [tuple(row) for row in keywords.kw_pairs]
    ctrs_dict = dict(zip(kws, keywords.ctrs))


    for seed in range(50):
        sim = ClickSim(ctrs_dict, np.random.default_rng(seed))
        bandit = ThompsonSampling(np.random.default_rng(seed), sim, kws)
        for t in range(T):
            print(bandit.select())
            bandit.step()


        # save bandit.regret_history here


    # pulls  = {(kw, mt): 0 for kw, mt in keywords.kw_pairs}
    # clicks = {(kw, mt): 0 for kw, mt in keywords.kw_pairs}
    # available_kws = keywords.kw_pairs
    # rng = np.random.default_rng(101338195)
    # click_sim = ClickSim(ctrs, rng)
    
    # ucb = UCB(rng, click_sim)
    # e_greedy = EpsilonGreedy(rng, click_sim)
    # thompson_sampling = ThompsonSampling(rng, click_sim)

    # IMPRESSIONS = 100000

    # algos = [thompson_sampling, e_greedy, ucb]
    
    # for i in range(IMPRESSIONS):
    #     for inst in algos:
    #         k  = inst.select(clicks, pulls, available_kws)

    # available_ids = [k for k, v in pulls.items() if v > 0] | For later updates

    # This is good to make sure both list are the same before we continue.
    # assert len(pulls) == len(keywords.ctrs)

    return


if __name__ == '__main__':
    main()
