from Keywords import Keywords
from KeywordKmeans import KeywordKmeans

def main():

    keywords = Keywords("./data/search_queries/query-2026-11-09.csv")

    #It works halleluleah
    print(keywords.kw_pairs, keywords.emb_kws)

    kw_k_means = KeywordKmeans(keywords.emb_kws)
    k = kw_k_means.silhouette_scoring()
    clusters = kw_k_means.kmeans(k)
    kw_k_means.plotKmeans(clusters, k, keywords.ctrs)

    pulls = []
    clicks = []
    available_ids = []
    labels = []

    return


if __name__ == '__main__':
    main()
