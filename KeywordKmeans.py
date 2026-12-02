import os
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")          # must come before importing pyplot
import matplotlib.pyplot as plt

'''

class KeywordKmeans:

    Purpose: To perform K-means clustering on input embedded sentence data
    and also plot this clustering at the end.

    THIS WILL NEED TO SUPPORT ADDED KEYWORDS LATER
'''

class KeywordKmeans():

    def __init__(self, emb_keywords):
        self.emb_keywords = emb_keywords
        
    # returns best k according to silouette scoring
    def silhouette_scoring(self):
        scores = {}
        for k in range(2, 70):
            km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(self.emb_keywords)
            scores[k] = silhouette_score(self.emb_keywords, km.labels_)
        return max(scores, key=scores.get)

    def kmeans(self, k):
        return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(self.emb_keywords)

   # Plots the kmeans data
    def plotKmeans(self, clusters, k, ctrs):

        xy = PCA(n_components=2, random_state=0).fit_transform(self.emb_keywords)

        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))

        a.scatter(xy[:, 0], xy[:, 1], c=clusters, cmap="tab20", s=10)
        a.set_title(f"Keyword clusters (k={k})")

        sc = b.scatter(xy[:, 0], xy[:, 1], c=ctrs, cmap="viridis", s=10)
        b.set_title("Keywords coloured by CTR")
        fig.colorbar(sc, ax=b, label="CTR")

        for ax in (a, b):
            ax.set_xticks([]); ax.set_yticks([])

        plt.tight_layout()
        os.makedirs("figures", exist_ok=True)
        plt.savefig("figures/clusters.png", dpi=150, bbox_inches="tight")
        plt.close(fig)