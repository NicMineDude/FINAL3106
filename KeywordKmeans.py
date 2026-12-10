import os
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

'''

class KeywordKmeans:

    Purpose: To perform K-means clustering on input embedded sentence data
    and also plot this clustering at the end.

'''

class KeywordKmeans():

    def __init__(self, available_emb_kws):
        self.available_emb_kws = available_emb_kws
        self.scores = {}
        
    # returns best k according to silouette scoring
    def silhouette_scoring(self):
        for k in range(2, 70):
            labels = self.kmeans(k)
            self.scores[k] = silhouette_score(self.available_emb_kws, labels)
        
        return max(self.scores, key=self.scores.get)

    def kmeans(self, k):
        return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(self.available_emb_kws)


    def plotScores(self):
        
        k_vals = self.scores.keys()
        scores = self.scores.values()

        fig, ax = plt.subplots()
        ax.plot(list(k_vals), list(scores))

        ax.set(xlabel='Number of clusters (k)', ylabel='Mean silhouette score',
            title='Silhouette score vs number of clusters')
        ax.grid()

        os.makedirs("figures", exist_ok=True)
        fig.savefig("figures/scores.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

   # Plots the kmeans data
    def plotKmeans(self, clusters, k, ctrs, filename):

        xy = PCA(n_components=2, random_state=0).fit_transform(self.available_emb_kws)

        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))

        a.scatter(xy[:, 0], xy[:, 1], c=clusters, cmap="tab20", s=10)
        a.set_title(f"Keyword clusters (k={k})")

        sc = b.scatter(xy[:, 0], xy[:, 1], c=ctrs, cmap="viridis", s=10, vmax=np.quantile(ctrs, 0.95))
        b.set_title("Keywords coloured by CTR")
        fig.colorbar(sc, ax=b, label="CTR")

        for ax in (a, b):
            ax.set_xticks([]); ax.set_yticks([])

        plt.tight_layout()
        os.makedirs("figures", exist_ok=True)
        plt.savefig(f"figures/{filename}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)