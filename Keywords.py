import pandas as pd
from sentence_transformers import SentenceTransformer

'''
class Keywords
    - filepath: Holds data filepath
    - kw_pairs: dataframe of keywords & match type pairs
    - emb_kws: numpy array of embedded keywords

    _process_data: [Private method]
        - returns input_data: a dataframe, keyword_text, match_type all lowercase.
        - returns ctrs: a dataframe column of just ctrs

    _embed_keywords: [Private method]
        - returns emb_kws: a Series of sentence enbedded string using SentenceTransfomer
'''

class Keywords():

    def __init__(self, filepath):
        self.filepath = filepath
        self.kw_pairs, self.ctrs = self._process_data()
        self.emb_kws = self._embed_keywords()

    def _process_data(self, nrows=None, min_impr=1000):
        df = pd.read_csv(self.filepath, nrows=nrows)
        df["keyword_text"] = df["keyword_text"].str.lower().str.strip()

        kw = (df.groupby(["ad_group_id", "keyword_text", "match_type"], as_index=False)
                [["impressions", "clicks"]].sum())
        kw = kw[kw.impressions >= min_impr].reset_index(drop=True)
        kw["ctr"] = kw.clicks / kw.impressions

        return kw[["keyword_text", "match_type"]].to_numpy(), kw["ctr"].to_numpy()

    # Embeds the keywords processed in __init__
    def _embed_keywords(self):
        model = SentenceTransformer("all-MiniLM-L6-v2")
        # one 384-dim vector per keyword
        emb_kws = model.encode(self.kw_pairs[:, 0], normalize_embeddings=True)  
        return emb_kws