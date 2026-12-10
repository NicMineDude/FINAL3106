import pandas as pd
from sentence_transformers import SentenceTransformer

'''

class Keywords
    - filepath: Holds data filepath
    - kw_pairs: numpy array of (keyword_text, match_type, ad_group_id) rows, one per arm
    - emb_kws: numpy array of embedded keywords

    _process_data: [Private method]
        - sums search-query rows into one row per (ad_group_id, keyword_text, match_type),
          drops rows below min_impr impressions or above max_ctr CTR
        - returns kw_pairs: numpy array of (keyword_text, match_type, ad_group_id), keyword lowercase
        - returns ctrs: numpy array of CTRs, same order as kw_pairs

    _embed_keywords: [Private method]
        - returns emb_kws: numpy array of sentence embeddings (one 384-dim vector per arm)
          using SentenceTransformer
'''

class Keywords():

    def __init__(self, filepath, min_impr=1000, max_ctr=0.10):
        self.filepath = filepath
        self.kw_pairs, self.ctrs = self._process_data(min_impr=min_impr, max_ctr=max_ctr)
        self.emb_kws = self._embed_keywords()

    def _process_data(self, nrows=None, min_impr=1000, max_ctr=0.10):
        '''processes the dataset csv'''

        df = pd.read_csv(self.filepath, nrows=nrows)
        df["keyword_text"] = df["keyword_text"].str.lower().str.strip()

        kw = (df.groupby(["ad_group_id", "keyword_text", "match_type"], as_index=False)
                [["impressions", "clicks"]].sum())
        kw = kw[kw.impressions >= min_impr].reset_index(drop=True)
        kw["ctr"] = kw.clicks / kw.impressions

        # drop extreme-CTR keywords (likely branded / navigational searches)
        n_before = len(kw)
        kw = kw[kw.ctr <= max_ctr].reset_index(drop=True)
        print(f"Removed {n_before - len(kw)} keywords with CTR > {max_ctr:.0%}")

        return kw[["keyword_text", "match_type", "ad_group_id"]].to_numpy(), kw["ctr"].to_numpy()

    def _embed_keywords(self):
        '''Embeds the keywords processed in __init__'''
        model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # one 384-dim vector per keyword
        emb_kws = model.encode(self.kw_pairs[:, 0], normalize_embeddings=True)  
        return emb_kws