import pandas as pd
from sentence_transformers import SentenceTransformer

'''
class Keywords
    - filepath: Holds data filepath
    - kw_pairs: dataframe of keywords & match type pairs
    - emb_kws: Series of embedded keywords

    _process_data: [Private method]
        - returns input_data: a dataframe, keyword_text, match_type all lowercase.
        - returns ctrs: a dataframe column of just ctrs

    _embed_keywords: [Private method]
        - returns emb_kws: a Series of sentence enbedded string using SentenceTransfomer
'''

class Keywords():

    def __init__(self, filepath):
        self.filepath = filepath
        self.kw_pairs, self.ctrs = _process_data()
        self.emb_kws = _embed_keywords()

    def _process_data(self, nrows=None):
        
        raw_df = pd.read_csv(self.filepath, nrows=nrows)
        
        # get ride of keywords with a insignificant number of impressions.
        filtered_df = raw_df[raw_df.impressions > 1000]

        #filter raw dataframe to get needed data for the entire project process.
        filtered_df = filtered_df[["keyword_text", "match_type", "impressions", "clicks", 
                "click_thru_rate", "query", "id", "ad_group_id", 
                "campaign_id", "marketplace", "campaign_name"]]

        # Get keyword and match type pairs, lowercase keywords (match types are already lowercase)
        input_data = filtered_df[["keyword_text", "match_type"]]
        input_data["keyword_text"] = input_data["keyword_text"].str.lower()

        ctrs = filtered_df["click_thru_rate"]

        return input_data, ctrs

    # Embeds the keywords processed in __init__, you have to call it manually mainly for readability.
    def _embed_keywords(self):
        model = SentenceTransformer("all-MiniLM-L6-v2")
        # one 384-dim vector per keyword
        emb_kws = model.encode(self.kw_pairs["keyword_text"], normalize_embeddings=True)  
        return emb_kws