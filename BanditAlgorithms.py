import random as r

class BanditAlgorithms():

    def __init__(self, keywords, emb_keywords):
        self.rng = np.random.default_rng(101338195)


    def thompson_sampling(self):
        return

    def epsilon_greedy(self, visited, epsilon=0.1):
        '''
            epsilon-greedy: with probability epsilon, pick a random keyword (explore). 
            Otherwise pick the one with the highest observed CTR so far (exploit). 
            it explores blindly, even on keywords it already knows are bad.

            may need decaying epsilon if fixed epsilon looks like buns
        '''
        if self.rng.random() < epsilon:
            k = self.rng.choice(available_ids)
        else:
            # observed CTR, avoids /0
            est = clicks / np.maximum(pulls, 1)       
            best = np.flatnonzero(est == est.max())
            
            # exploit, random tie-break
            k = self.rng.choice(best)                 
    
    def ucb(self):
        return 