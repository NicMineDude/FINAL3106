

class ClickSim:
    def __init__(self, ctrs, rng, available_kws=None):
        '''
            ctrs: dict mapping each keyword tuple -> its true CTR, from the CSV
            available_kws: keywords that exist at the start (defaults to all of them)
        '''
        self.ctrs = ctrs
        self.rng = rng
        self.available_kws = list(ctrs) if available_kws is None else list(available_kws)

        # best CTR among keywords that can currently be chosen
        self.best = max(self.ctrs[kw] for kw in self.available_kws)

    def add_keywords(self, new_kws):
        '''New-keyword experiment: held-back keywords become choosable.'''
        self.available_kws.extend(new_kws)
        self.best = max(self.ctrs[kw] for kw in self.available_kws)

    def pull(self, k):
        '''Click or no click'''
        click = self.rng.random() < self.ctrs[k]
        regret = self.best - self.ctrs[k]
        return int(click), regret