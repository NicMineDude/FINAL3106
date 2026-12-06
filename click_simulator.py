import random as r
import pandas as pd

class ClickSim:
    def __init__(self, ctrs, rng):
        # true CTR per keyword, from the CSV
        self.ctrs = ctrs
        self.rng = rng
        self.best = max(ctrs.values())

    def pull(self, k):
        click = self.rng.random() < self.ctrs[k]
        regret = self.best - self.ctrs[k]
        return int(click), regret
