import numpy as np
import math


class BanditAlgorithms:

    def __init__(self, rng, click_sim, kws, available_kws=None):
        '''
            kws: list of (keyword, match_type) tuples, all arms
            available_kws: arms usable at the start (defaults to all of them)
        '''
        self.rng = rng
        self.click_sim = click_sim

        self.clicks = {kw: 0 for kw in kws}
        self.pulls = {kw: 0 for kw in kws}
        self.available_kws = list(kws) if available_kws is None else list(available_kws)

        self.total_clicks = 0
        self.total_regret = 0
        self.regret_history = []

    def select(self):
        '''Pick a keyword from self.available_kws. Implemented by each subclass.'''
        raise NotImplementedError

    def step(self):
        '''One impression: choose, pull from the sim, record, update counts.'''
        chosen = self.select()

        click, regret = self.click_sim.pull(chosen)
        self.total_clicks += click
        self.total_regret += regret
        self.regret_history.append(regret)

        self.clicks[chosen] += click
        self.pulls[chosen] += 1

        return chosen

    def add_keywords(self, new_kws):
        '''New-keyword experiment: make held-back keywords available mid-run.'''
        self.available_kws.extend(new_kws)
        self.click_sim.add_keywords(new_kws)


class ThompsonSampling(BanditAlgorithms):

    def __init__(self, rng, click_sim, kws, available_kws=None, a0=1, b0=1):
        super().__init__(rng, click_sim, kws, available_kws)
        self.a0 = a0
        self.b0 = b0

    def select(self):
        draws = {kw: 0 for kw in self.available_kws}

        for kw in self.available_kws:
            alpha = self.a0 + self.clicks[kw]
            beta = self.b0 + self.pulls[kw] - self.clicks[kw]
            draws[kw] = self.rng.beta(alpha, beta)

        return max(draws, key=draws.get)


class EpsilonGreedy(BanditAlgorithms):

    def __init__(self, rng, click_sim, kws, available_kws=None, epsilon=0.1):
        super().__init__(rng, click_sim, kws, available_kws)
        self.epsilon = epsilon

    def select(self):
        '''
            epsilon-greedy: with probability epsilon, pick a random keyword (explore).
            Otherwise pick the one with the highest observed CTR so far (exploit).
            it explores blindly, even on keywords it already knows are bad.

            may need decaying epsilon if fixed epsilon looks like buns

            return k: the keyword we choose
        '''
        # explore: random available keyword
        if self.rng.random() < self.epsilon:
            return self.available_kws[self.rng.integers(len(self.available_kws))]

        # exploit: highest observed CTR, max(pulls, 1) avoids /0
        est = {kw: self.clicks[kw] / max(self.pulls[kw], 1) for kw in self.available_kws}
        top = max(est.values())
        best = [kw for kw, v in est.items() if v == top]

        # random tie-break
        return best[self.rng.integers(len(best))]


class UCB(BanditAlgorithms):

    def __init__(self, rng, click_sim, kws, available_kws=None, c=1.0):
        super().__init__(rng, click_sim, kws, available_kws)
        self.c = c

    def select(self):
        # pull every untried keyword once first
        untried = [kw for kw in self.available_kws if self.pulls[kw] == 0]
        if untried:
            return untried[self.rng.integers(len(untried))]

        t = len(self.regret_history)
        scores = {
            kw: self.clicks[kw] / self.pulls[kw]
                + self.c * math.sqrt(2 * math.log(t) / self.pulls[kw])
            for kw in self.available_kws
        }
        top = max(scores.values())
        best = [kw for kw, v in scores.items() if v == top]

        # random tie break
        return best[self.rng.integers(len(best))]