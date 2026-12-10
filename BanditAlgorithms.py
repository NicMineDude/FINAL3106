import numpy as np
import math

'''
Every class in this file inherits from BanditAlgorithms.

An easier way to follow through this code is to start on the 'step' method in BanditAlgorithms
Since all Bandits classes will step(), which will easily explain we they're doing.
'''

class BanditAlgorithms:

    def __init__(self, rng, click_sim, kws, available_kws=None):
        '''
            kws: list of (keyword, match_type, ad_group_id) tuples, all arms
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

        self.update(chosen, click)

        return chosen

    def update(self, kw, click):
        '''Record one pull of kw. Subclasses can extend this to track extra counts.'''
        self.clicks[kw] += click
        self.pulls[kw] += 1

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


class ClusterInformedThompsonSampling(BanditAlgorithms):

    def __init__(self, rng, click_sim, kws, cluster_of, available_kws=None,
                 m=500, s=300, s0=100, g0=0.003):
        '''
            cluster_of: dict mapping each keyword tuple -> its cluster id
            m:  prior strength, pretend impressions each keyword borrows from its cluster
            s:  pulls a cluster needs before its own average outweighs the global average
            s0: pulls before the global average outweighs the starting guess g0
            g0: starting CTR guess before any data (0.3%, typical Amazon Sponsored Products CTR)
        '''
        super().__init__(rng, click_sim, kws, available_kws)
        self.cluster_of = cluster_of
        self.m = m
        self.s = s
        self.s0 = s0
        self.g0 = g0

        # running totals per cluster, updated on every pull
        cluster_ids = set(cluster_of.values())
        self.c_clicks = {c: 0 for c in cluster_ids}
        self.c_pulls = {c: 0 for c in cluster_ids}

    def update(self, kw, click):
        super().update(kw, click)
        c = self.cluster_of[kw]
        self.c_clicks[c] += click
        self.c_pulls[c] += 1

    def select(self):
        '''
            Same as Thompson Sampling, but each keyword's prior is centred on its
            cluster's average CTR observed so far in the run:

                g_global = (total_clicks + s0 * g0) / (pulls_so_far + s0)
                g_c      = (cluster_clicks + s * g_global) / (cluster_pulls + s)
                a0 = m * g_c,  b0 = m * (1 - g_c)

            With few pulls, g_c is close to the global average.
            With many pulls, g_c is close to the cluster's own CTR.
            A keyword's own clicks are included in its cluster's totals.
        '''
        # global average, computed once per step
        pulls_so_far = len(self.regret_history)
        g_global = (self.total_clicks + self.s0 * self.g0) / (pulls_so_far + self.s0)

        # smoothed average for each cluster, computed once per step
        g_c = {
            c: (self.c_clicks[c] + self.s * g_global) / (self.c_pulls[c] + self.s)
            for c in self.c_pulls
        }

        draws = {}
        for kw in self.available_kws:
            prior = g_c[self.cluster_of[kw]]
            a0 = self.m * prior
            b0 = self.m * (1 - prior)

            alpha = a0 + self.clicks[kw]
            beta = b0 + self.pulls[kw] - self.clicks[kw]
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

            return k: the keyword we choose
        '''
        # explore, random available keyword
        if self.rng.random() < self.epsilon:
            return self.available_kws[self.rng.integers(len(self.available_kws))]

        # exploit, highest observed CTR, max(pulls, 1) avoids /0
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