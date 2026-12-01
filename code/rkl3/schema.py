"""RKL-3 generative schema (R013). CORE module.

Knowledge about knowledge: the Core treats its own stored words (operators expressed in concepts) as data and forms a
generative model of operators,
    P(word) = P_len(l) * Multinomial(m; l, pi) * prod_c rho_c(rev),
    pi_c  proportional to (forgetful use_c + alpha)                 (which concepts compose operators in this world)
    P_len Dirichlet posterior over the unit length of stored words  (how deep compositions are)
    rho_c distribution over the live revisions of concept c: active / hold in proportion to their correctness
          (1 + conf) / (2 + conf + cex), historical revisions at a reduced weight (kept alive for recovery).
The schema assigns mass to words that were NEVER stored (new combinations of known concepts) before the task's data is
seen; it supplies (i) the knowledge directions of the KSE prior and their inclusion odds, (ii) the description length
-log P(word) of structural candidates, (iii) the known part of abductive candidates. With learned=False the schema is flat
(uniform pi and P_len): same words, no learned mass (ablation). Provenance: the form of the generator (multiset of units,
length prior) is EXTERNAL_RESEARCH_AGENT design; its parameters (pi, P_len, rho) are CORE_GENERATED from the library."""
import itertools
import numpy as np
from scipy.special import gammaln
from .algebra import word_impulse


class Schema:
    def __init__(self, K, words, learned=True, alpha=0.5, max_len=4, hist_w=0.3, L=48):
        self.K, self.learned, self.max_len, self.L = K, learned, max_len, L
        self.cids = [cid for cid, C in K.c.items() if K.live_revs(cid)]
        use = np.array([K.c[c]["use"] for c in self.cids], float)
        w = (use + alpha) if learned else np.ones(len(self.cids))
        self.pi = dict(zip(self.cids, w / w.sum())) if len(self.cids) else {}
        cnt = np.ones(max_len)
        if learned:
            for units in words:
                l_ = sum(m for _, _, m in units)
                if 1 <= l_ <= max_len:
                    cnt[l_ - 1] += 1.0
        self.plen = cnt / cnt.sum()
        self.rho = {}
        for c in self.cids:
            rs = []
            for r in K.live_revs(c):
                q = K.correctness(c, r["rid"]) * (hist_w if r["status"] == "historical" else 1.0)
                rs.append((r["rid"], q))
            z = sum(q for _, q in rs); self.rho[c] = [(rid, q / z) for rid, q in rs]
        self._top = None

    def enumerate(self):
        if self._top is not None:
            return self._top
        out = []
        for l_ in range(1, self.max_len + 1):
            for combo in itertools.combinations_with_replacement(self.cids, l_):
                cnt = {}
                for c in combo:
                    cnt[c] = cnt.get(c, 0) + 1
                lp = np.log(self.plen[l_ - 1]) + gammaln(l_ + 1) - sum(gammaln(m + 1) for m in cnt.values()) + sum(m * np.log(self.pi[c]) for c, m in cnt.items())
                keys = sorted(cnt)
                for revs in itertools.product(*[self.rho[c] for c in keys]):
                    units = tuple((c, rid, cnt[c]) for c, (rid, _) in zip(keys, revs))
                    out.append((units, float(lp + sum(np.log(q) for _, q in revs))))
        out.sort(key=lambda t: -t[1]); self._top = out
        return out

    def logp(self, units):
        if not units:
            return 0.0
        for u, lp in self.enumerate():
            if u == units:
                return lp
        return None

    def top(self, k):
        return self.enumerate()[:k]

    def factors(self, units):
        fs = []
        for c, rid, m in units:
            fs += self.K.factor(c, rid) * m
        return fs

    def impulse(self, units):
        return word_impulse(self.factors(units), self.L)
