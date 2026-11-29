"""Knowledge ledger (ASTRA NSKE 3-state x OMEGA O-3 lifecycle), shared by every kind of Core knowledge.

States
  SHADOW     created; fewer than n_min post-birth units of evidence (evidence shortage, not rejection)
  DEFER      evidence exists but the relative-credit interval contains the practical margin (undecided)
  LIVE       functional use approved: credit interval lower bound > delta on post-birth data
  CERTIFIED  LIVE and confirmed again on a later, disjoint evidence batch
  RETIRED    credit interval upper bound < 0 (counterexample / harmful)   -> reason 'HARMFUL'
             or n >= n_max with upper bound < delta (proven negligible)   -> reason 'NO_EFFECT'
  REVISED    scope modified (item kept, applicability narrowed/widened); a revision record is appended
Credit is RELATIVE (paired, same outcomes: with vs without the item, NSKE d'), never a claim of absolute
validity or truth of the item. Every decision is logged with the evidence it used.
Provenance: EXTERNAL_RESEARCH_AGENT."""
import numpy as np
from scipy import stats as sst

SHADOW, DEFER, LIVE, CERTIFIED, RETIRED = "SHADOW", "DEFER", "LIVE", "CERTIFIED", "RETIRED"


class Item:
    _n = 0

    def __init__(self, kind, sig, payload, born, provenance="CORE_GENERATED", meta=None):
        Item._n += 1
        self.id = f"{kind}:{Item._n}"; self.kind, self.sig, self.payload, self.born = kind, sig, payload, born
        self.provenance = provenance; self.state = SHADOW; self.reason = None
        self.evals = []; self.meta = meta or {}; self.scope = None; self.live_since = None

    def to_json(self):
        return dict(id=self.id, kind=self.kind, sig=self.sig, born=self.born, provenance=self.provenance,
                    state=self.state, reason=self.reason, evals=self.evals, meta=self.meta, scope=self.scope,
                    live_since=self.live_since)


def credit_summary(d, alpha=0.05):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return dict(n=0)
    m = float(d.mean())
    if n < 2:
        return dict(n=n, mean=m, lo=-np.inf, hi=np.inf)
    s = float(d.std(ddof=1)); t = sst.t.ppf(1 - alpha / 2, n - 1)
    return dict(n=n, mean=m, lo=m - t * s / np.sqrt(n), hi=m + t * s / np.sqrt(n))


class Ledger:
    def __init__(self, n_min=3, n_max=16, delta=0.01):
        self.items = []; self.log = []; self.n_min, self.n_max, self.delta = n_min, n_max, delta

    def add(self, item, now):
        self.items.append(item)
        self.log.append(dict(ev="BIRTH", id=item.id, sig=item.sig, kind=item.kind, t=now, provenance=item.provenance))
        return item

    def by_state(self, *states, kind=None):
        return [i for i in self.items if i.state in states and (kind is None or i.kind == kind)]

    def judge(self, item, d, now, batch_tag=None):
        """d: per-unit relative credits log(err_without / err_with) on post-birth evidence."""
        cs = credit_summary(d)
        cs.update(t=now, batch=batch_tag)
        item.evals.append(cs)
        old = item.state
        n = cs["n"]
        if item.state in (RETIRED,):
            return item.state
        if n < self.n_min:
            new = SHADOW if old == SHADOW else old
        elif cs["hi"] < 0:
            new = RETIRED; item.reason = "HARMFUL"
        elif cs["lo"] > self.delta:
            if old == LIVE and batch_tag is not None and item.meta.get("live_batch") not in (None, batch_tag):
                new = CERTIFIED
            else:
                new = LIVE if old != CERTIFIED else CERTIFIED
                item.meta.setdefault("live_batch", batch_tag)
        elif n >= self.n_max and cs["hi"] < self.delta:
            new = RETIRED; item.reason = "NO_EFFECT"
        else:
            new = DEFER if old in (SHADOW, DEFER) else old
            if old in (LIVE, CERTIFIED) and cs["mean"] < 0:
                new = DEFER; item.reason = "LOST_SUPPORT"
        if new in (LIVE, CERTIFIED) and item.live_since is None:
            item.live_since = now
        item.state = new
        if new != old:
            self.log.append(dict(ev="STATE", id=item.id, sig=item.sig, frm=old, to=new, t=now, credit=cs, reason=item.reason))
        return new

    def to_json(self):
        return dict(items=[i.to_json() for i in self.items], log=self.log,
                    rules=dict(n_min=self.n_min, n_max=self.n_max, delta=self.delta))
