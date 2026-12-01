"""RKL-3X: knowledge-generated NONLINEAR constructs (R013 extension R13-X). CORE module.

The LTI / selective state grammar is linear in its inputs given the gate. Two generic combinators let formed knowledge
create structure OUTSIDE that span (both are HUMAN_SPECIFIED_PRIOR combinators; what they combine and where they are used
is CORE_GENERATED):
  * EVENT concepts (continuous -> discrete): a gate e_t = 1[ z_t > c ] where z is a column the Core can already compute
    (a schema word applied to a source, or a raw channel) and c a quantile (0.5 / 0.75 / 0.9) of z on the training data,
    stored as a constant. Event gates enter the selective-state proposals as a fourth gate group ('evt'), so formed
    knowledge -> event -> gate -> state.
  * PRODUCTS (bilinear interaction): z = a * b of two available columns (schema words on sources, raw channels, and the
    structures already admitted for other targets in this life). Pairs are screened by |corr| with the current residual,
    the best four are scored by the same time-ordered sequential code; description = choice of the pair among all pairs
    + the schema description of the words used.
The span therefore depends on knowledge here (path iii of the learning-ability equation): fresh learners get raw channels
and their own within-life structures, knowledge learners additionally get schema words. This is reported as a span effect."""
import numpy as np
from rkl2.core2 import Ev, key, lfilter
from . import kse3 as KS
from .core3 import RKL3, Config3
from .algebra import word_ba, word_level, stable

QS = (0.5, 0.75, 0.9)


class EvX(Ev):
    def full(self, e):
        if e[0] == "evt":
            k = key(e)
            v = self.cache.get(k)
            if v is None:
                z = self.full(e[1]); v = (z > e[2]).astype(float); self.cache[k] = v
            return v
        return super().full(e)


class Config3X(Config3):
    def __init__(self, **kw):
        self.events = True; self.products = True; self.x_words = 4; self.x_top = 4
        super().__init__(**kw)


class RKL3X(RKL3):
    def _word_cols(self, ev):
        """(expr, description) of columns the Core can compute: raw channels and schema words (len <= 2) on channels."""
        out = [(("ch", i), np.log(ev.d)) for i in range(ev.d)]
        if self.cfg.algebra and self.K.c:
            sch = self.schema()
            for units, lp in [(u, lp) for u, lp in sch.top(40) if sum(m for _, _, m in u) <= 2][:self.cfg.x_words]:
                fs = sch.factors(units)
                if not all(stable(g) for g in fs):
                    continue
                b, a = word_ba(fs); mid = self.lib.add_lti(b, a, level=word_level(fs), status="xword")
                M = self.lib.mods[mid]
                if M.get("status") == "xword":
                    M["word"] = [tuple(u) for u in units]; M["concept_parents"] = sorted({u[0] for u in units})
                for i in range(ev.d):
                    out.append((("lti", mid, ("ch", i)), -lp + np.log(ev.d)))
        return out

    def gates(self, ev, stage=None):
        G, cost, nk = super().gates(ev, stage)
        if not self.cfg.events:
            return G, cost, nk
        evt = []
        for e, dsc in self._word_cols(ev):
            z = ev.full(e)
            if z.std() < 1e-9:
                continue
            for q in QS:
                c = float(np.quantile(z, q)); evt.append((("evt", e, round(c, 6)), dsc))
        if evt:
            for g, dsc in evt:
                cost[key(g)] = dsc + np.log(len(QS)) + np.log(4)            # 4 gate groups
                self._gate_group[key(g)] = "evt"
            G = G + [g for g, _ in evt]
        return G, cost, nk

    def _extra_cands(self, ev, j, D, y, sse_base):
        if not self.cfg.products:
            return []
        cols = self._word_cols(ev)
        for jj, fs in self.S.items():                                       # structures formed for other targets in this life
            if jj != j:
                for e in fs:
                    if e[0] in ("lti", "sel"):
                        cols.append((e, np.log(ev.d) + 2.0))
        X = np.stack([ev.col(e) for e, _ in cols], 1); ok = X.std(0) > 1e-9; cols = [c for c, o in zip(cols, ok) if o]; X = X[:, ok]
        if len(cols) < 2:
            return []
        beta = np.linalg.lstsq(D, y, rcond=None)[0]; r = y - D @ beta; r = (r - r.mean()) / (r.std() + 1e-12)
        iu = np.triu_indices(len(cols)); P = X[:, iu[0]] * X[:, iu[1]]; P = (P - P.mean(0)) / (P.std(0) + 1e-12)
        sc = np.abs(r @ P) / len(r); order = np.argsort(-sc)[:self.cfg.x_top]; npairs = len(iu[0]); out = []
        for o in order:
            a_, b_ = iu[0][o], iu[1][o]; e = ("prod", cols[a_][0], cols[b_][0]); col = ev.col(e)
            if col.std() < 1e-12:
                continue
            sse = KS.ols_fwd_sse(np.c_[D, col], y, self.bidx); self.n_cand += 1
            g = KS.code_gain(sse_base, sse, self.Nv); desc = np.log(npairs) + cols[a_][1] + cols[b_][1] - 2 * np.log(ev.d) + np.log(2)
            out.append(dict(kind="prod", construct=True, expr=e, src=cols[a_][0], gain=g, desc=desc, net=g - desc, score=g - desc, D=D, sse_base=sse_base,
                            thr=0.0, replace=None, parents=[]))
        return out

    def _admit_construct(self, ev, best, j, born, store):
        e = best["expr"]
        for k in _mods(e):
            M = self.lib.mods[k]
            if M.get("status") == "xword" and store:
                M["status"] = "admitted"; M["how"] = "xword"; M["born"] = born
            for c, rid, _ in M.get("word", []) or []:
                if c in self.K.c and rid in self.K.c[c]["revs"]:
                    self.K.confirm(c, rid, born, target=j)
        return self._finish_admit(ev, best, j, born, e, store)

    def _admit(self, ev, best, j, born, H, hinfo, D, y, store=True, pen=None):
        e0 = super()._admit(ev, best, j, born, H, hinfo, D, y, store, pen)
        if e0[0] in ("sel", "lats") and len(e0) > 3 and e0[3][0] == "evt":                    # an event gate built from a schema word
            for k in _mods(e0[3]):
                M = self.lib.mods[k]
                if M.get("status") == "xword":
                    M["status"] = "admitted" if store else "working"; M["how"] = "xword"; M["born"] = born
                for c, rid, _ in M.get("word", []) or []:
                    if c in self.K.c and rid in self.K.c[c]["revs"]:
                        self.K.confirm(c, rid, born, target=j)
        return e0

    def _purge_candidates(self):
        super()._purge_candidates()

    def predict_nmse(self, O, A, Ot, At, targets=None):
        ev = EvX(O, A, self.m, self.lib, use_fwd=False); et = EvX(Ot, At, self.m, self.lib, use_fwd=False)
        out = {}
        for j in (targets if targets is not None else range(self.d)):
            fs = self.S.get(j, [])
            D = np.stack([np.ones(ev.n()), ev.col(("ch", j))] + [ev.col(e) for e in fs], 1)
            Dt = np.stack([np.ones(et.n()), et.col(("ch", j))] + [et.col(e) for e in fs], 1)
            yy = ev.Y[:, :, j].reshape(-1); yt = et.Y[:, :, j].reshape(-1)
            beta = np.linalg.solve(KS._ridge(D.T @ D, 1e-8), D.T @ yy)
            out[j] = float(((Dt @ beta - yt) ** 2).mean() / yt.var())
        return out

    def columns(self, O, A, j):
        ev = EvX(O, A, self.m, self.lib, use_fwd=False)
        return {repr(e): ev.full(e) for e in self.S.get(j, [])}


def _mods(e):
    out = []
    if isinstance(e, tuple):
        if e and e[0] in ("lti", "sel", "lats") and isinstance(e[1], str):
            out.append(e[1])
        for x in e[1:]:
            if isinstance(x, tuple):
                out += _mods(x)
    return out
