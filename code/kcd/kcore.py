"""TKnowledgeCore: the KnowledgeCore (R005) with tree coordinates, a pluggable hypothesis generator and lineage.

Grammar round: the generator proposes <= budget trees (kcd.trees.generate) -> the R005 FWL one-step residual screen
(unchanged) births up to top_k SHADOW items -> the R005 prequential ledger decides LIVE / CERTIFIED / RETIRED.
Lineage: each item stores the admitted trees it was built from (meta.parents), its depth and the generation number
gen = 1 + max(gen of parents) (0 for trees built from observations only). `lineage()` returns the formation graph.
Provenance: EXTERNAL_RESEARCH_AGENT (R007)."""
import numpy as np
from kcloom.knowledge import KnowledgeCore
from kcloom.ledger import Item, SHADOW, DEFER, LIVE, CERTIFIED, RETIRED
from kcloom.opstats import OperatorStats
from . import trees as T

T.install()


class TKnowledgeCore(KnowledgeCore):
    def __init__(self, d_o, m, seed, strategy="knowledge", budget=40, max_depth=3, parents="all", decoys=None, expire=True, **kw):
        kw.setdefault("families", ()); kw.setdefault("max_shadow", 15); kw.setdefault("top_k", 4)
        super().__init__(d_o, m, seed, **kw)
        self.lift = T.TreeLift()
        self.strategy, self.budget, self.max_depth, self.parents_mode, self.decoys = strategy, budget, max_depth, parents, decoys
        self.gen_of = {}; self.n_generated = 0; self.expire = expire; self.screened = set()

    def _live(self):
        return [c for c in self.lift.coords]

    def _residual(self):
        P, Y, A = self.psi_y_a(self.eps)
        st = OperatorStats(P.shape[1], self.d_o, self.m, prior_prec=self.rho); st.update(P, Y, A)
        R = Y - np.einsum("nd,ndq->nq", P, st.K_scaled(self.rho)[A])
        Xs, As = self._stack(self.eps); X = self.X(Xs); Tn = As.shape[1]

        def fn(exprs):
            V = T.TreeLift([T.tree_coord(e) for e in exprs]).episodes(X, As)
            return V[:, :Tn].reshape(-1, len(exprs))
        return fn, R, A

    def grammar_round(self, now=None):
        now = len(self.eps) if now is None else now
        if self.mu is None or len(self.eps) < 4:
            return []
        self.n_rounds += 1
        free = self._free_slots(now)
        if free <= 0:
            self.log.append(dict(ev="GRAMMAR_ROUND_SKIPPED", t=now, reason="SHADOW_CAPACITY"))
            return []
        existing = [i.sig for i in self.ledger.items if i.kind == "grammar"] + self.lift.sigs()
        resid = self._residual() if self.strategy.endswith("_resid") else None
        cands = T.generate(self.strategy, self.d_o, self._live(), self.budget, self.rng, self.max_depth, existing, resid,
                           self.parents_mode, self.decoys, self.screened)
        if not cands:
            return []
        C = [T.tree_coord(e, now, par) for e, par in cands]
        self.n_screen += len(C); self.n_generated += len(C)
        tr = self.eps[: max(2, int(0.75 * len(self.eps)))]
        Xs, As = self._stack(self.eps); X = self.X(Xs)
        V = T.TreeLift(C).episodes(X, As)
        P, Y, A = self.psi_y_a(self.eps); Tn = As.shape[1]
        Vc = V[:, :Tn].reshape(-1, len(C)); ntr = len(tr) * Tn
        st = OperatorStats(P.shape[1], self.d_o, self.m, prior_prec=self.rho); st.update(P[:ntr], Y[:ntr], A[:ntr])
        K = st.K_scaled(self.rho); R = Y - np.einsum("nd,ndq->nq", P, K[A]); base = (R[ntr:] ** 2).sum()
        gains = []
        for c in range(len(C)):
            v = (Vc[:, c] - Vc[:ntr, c].mean()) / (Vc[:ntr, c].std() + 1e-6); sse = 0.0
            for b in range(self.m):
                kt = A[:ntr] == b; kv = A[ntr:] == b
                if kt.sum() < 5 or kv.sum() < 1:
                    continue
                Pt = P[:ntr][kt]
                cw = np.linalg.lstsq(Pt.T @ Pt + 1e-6 * np.eye(Pt.shape[1]), Pt.T @ v[:ntr][kt], rcond=None)[0]
                vt = v[:ntr][kt] - Pt @ cw; vv = v[ntr:][kv] - P[ntr:][kv] @ cw
                beta = (vt @ R[:ntr][kt]) / (vt @ vt + 1e-3 * len(vt))
                sse += ((R[ntr:][kv] - np.outer(vv, beta)) ** 2).sum()
            gains.append(1 - sse / base if base > 0 else 0.0)
        order = np.argsort(gains)[::-1]; born = []
        self.screened.update(c.sig for c in C)
        for c in order:
            if gains[c] < 0.01 or len(born) >= min(self.top_k, free):
                break
            d = T.depth(C[c].expr)
            par = C[c].parents
            gen = 1 + max([self.gen_of.get(p, 0) for p in par] or [-1])
            it = Item("grammar", C[c].sig, C[c], now, meta=dict(screen_gain=float(gains[c]), depth=d, parents=par, gen=gen,
                                                              strategy=self.strategy))
            self.ledger.add(it, now); born.append(it)
        self.log.append(dict(ev="GRAMMAR_ROUND", t=now, n_cand=len(C), born=[b.sig for b in born], top_gain=float(gains[order[0]]),
                         top=[(C[c].sig, round(float(gains[c]), 4), len(C[c].parents)) for c in order[:10]]))
        return born

    def _free_slots(self, now):
        """Capacity rule (R007, HUMAN_SPECIFIED_PRIOR): the R005 ledger keeps an undecided item in DEFER indefinitely
        (NO_EFFECT needs hi < delta), so stale DEFER items can fill every shadow slot and stop discovery. When fewer
        than top_k slots are free, DEFER items older than n_max episodes are expired (lowest last mean credit first)
        with reason CAPACITY_EXPIRED. They are not judged harmful, stay in the ledger and are not re-proposed."""
        opn = self.ledger.by_state(SHADOW, DEFER, kind="grammar")
        need = len(opn) + self.top_k - self.max_shadow
        if need > 0 and self.expire:
            old = [i for i in opn if i.state == DEFER and now - i.born >= self.ledger.n_max]
            old.sort(key=lambda i: (i.evals[-1]["mean"] if i.evals else 0.0, i.born))
            for it in old[:need]:
                it.state = RETIRED; it.reason = "CAPACITY_EXPIRED"
                self.ledger.log.append(dict(ev="STATE", id=it.id, sig=it.sig, frm=DEFER, to=RETIRED, t=now, reason=it.reason))
            opn = self.ledger.by_state(SHADOW, DEFER, kind="grammar")
        return self.max_shadow - len(opn)

    def evaluate_open(self, now=None):
        ch = super().evaluate_open(now)
        for it in self.ledger.items:
            if it.state in (LIVE, CERTIFIED) and it.sig not in self.gen_of:
                self.gen_of[it.sig] = it.meta.get("gen", 0)
        return ch

    def lineage(self):
        out = []
        for it in self.ledger.items:
            if it.kind != "grammar":
                continue
            out.append(dict(sig=it.sig, born=it.born, state=it.state, live_since=it.live_since, reason=it.reason,
                            depth=it.meta.get("depth"), gen=it.meta.get("gen"), parents=it.meta.get("parents"),
                            screen_gain=it.meta.get("screen_gain"), provenance=it.provenance))
        return out
