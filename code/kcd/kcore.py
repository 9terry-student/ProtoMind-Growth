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
    def __init__(self, d_o, m, seed, strategy="knowledge", budget=40, max_depth=3, parents="all", decoys=None, expire=True,
                 schemas=None, schema_mode="flat", proposer="human", **kw):
        kw.setdefault("families", ()); kw.setdefault("max_shadow", 15); kw.setdefault("top_k", 4)
        super().__init__(d_o, m, seed, **kw)
        self.lift = T.TreeLift()
        self.strategy, self.budget, self.max_depth, self.parents_mode, self.decoys = strategy, budget, max_depth, parents, decoys
        self.gen_of = {}; self.n_generated = 0; self.expire = expire; self.screened = set()
        self.schemas = list(schemas or []); self.schema_mode = schema_mode; self.schema_hit = set(); self.inst_of = {}
        self.proposer = proposer; self.op_stats = {}; self.op_log = []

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
        pmode, dec = self.parents_mode, self.decoys
        if pmode in ("wrongbind", "random_deep"):
            dec = self._dyn_decoys(); pmode = "decoy"
        pre = self._schema_cands(existing)
        nb = self.budget - len(pre)
        cands = T.generate(self.strategy, self.d_o, self._live(), nb * (4 if self.proposer == "learned" else 1), self.rng,
                           self.max_depth, existing + [T.sig(e) for e, _ in pre], resid, pmode, dec, self.screened)
        if self.proposer == "learned":
            cands = self._learned_order(cands)[:nb]
        cands = pre + cands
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
                                                              strategy=self.strategy, op_key=list(map(str, self.op_key(T.expr_of(C[c]))))))
            k = self.op_key(T.expr_of(C[c])); b_, a_ = self.op_stats.get(k, (0, 0)); self.op_stats[k] = (b_ + 1, a_)
            self.ledger.add(it, now); born.append(it)
        self.log.append(dict(ev="GRAMMAR_ROUND", t=now, n_cand=len(C), born=[b.sig for b in born], top_gain=float(gains[order[0]]),
                         top=[(C[c].sig, round(float(gains[c]), 4), len(C[c].parents)) for c in order[:10]]))
        return born

    @staticmethod
    def op_key(e):
        """Structural key of a candidate: outer operation (+ pole / gate slot) and whether it is built on a tree."""
        t = e[0]; inner = e[2] if t == "mem" else e[1]
        built = inner[0] != "x"
        return (t, e[1] if t == "mem" else (e[2] if t == "gate" else None), built)

    def _learned_order(self, cands):
        """Learned proposer (R7-E7, U_new = M(U, K, e)): the order in which the generator's candidates are screened
        is learned from the Core's OWN ledger outcomes: Beta(1, 1) posterior mean of 'admitted | born' per structural
        key (op_key), unscreened-first kept. CORE_GENERATED meta-knowledge; the human proposer keeps the fixed order."""
        def score(o):
            k = self.op_key(o[0]); b, a = self.op_stats.get(k, (0, 0))
            return (T.sig(o[0]) in self.screened, -(a + 1) / (b + 2))
        return sorted(cands, key=score)

    def _dyn_decoys(self):
        """E6 parent controls with the same number and depths of parents as the admitted trees:
        wrongbind = admitted trees with every observation leaf moved to another slot (same shape, wrong variables);
        random_deep = random trees of the same depth (structure without knowledge)."""
        out = []
        for c in [c for c in self.lift.coords if c.kind == "tree"]:
            e = T.expr_of(c)
            if self.parents_mode == "wrongbind":
                e2 = T.bind(T.abstract(e), [(i + 1 + self.rng.integers(self.d_o - 1)) % self.d_o for i in range(self.d_o)])
            else:
                e2 = T.random_tree(self.d_o, max(T.depth(e), 1), self.rng)
            out.append(T.tree_coord(e2, -1, (), provenance="CONTROL_DECOY"))
        return out

    def _schema_cands(self, existing):
        """R7-E5: instantiations of abstract schemas from earlier lives, at most half of the screening budget.
        flat = every schema; lineage = a schema whose parent schemas have an admitted instantiation (or no parents)."""
        if not self.schemas:
            return []
        ex = set(existing); out = []
        for i, sc in enumerate(self.schemas):
            if self.schema_mode == "lineage" and not all(p in self.schema_hit for p in sc["parents"]):
                continue
            for e in T.instantiate(sc["schema"], self.d_o):
                g = T.sig(e)
                if g in ex or T.depth(e) > self.max_depth or any(T.sig(o[0]) == g for o in out):
                    continue
                self.inst_of.setdefault(g, i); out.append((e, []))
        out.sort(key=lambda o: T.sig(o[0]) in self.screened)            # unscreened first; re-screens allowed
        return out[: self.budget // 2]

    def export_schemas(self):
        """Admitted trees of this life as abstract schemas with their lineage (parents as schema indices)."""
        items = [it for it in self.ledger.items if it.kind == "grammar" and it.state in (LIVE, CERTIFIED)]
        idx = {}; out = []
        for it in sorted(items, key=lambda i: (i.meta.get("gen", 0), i.live_since or 0)):
            s = T.abstract(T.expr_of(it.payload)); key = repr(s)
            if key in idx:
                idx[it.sig] = idx[key]; continue
            idx[key] = idx[it.sig] = len(out)
            out.append(dict(schema=s, parents=sorted({idx[p] for p in (it.meta.get("parents") or []) if p in idx}),
                            gen=it.meta.get("gen", 0), from_sig=it.sig))
        return out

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
                if it.sig in self.inst_of:
                    self.schema_hit.add(self.inst_of[it.sig])
                if it.payload is not None and getattr(it.payload, "kind", None) == "tree":
                    k = self.op_key(T.expr_of(it.payload)); b_, a_ = self.op_stats.get(k, (0, 0)); self.op_stats[k] = (b_, a_ + 1)
                    self.op_log.append(dict(t=len(self.eps), sig=it.sig, key=list(map(str, k))))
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
