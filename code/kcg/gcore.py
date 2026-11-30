"""KC-LOOM-G Core: TKnowledgeCore (R007) + Generative Knowledge Credit (GKC) + functional generators (R008 §4-5).

Generative Knowledge Credit (Core-side estimate; EXTERNAL_RESEARCH_AGENT formula, CORE_GENERATED values)
  C_pred(k)  = the ledger's current prequential credit of k (mean log error ratio without/with k, post-admission data)
  For every admitted grammar item c with parents par(c) (the admitted / intermediate trees it was built from):
      share(k, c) = 1 / |par(c)|
  Cg(k)      = sum_{c: k in par(c), c admitted} share(k, c) * (max(C_pred(c), 0) + gamma * Cg(c))     (children first)
  GKC(k)     = Cg(k) - kappa * n_screen(k)        n_screen(k) = candidates screened that were built from k (formation cost)
  rate(k)    = (Cg(k) + n0 * r0) / (n_screen(k) + n0)   generative credit per screened child, shrunk to the Core-wide
               rate r0 = sum Cg / sum n_screen; drives the GKC proposer (kfunc_gkc)
  GKC is NOT a count of children or admissions: a child contributes only its own functional credit (and, discounted, the
  credit of what was built from it); failed children only cost. The true generative contribution (counterfactual
  removal of k's generative path while k keeps predicting) is measured by the EVALUATOR in R8-E3, never fed back.

Generators (all judged by the same FWL screen + prequential ledger; per round: a pool of <= `pool` candidates, cheap
residual score on the Core's own one-step residual, the top `budget` are screened):
  enum_resid    leaf-built trees in enumeration order (unscreened first)
  random_resid  random leaf-built trees (depth <= max_depth)
  beam          direct search WITHOUT knowledge: children of the previous round's top screened candidates (not admitted)
  knowledge     the R007 rule unchanged (admitted trees as parents, recency order, no residual ranking)
  kfunc         functional: admitted trees as parents; COMPOSE (mem / prod with leaves and other parents / gate) and
                MODIFY (pole change, leaf substitution, gate slot change); residual-ranked
  kfunc_gkc     kfunc + GKC proposer: score = residual |corr| + beta * normalised rate(parent)
  kfunc_cpred   control: the same proposer weighted by the parent's PREDICTIVE credit C_pred instead of GKC
  kfunc_shadow  kfunc whose parents also include SHADOW / DEFER items (intermediate, not yet admitted knowledge)
Parent controls (kfunc family): normal | none | wrongbind (same shape, leaves relabelled) | unrelated (same depth, different
skeleton, disjoint leaves) | random_deep (random tree of the same depth). Controls are fixed per parent (cached).
mask: signatures whose GENERATIVE path is removed (they still predict) - R8-E3 interventions.
Provenance: EXTERNAL_RESEARCH_AGENT (R008)."""
import numpy as np
from kcloom.ledger import Item, SHADOW, DEFER, LIVE, CERTIFIED, RETIRED
from kcloom.opstats import OperatorStats
from kcd.kcore import TKnowledgeCore
from kcd import trees as T

GENERATORS = ("enum_resid", "random_resid", "beam", "knowledge", "kfunc", "kfunc_cpred", "kfunc_gkc", "kfunc_shadow")


def leaf_set(e, out=None):
    out = set() if out is None else out
    if e[0] == "x":
        out.add(e[1])
    elif e[0] == "prod":
        leaf_set(e[1], out); leaf_set(e[2], out)
    elif e[0] == "mem":
        leaf_set(e[2], out)
    else:
        leaf_set(e[1], out)
    return out


def relabel(e, m):
    t = e[0]
    if t == "x":
        return ("x", int(m[e[1]]))
    if t == "prod":
        return ("prod", relabel(e[1], m), relabel(e[2], m))
    if t == "mem":
        return ("mem", e[1], relabel(e[2], m))
    return ("gate", relabel(e[1], m), e[2])


def modify(e, d_o, poles):
    """MODIFY a parent: other pole at memory nodes, one leaf substituted, other gate slot (one change each)."""
    out = []

    def rec(x, wrap):
        t = x[0]
        if t == "x":
            for j in range(d_o):
                if j != x[1]:
                    out.append(wrap(("x", j)))
            return
        if t == "prod":
            rec(x[1], lambda s, x=x, w=wrap: w(("prod", s, x[2]))); rec(x[2], lambda s, x=x, w=wrap: w(("prod", x[1], s)))
        elif t == "mem":
            for l in poles:
                if l != x[1]:
                    out.append(wrap(("mem", l, x[2])))
            rec(x[2], lambda s, x=x, w=wrap: w(("mem", x[1], s)))
        else:
            for j in range(d_o):
                if j != x[2]:
                    out.append(wrap(("gate", x[1], j)))
            rec(x[1], lambda s, x=x, w=wrap: w(("gate", s, x[2])))
    rec(e, lambda s: s)
    return out


class GCore(TKnowledgeCore):
    def __init__(self, d_o, m, seed, gen="kfunc_gkc", parent_ctrl="normal", pool=240, budget=30, max_depth=5, mask=(),
                 gamma=0.5, kappa=0.001, n0=10.0, beta=0.3, n_shadow=6, **kw):
        base = "knowledge" if gen == "knowledge" else gen
        super().__init__(d_o, m, seed, strategy=base, budget=budget, max_depth=max_depth, **kw)
        self.gen, self.parent_ctrl, self.pool = gen, parent_ctrl, pool
        self.mask = set(mask); self.gamma, self.kappa, self.n0, self.beta, self.n_shadow = gamma, kappa, n0, beta, n_shadow
        self.n_child_screen = {}; self.ctrl_cache = {}; self.last_top = []; self.gkc_log = []; self.round_cost = []
        self.schema_modify = False; self.rate_prior = {}

    # ------------------------------------------------------------ parents
    def _parents(self):
        P = [c for c in self.lift.coords if c.kind == "tree" and c.sig not in self.mask]
        if self.gen == "kfunc_shadow":
            sh = [i for i in self.ledger.by_state(SHADOW, DEFER, kind="grammar") if i.sig not in self.mask]
            sh.sort(key=lambda i: -i.meta.get("screen_gain", 0.0))
            P = P + [i.payload for i in sh[: self.n_shadow]]
        if self.gen == "beam":
            P = list(self.last_top)
        if self.parent_ctrl == "none":
            return []
        if self.parent_ctrl in ("wrongbind", "unrelated", "random_deep"):
            P = [self._control(c) for c in P]
        return P

    def _control(self, c):
        if c.sig in self.ctrl_cache:
            return self.ctrl_cache[c.sig]
        e = T.expr_of(c); d = max(T.depth(e), 1); rng = np.random.default_rng([abs(hash(c.sig)) % (2 ** 31), 77])
        if self.parent_ctrl == "wrongbind":
            m = rng.permutation(self.d_o)
            while any(m[i] == i for i in leaf_set(e)):
                m = rng.permutation(self.d_o)
            e2 = relabel(e, m)
        else:
            own = leaf_set(e); other = [j for j in range(self.d_o) if j not in own] or list(range(self.d_o))
            for _ in range(200):
                e2 = T.random_tree(self.d_o, d, rng)
                if T.depth(e2) != d:
                    continue
                if self.parent_ctrl == "random_deep":
                    break
                if leaf_set(e2) <= set(other) and T.sig(e2) != T.sig(e):
                    break
        cc = T.tree_coord(e2, -1, (), provenance="CONTROL_" + self.parent_ctrl.upper())
        self.ctrl_cache[c.sig] = cc
        return cc

    # ------------------------------------------------------------ GKC
    def gkc_table(self):
        items = [i for i in self.ledger.items if i.kind == "grammar"]
        cred = {}
        for i in items:
            ok = i.state in (LIVE, CERTIFIED) or i.live_since is not None and i.state != RETIRED
            cred[i.sig] = max(float(i.evals[-1]["mean"]), 0.0) if (ok and i.evals and "mean" in i.evals[-1]) else 0.0
        kids = {}
        for i in items:
            if i.state in (LIVE, CERTIFIED):
                par = i.meta.get("parents") or []
                for p in par:
                    kids.setdefault(p, []).append((i.sig, 1.0 / len(par)))
        memo = {}

        def cg(s, depth=0):
            if s in memo:
                return memo[s]
            if depth > 12:
                return 0.0
            v = sum(w * (cred.get(c, 0.0) + self.gamma * cg(c, depth + 1)) for c, w in kids.get(s, []))
            memo[s] = v
            return v
        sigs = set(cred) | set(self.n_child_screen) | set(kids)
        tot_c = sum(cg(s) for s in sigs); tot_n = sum(self.n_child_screen.values())
        r0 = tot_c / tot_n if tot_n > 0 else 0.0
        out = {}
        for s in sigs:
            n = self.n_child_screen.get(s, 0); c = cg(s)
            pr = self.rate_prior.get(s, r0)
            out[s] = dict(C_pred=cred.get(s, 0.0), Cg=c, n_screen=n, GKC=c - self.kappa * n,
                          rate=(c + self.n0 * pr) / (n + self.n0), n_kids_admitted=len(kids.get(s, [])))
        return out, r0

    # ------------------------------------------------------------ candidate pools
    def _pool(self, P, existing):
        ex = set(existing) | {T.sig(T.expr_of(c)) for c in self.lift.coords if c.kind == "tree"}
        d_o, md = self.d_o, self.max_depth; scr = self.screened; out, seen = [], set()

        def add(e, par):
            e = T.canon(e); s = T.sig(e)
            if s in ex or s in seen or T.depth(e) > md or e[0] == "x":
                return
            seen.add(s); out.append((e, par))
        if self.gen == "enum_resid":
            later = []
            for e in T.enum_iter(d_o, md):
                s = T.sig(e)
                if s in ex:
                    continue
                (later if s in scr else out).append((e, []))
                if len(out) >= self.pool:
                    break
            out = (out + later)[: self.pool]
            return out
        if self.gen == "random_resid":
            for _ in range(6 * self.pool):
                add(T.random_tree(d_o, md, self.rng), [])
                if len(out) >= 2 * self.pool:
                    break
        else:
            L = T.leaves(d_o); PE = [(c, T.expr_of(c)) for c in P]
            for c, pe in reversed(PE):                        # most recent parent first
                if T.depth(pe) >= md:
                    continue
                for e in T.grow([pe], d_o, L + [q for _, q in PE]):
                    add(e, [c.sig] + [q.sig for q, qe in PE if e[0] == "prod" and qe in e[1:] and q.sig != c.sig])
                for e in modify(pe, d_o, T.POLES_T):
                    add(e, [c.sig])
            for e in T.depth1(d_o):
                add(e, [])
        out.sort(key=lambda o: T.sig(o[0]) in scr)             # novelty rule: unscreened first (stable)
        if self.gen != "random_resid":
            pass
        return out[: self.pool]

    def _resid_scores(self, cands):
        fn, R, A = self._residual()
        V = fn([e for e, _ in cands]); score = np.zeros(len(cands))
        for b in np.unique(A):
            k = A == b
            if k.sum() < 8:
                continue
            Vk = V[k] - V[k].mean(0); Rk = R[k] - R[k].mean(0)
            num = np.abs(Vk.T @ Rk); den = np.outer(np.linalg.norm(Vk, axis=0), np.linalg.norm(Rk, axis=0)) + 1e-12
            score = np.maximum(score, (num / den).max(1))
        return np.nan_to_num(score)

    def propose(self, existing):
        if self.gen == "knowledge":
            P = self._parents() if self.parent_ctrl != "normal" or self.mask else None
            pmode, dec = ("decoy", P) if P is not None else ("all", None)
            return T.generate("knowledge", self.d_o, [c for c in self._live() if c.sig not in self.mask], self.budget, self.rng,
                              self.max_depth, existing, None, pmode, dec, self.screened), {}
        P = self._parents()
        cands = self._pool(P, existing)
        if not cands:
            return [], {}
        sc = self._resid_scores(cands); info = dict(pool=len(cands))
        if self.gen in ("kfunc_gkc", "kfunc_cpred"):
            tab, r0 = self.gkc_table()
            if self.gen == "kfunc_gkc":
                rates = {s: v["rate"] for s, v in tab.items()}; dflt = r0
            else:                                                        # control: parents weighted by predictive credit
                rates = {s: v["C_pred"] for s, v in tab.items()}; dflt = float(np.mean(list(rates.values()))) if rates else 0.0
            mx = max(list(rates.values()) + [dflt, 1e-12])
            pri = np.array([max([rates.get(p, dflt) for p in par] or [dflt]) / mx for _, par in cands])
            sc = sc + self.beta * pri; info["r0"] = r0
        order = np.argsort(-sc, kind="stable")
        return [cands[i] for i in order[: self.budget]], info

    # ------------------------------------------------------------ grammar round (R007 screen + ledger unchanged)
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
        pre = self._schema_cands(existing)
        cands, info = self.propose(existing + [T.sig(e) for e, _ in pre])
        cands = pre + cands[: self.budget - len(pre)]
        if not cands:
            return []
        for _, par in cands:
            for p in par:
                self.n_child_screen[p] = self.n_child_screen.get(p, 0) + 1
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
        gains = np.nan_to_num(np.array(gains), nan=-1.0)
        order = np.argsort(gains)[::-1]; born = []
        self.screened.update(c.sig for c in C)
        self.last_top = [C[c] for c in order[: self.n_shadow] if gains[c] > 0]
        for c in order:
            if gains[c] < 0.01 or len(born) >= min(self.top_k, free):
                break
            par = C[c].parents
            gen = 1 + max([self.gen_of.get(p, 0) for p in par] or [-1])
            it = Item("grammar", C[c].sig, C[c], now, meta=dict(screen_gain=float(gains[c]), depth=T.depth(C[c].expr), parents=par, gen=gen,
                                                              strategy=self.gen, op_key=list(map(str, self.op_key(T.expr_of(C[c]))))))
            self.ledger.add(it, now); born.append(it)
        self.log.append(dict(ev="GRAMMAR_ROUND", t=now, n_cand=len(C), born=[b.sig for b in born], top_gain=float(gains[order[0]]),
                             info=info, top=[(C[c].sig, round(float(gains[c]), 4), len(C[c].parents)) for c in order[:6]]))
        return born

    def evaluate_open(self, now=None):
        ch = super().evaluate_open(now)
        for it in self.ledger.items:                                   # generation of admitted items whose parents were
            if it.kind == "grammar" and it.sig in self.gen_of:          # intermediates: gen counts admitted parents only
                pass
        return ch

    # ------------------------------------------------------------ cross-life schemas (R8-E6)
    def _schema_cands(self, existing):
        """R007 schema instantiations; with schema_modify also MODIFY variants of every instantiation (pole change,
        leaf substitution, gate slot) so that partly changed knowledge can be re-fitted; with GKC-carrying schemas
        the schemas are visited in order of their previous-life generative credit and an admitted instantiation
        inherits that credit rate as its GKC prior (rate_prior)."""
        if not self.schemas:
            return []
        order = sorted(range(len(self.schemas)), key=lambda i: -self.schemas[i].get("rate", 0.0)) if any("rate" in s for s in self.schemas) else range(len(self.schemas))
        ex = set(existing); out, mods, seen = [], [], set()
        for i in order:
            sc = self.schemas[i]
            if self.schema_mode == "lineage" and not all(p in self.schema_hit for p in sc["parents"]):
                continue
            for e in T.instantiate(sc["schema"], self.d_o):
                g = T.sig(e)
                if g in ex or T.depth(e) > self.max_depth or g in seen:
                    continue
                seen.add(g); self.inst_of.setdefault(g, i); out.append((e, []))
                if "rate" in sc:
                    self.rate_prior.setdefault(g, sc["rate"])
                if self.schema_modify:
                    for e2 in modify(e, self.d_o, T.POLES_T):
                        e2 = T.canon(e2); g2 = T.sig(e2)
                        if g2 not in ex and g2 not in seen and T.depth(e2) <= self.max_depth:
                            seen.add(g2); self.inst_of.setdefault(g2, i); mods.append((e2, []))
        out.sort(key=lambda o: T.sig(o[0]) in self.screened); mods.sort(key=lambda o: T.sig(o[0]) in self.screened)
        return (out + mods)[: self.budget // 2]

    def export_schemas_gkc(self):
        tab, r0 = self.gkc_table(); out = self.export_schemas()
        for s in out:
            s["rate"] = tab.get(s["from_sig"], {}).get("rate", r0); s["gkc"] = tab.get(s["from_sig"], {}).get("GKC", 0.0)
        return out

    def gkc_snapshot(self):
        tab, r0 = self.gkc_table()
        return dict(t=len(self.eps), r0=r0, table={s: {k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()} for s, d in tab.items()})
