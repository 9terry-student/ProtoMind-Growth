"""RKL-2: Knowledge-as-Prior-and-Proposal learner (R012). CORE module: never imports world / evaluator code.

Principle (doc 01): the expected extra code length of learning a new structure h* from n rows with a learner whose
prior over representations is P is approximately
    -log P_struct(h*)  +  1/2 d_eff(P_param) log n,
so prior knowledge can change learning ability through exactly two estimator paths when the representable range
(span) is held fixed: (i) the structural proposal mass of h* (which gates / modules / compositions are cheap to
propose) and (ii) the effective dimension of the parameter prior (knowledge directions in the prior covariance of the
representation, KSE). R011's knowledge-generated BASIS changed the span (path iii, expressivity); its random-twin control
reached as far, so content could not matter there. RKL-2 keeps the span identical across arms and lets content act on (i)
and (ii); a third, exactness path (quantisation) decides whether formed knowledge composes without error.

Components
  Ev        expression values for one data set; caches and forward (time-ordered) latent values live IN the evaluator
            object (unique uid), never in the library: a test evaluator cannot read training values (R011 D11-06 class).
  Library   operators in one state-space form s_t = A(g_t) s_{t-1} + B(g_t) u_t: rational / delay (LTI), selective (SEL),
            approximate FIR (continuous knowledge). Exactness level, lineage (parents, gen), usage (CRP prior).
  RKL2      per target: propose LTI latents on every source (FIR-L span, KSE prior: generic + knowledge directions) and
            selective latents on (source, gate) (gates: base, primitive delayed actions, knowledge-generated gates);
            quantise / distil the best into exact or structured operators (reuse, composition, shift-edit, pure delay,
            rational, grid / refined selective) and admit the alternative with the shortest sequential code + description.
Provenance: design EXTERNAL_RESEARCH_AGENT; FIR span L, TC prior, SEL grid, operator families HUMAN_SPECIFIED_PRIOR;
admitted operators, latents, gates, lineage and usage CORE_GENERATED."""
import itertools, copy
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize
from rkl1.expr1 import sel_run, SEL_COLS
from . import kse as KS

_UID = itertools.count(1)


def key(e):
    return repr(e)


# ===================================================================== evaluator
class Ev:
    """episodes O (E, T+1, d), actions A (E, T): inputs at t = O[:, t], targets Y[:, t] = O[:, t+1]."""
    def __init__(self, O, A, m, lib, use_fwd=True):
        self.X = np.asarray(O[:, :-1], float); self.Y = np.asarray(O[:, 1:], float); self.A = np.asarray(A)
        self.m, self.lib = m, lib; self.E, self.T = self.A.shape; self.d = self.X.shape[2]
        self.uid = next(_UID); self.cache = {}; self.fwd = {}; self.use_fwd = use_fwd

    def n(self):
        return self.E * self.T

    def full(self, e):
        k = key(e)
        if self.use_fwd and k in self.fwd:
            return self.fwd[k]
        v = self.cache.get(k)
        if v is not None:
            return v
        t = e[0]; L = self.lib
        if t == "ch":
            v = self.X[:, :, e[1]]
        elif t == "act":
            v = (self.A == e[1]).astype(float)
        elif t == "one":
            v = np.ones((self.E, self.T))
        elif t == "start":
            v = np.zeros((self.E, self.T)); v[:, 0] = 1.0
        elif t == "dly":                                   # primitive delay of a signal (gate proposals)
            x = self.full(e[2]); v = np.zeros_like(x); v[:, e[1]:] = x[:, :self.T - e[1]]
        elif t == "lti":
            b, den = L.filt(e[1]); v = lfilter(b, den, self.full(e[2]), axis=1)
        elif t == "sel":
            M = L.mods[e[1]]; v = sel_run(self.full(e[2]), self.full(e[3]), [M["sel"]])[0]
        elif t == "lats":
            M = L.mods[e[1]]; X = sel_run(self.full(e[2]), self.full(e[3]), SEL_COLS)
            v = np.tensordot(M["W"] / M["sd"], X, axes=([0], [0]))
        elif t == "prod":
            v = self.full(e[1]) * self.full(e[2])
        else:
            raise ValueError(e)
        if len(self.cache) > 4000:
            self.cache.clear()
        self.cache[k] = v
        return v

    def col(self, e):
        return self.full(e).reshape(-1)

    def binary(self, e):
        v = self.full(e); return bool(np.all((v == 0) | (v == 1))) and v.any()

    def fir(self, src, Lh):
        x = self.full(src); E, T = x.shape; P = np.zeros((E, T, Lh))
        for j in range(Lh):
            P[:, j:, j] = x[:, :T - j]
        return P.reshape(E * T, Lh)

    def sel_lift(self, src, gate):
        X = sel_run(self.full(src), self.full(gate), SEL_COLS)
        return X.reshape(len(SEL_COLS), -1).T

    def sel_lifts(self, src, gates):
        """selective lifts of one source under many gates at once: (n_gates, n, 16). Cached in this evaluator."""
        k = ("SL", key(src), tuple(key(g) for g in gates))
        v = self.cache.get(k)
        if v is not None:
            return v
        x = self.full(src); G = np.stack([self.full(g) for g in gates])           # (Ng, E, T)
        po = np.array([c[0] for c in SEL_COLS])[None, :, None]; pn = np.array([c[1] for c in SEL_COLS])[None, :, None]
        w = np.array([c[2] for c in SEL_COLS], float)[None, :, None]
        Ng = len(gates); m = np.zeros((Ng, len(SEL_COLS), self.E)); out = np.empty((Ng, len(SEL_COLS), self.E, self.T))
        for t in range(self.T):
            gt = G[:, None, :, t]; m = (po + (pn - po) * gt) * m + (w * gt + (1 - w)) * x[None, None, :, t]; out[:, :, :, t] = m
        v = out.reshape(Ng, len(SEL_COLS), -1).transpose(0, 2, 1)
        if v.nbytes < 150e6:
            self.cache[k] = v
        return v


# ===================================================================== library
class Library:
    def __init__(self):
        self.mods = {}; self.count = 0; self.L = 48

    def _new(self, rec):
        mid = f"m{self.count}"; self.count += 1; rec.setdefault("usage", 0.0); rec["mid"] = mid
        self.mods[mid] = rec; return mid

    def find_lti(self, b, a, tol=1e-3):
        h = impulse_ba(b, a, self.L)
        for mid, M in self.mods.items():
            if M["kind"] == "lti" and M.get("exact") is not None:
                h2 = self.impulse(mid)
                if np.linalg.norm(h - h2) < tol * (np.linalg.norm(h) + 1e-12):
                    return mid
        return None

    def add_lti(self, b, a=(), level="exact", **meta):
        b = {int(k): float(v) for k, v in b.items() if abs(v) > 0}; a = tuple(float(x) for x in a)
        f = self.find_lti(b, a)
        if f is not None and self.mods[f]["level"] == level:
            return f
        return self._new(dict(kind="lti", b=b, a=a, level=level, exact=(level == "exact"), **meta))

    def add_sel(self, po, pn, w, level="exact", **meta):
        for mid, M in self.mods.items():
            if M["kind"] == "sel" and M["sel"][2] == w and abs(M["sel"][0] - po) < 1e-6 and abs(M["sel"][1] - pn) < 1e-6:
                return mid
        return self._new(dict(kind="sel", sel=(float(po), float(pn), int(w)), level=level, exact=(level == "exact"), **meta))

    def add_lats(self, W, sd, **meta):
        return self._new(dict(kind="lats", W=np.asarray(W, float), sd=np.asarray(sd, float), level="approx", exact=False, **meta))

    def filt(self, mid):
        M = self.mods[mid]; tb = max(M["b"]) if M["b"] else 0
        bv = np.zeros(tb + 1)
        for k, v in M["b"].items():
            bv[k] = v
        return bv, np.r_[1.0, -np.asarray(M["a"], float)] if M["a"] else np.array([1.0])

    def impulse(self, mid, L=None):
        M = self.mods[mid]; return impulse_ba(M["b"], M["a"], L or self.L)

    def compose(self, m1, m2):
        """closed composition of two LTI operators: numerators convolve, denominators multiply."""
        b1, d1 = self.filt(m1); b2, d2 = self.filt(m2)
        b = np.convolve(b1, b2); d = np.convolve(d1, d2)
        return {i: float(v) for i, v in enumerate(b) if abs(v) > 1e-12}, tuple(float(x) for x in -d[1:])

    def shift(self, m, s):
        M = self.mods[m]
        if not M["b"] or min(M["b"]) + s < 0:
            return None
        return {k + s: v for k, v in M["b"].items()}, M["a"]

    def lti_ids(self):
        """stored LTI knowledge (admitted or carried); working representations and candidates are not knowledge."""
        return [k for k, M in self.mods.items() if M["kind"] == "lti" and M.get("status") in ("admitted", None)]

    def gen(self, mid):
        return self.mods[mid].get("gen", 0) or 0

    def total_usage(self):
        return sum(M["usage"] for M in self.mods.values())

    def ref_cost(self, mid, alpha=1.0):
        """CRP code length of referencing an existing operator (usage-smoothed)."""
        U = self.total_usage(); N = len(self.mods)
        return -np.log((self.mods[mid]["usage"] + 1.0) / (U + N + alpha))

    def new_cost(self, alpha=1.0):
        U = self.total_usage(); N = len(self.mods)
        return -np.log(alpha / (U + N + alpha)) if N else 0.0

    def carried(self, decay=0.5):
        """the library a next life starts from: stored knowledge only (working / candidate items are dropped), usage decayed."""
        L2 = copy.deepcopy(self)
        for k in [k for k, M in L2.mods.items() if M.get("status") not in ("admitted", None)]:
            del L2.mods[k]
        for M in L2.mods.values():
            M["usage"] *= decay
        return L2


def impulse_ba(b, a, L):
    tb = max(b) if b else 0; bv = np.zeros(max(tb + 1, 1))
    for k, v in b.items():
        bv[k] = v
    den = np.r_[1.0, -np.asarray(a, float)] if len(a) else np.array([1.0])
    x = np.zeros(L); x[0] = 1.0
    return lfilter(bv, den, x)


# ===================================================================== learner
class Config2:
    def __init__(self, **kw):
        self.L = 48                    # FIR span (same for every arm)
        self.max_feat = 3; self.sweeps = 2; self.B = 8
        self.knowledge_prior = True    # KSE knowledge directions (path ii)
        self.knowledge_gates = True    # knowledge-generated gates (path i)
        self.prim_gates = True         # primitive delayed-action gates (same representable range)
        self.snap = True               # quantisation / distillation into exact or structured operators
        self.sel = True
        self.gens = KS.GEN_ALL         # generic prior options
        self.max_dir_mods = 6; self.shifts = (-2, -1, 1, 2)
        self.sel_screen = 8            # selective candidates passed from evidence screening to the sequential code
        self.meta = None               # learned learning rule carried across lives: dict(gate_counts={base, know, prim})
        self.lazy = True; self.lazy_thr = 0.2
        self.realize = False           # D12-05: minimal-realisation candidates (state dimension formed from the kernel)
        self.seed = 0; self.check = None; self.targets = None
        self.__dict__.update(kw)


class RKL2:
    def __init__(self, n_ch, n_act, cfg, lib=None):
        self.d, self.m, self.cfg = n_ch, n_act, cfg
        self.lib = lib if lib is not None else Library(); self.lib.L = cfg.L
        self.S = {}; self.log = []; self.events = []
        self.n_cand = 0; self.n_fit = 0; self.gate_use = {}

    def _chk(self):
        if self.cfg.check:
            self.cfg.check()

    def targets(self):
        return list(range(self.d)) if self.cfg.targets is None else list(self.cfg.targets)

    # ------------------------------------------------------------------ proposals
    def directions(self):
        """knowledge directions (L, K) generated by the library + their structural meaning."""
        L = self.cfg.L
        ids = sorted(self.lib.lti_ids(), key=lambda k: -self.lib.mods[k]["usage"])[:self.cfg.max_dir_mods]
        cand = [(("mod", k), self.lib.impulse(k)) for k in ids]
        for k1, k2 in itertools.combinations_with_replacement(ids, 2):
            b, a = self.lib.compose(k1, k2); cand.append((("comp", k1, k2), impulse_ba(b, a, L)))
        for k in ids:
            for s in self.cfg.shifts:
                r = self.lib.shift(k, s)
                if r is not None:
                    cand.append((("shift", k, s), impulse_ba(r[0], r[1], L)))
        H, info = [], []
        for meaning, h in cand:
            nh = np.linalg.norm(h)
            if nh < 1e-9:
                continue
            h = h / nh
            if any(abs(h @ g) > 0.999 for g in H):
                continue
            H.append(h); info.append(meaning)
        return (np.stack(H, 1) if H else None), info

    def gates(self, ev, stage=None):
        """gate proposals in three groups: base (actions, boundary, binary channels), knowledge-generated (library exact
        delays applied to actions) and primitive delayed actions (same representable range for every arm).
        Proposal cost -log Q(g): fixed mixture (1/2 focus = base + knowledge, 1/2 primitives) or, with cfg.meta, a mixture
        whose group weights are the Dirichlet posterior of which group produced stored gates in earlier lives (a learned
        learning rule). Stage 1 of the lazy search returns base + knowledge only."""
        base = [("act", b) for b in range(self.m)] + [("start",)] + [("ch", i) for i in range(self.d) if ev.binary(("ch", i))]
        know = []
        if self.cfg.knowledge_gates:
            for k in self.lib.lti_ids():
                M = self.lib.mods[k]
                if M["exact"] and len(M["b"]) == 1 and not M["a"] and min(M["b"]) > 0:
                    know += [("dly", min(M["b"]), ("act", b)) for b in range(self.m)]
        bk = {key(x) for x in base}
        know = [g for g in _dedupe(know) if key(g) not in bk]
        prim = [("dly", j, ("act", b)) for j in range(1, self.cfg.L) for b in range(self.m)] if self.cfg.prim_gates else []
        fk = {key(g) for g in base + know}; prim = [g for g in prim if key(g) not in fk]
        groups = {"base": base, "know": know, "prim": prim}
        self._gate_group = {key(g): gname for gname, gs in groups.items() for g in gs}
        cost = {}
        if self.cfg.meta is not None:
            cnt = self.cfg.meta.get("gate_counts", {})
            live = [gname for gname, gs in groups.items() if gs]
            tot = sum(cnt.get(gname, 0.0) + 1.0 for gname in live)
            for gname in live:
                pi = (cnt.get(gname, 0.0) + 1.0) / tot
                for g in groups[gname]:
                    cost[key(g)] = -np.log(pi) + np.log(len(groups[gname]))
        else:
            F = base + know
            for g in F:
                cost[key(g)] = np.log(len(F)) + (np.log(2) if prim else 0.0)
            for g in prim:
                cost[key(g)] = np.log(len(prim)) + np.log(2)
        G = base + know + (prim if stage != 1 else [])
        return G, cost, len(know)

    def lazy_active(self):
        """learned search policy: skip primitive gates in a first stage when earlier lives found them rarely needed."""
        if self.cfg.meta is None or not self.cfg.lazy:
            return False
        cnt = self.cfg.meta.get("gate_counts", {}); tot = sum(cnt.get(g, 0.0) + 1.0 for g in ("base", "know", "prim"))
        return (cnt.get("prim", 0.0) + 1.0) / tot < self.cfg.lazy_thr

    def lti_sources(self):
        return [("ch", i) for i in range(self.d)] + [("act", b) for b in range(self.m)]

    def sel_sources(self):
        return [("ch", i) for i in range(self.d)] + [("one",)]

    # ------------------------------------------------------------------ formation
    def form(self, ev, born=0):
        self.ev = ev; n = ev.n()
        self.bidx = np.array_split(np.arange(n), self.cfg.B)
        self.Nv = sum(len(ix) for ix in self.bidx[1:])
        for sweep in range(self.cfg.sweeps):
            changed = False
            for j in self.targets():
                changed |= self._form_target(ev, j, born, sweep)
            if not changed:
                break
        return self

    def _design(self, ev, j):
        return np.stack([np.ones(ev.n()), ev.col(("ch", j))] + [ev.col(e) for e in self.S.get(j, [])], 1)

    def _form_target(self, ev, j, born, sweep):
        """one LTI operator per (target, source): the FIR span of a source is complete, so a second operator on the same
        source adds no representable content; instead a candidate on a used source is a REVISION evaluated on the design
        without the old operator and must beat the old operator's marginal code (D12-03). Same for (source, gate) pairs."""
        cfg = self.cfg; y = ev.Y[:, :, j].reshape(-1); changed = False
        for _round in range(cfg.max_feat + 3):
            self._chk()
            S_j = self.S.get(j, []); full = len(S_j) >= cfg.max_feat
            D = self._design(ev, j); sse_base = KS.ols_fwd_sse(D, y, self.bidx)
            Hall, hinfo = self.directions()
            H = Hall if cfg.knowledge_prior else None
            used = {}
            for i, e in enumerate(S_j):
                k_ = key(e[2]) if e[0] == "lti" else (key(e[2]), key(e[3]))
                used[k_] = i
            ctx = {}

            def context(i):                      # design without structure i and the marginal code of structure i
                if i not in ctx:
                    Dm = np.delete(D, 2 + i, axis=1); sm = KS.ols_fwd_sse(Dm, y, self.bidx)
                    ctx[i] = (Dm, sm, KS.code_gain(sm, sse_base, self.Nv))
                return ctx[i]
            cands = []
            src_l = self.lti_sources(); kinds = 2 if cfg.sel else 1
            for s_ in src_l:                                                  # LTI latents (FIR span, KSE prior)
                i_old = used.get(key(s_))
                if full and i_old is None:
                    continue
                Dc, sc, thr = (D, sse_base, 0.0) if i_old is None else context(i_old)
                Phi = ev.fir(s_, cfg.L); sd = Phi[:, 0].std() + 1e-12
                if sd < 1e-9:
                    continue
                blk = KS.Blocks(Phi / sd, Dc, y, self.bidx)
                sse, _ = KS.fwd_code(blk, H, cfg.gens, base=False); self.n_fit += len(self.bidx) - 1; self.n_cand += 1
                g = KS.code_gain(sc, sse, self.Nv); desc = np.log(len(src_l)) + np.log(kinds)
                cands.append(dict(kind="lti_latent", src=s_, gain=g, desc=desc, net=g - desc, blk=blk, sd=sd, D=Dc, sse_base=sc, thr=thr, replace=i_old))
            lazy = cfg.sel and self.lazy_active()
            if cfg.sel and not full:
                cands += [c for c in self._sel_cands(ev, D, y, sse_base, kinds, stage=1 if lazy else None) if (key(c["src"]), key(c["gate"])) not in used]
            if not cands:
                break
            best = self._choose(ev, cands, y, H, Hall, hinfo)
            stage2 = False
            if lazy and not full and best["score"] <= 0:                     # stage 2: primitives only when stage 1 compresses nothing
                extra = [c for c in self._sel_cands(ev, D, y, sse_base, kinds, stage=2) if (key(c["src"]), key(c["gate"])) not in used]
                stage2 = True
                if extra:
                    cands = cands + extra
                    best = self._choose(ev, cands, y, H, Hall, hinfo)
            cands.sort(key=lambda c: -c["score"])
            rec = dict(born=born, target=j, sweep=sweep, n_cands=len(cands), best_latent=_brief(cands[0]), chosen=_brief(best),
                       top=[_brief(c) for c in cands[:5]], lazy=lazy, stage2=stage2)
            store = True
            if best["score"] <= 0:
                lat = max(cands, key=lambda c: c["net"] - c.get("thr", 0.0))
                if lat["net"] - lat.get("thr", 0.0) <= 0 or lat.get("replace") is not None:
                    rec["outcome"] = "none"; self.events.append(rec); self._purge_candidates(); break
                best, store = lat, False             # working representation: used for prediction, not stored as knowledge
                rec["chosen"] = _brief(best); rec["working"] = True
            rep = best.get("replace", best.get("_latent", {}).get("replace"))
            if rep is not None:
                old = self.S[j].pop(rep); rec["replaced"] = repr(old)
                self.log.append(dict(event="revise", target=j, out=repr(old), born=born))
            e = self._admit(ev, best, j, born, H, hinfo, best.get("D", best.get("_latent", {}).get("D", D)), y, store)
            rec["outcome"] = best["kind"]; rec["expr"] = repr(e); self.events.append(rec); changed = True
        return changed

    def _choose(self, ev, cands, y, H, Hall, hinfo):
        """storage-aware choice. A latent stored as knowledge costs 1/2 d_eff log n; exact / structured forms carry their
        parameters in their description. Revisions subtract the marginal code of the operator they replace (thr)."""
        cfg = self.cfg
        for c in cands:
            if "score" in c:
                continue
            Hc = H if c["kind"] == "lti_latent" else None; gc = cfg.gens if c["kind"] == "lti_latent" else (None,)
            c["fit"] = KS.fit(c["blk"].upto(len(self.bidx)), Hc, gc); self.n_fit += 1
            c["store"] = 0.5 * c["fit"]["deff"] * np.log(ev.n()); c["score"] = c["net"] - c["store"] - c.get("thr", 0.0)
        cands.sort(key=lambda c: -c["score"])
        best = None
        for c in cands[:2]:                                               # distil / quantise the two best latents
            if "_alts" not in c:
                c["_alts"] = self._distil(ev, c, c["D"], y, c["sse_base"], Hall, hinfo) if cfg.snap else []
                for a_ in c["_alts"]:
                    a_["score"] = a_["net"] - c.get("thr", 0.0); a_["replace"] = c.get("replace"); a_["D"] = c["D"]
            b_ = max(c["_alts"] + [c], key=lambda a_: a_["score"])
            if best is None or b_["score"] > best["score"]:
                best = b_; best["_latent"] = c
        return best

    def _sel_cands(self, ev, D, y, sse_base, kinds, stage=None):
        cfg = self.cfg; G, gcost, nk = self.gates(ev, stage=1 if stage == 1 else None); srcs = self.sel_sources()
        if stage == 2:
            G = [g for g in G if self._gate_group.get(key(g)) == "prim"]
        scr = []
        for s in srcs:
            XL = ev.sel_lifts(s, G)
            for gi, g in enumerate(G):
                X = XL[gi]; sd = X.std(0) + 1e-12
                if np.all(sd < 1e-9) or key(s) == key(g):
                    continue
                blk = KS.Blocks(X / sd, D, y, self.bidx)
                f = KS.fit(blk.upto(len(self.bidx)), None, (None,)); self.n_fit += 1; self.n_cand += 1
                scr.append((f["logev"], s, g, blk, sd))
        scr.sort(key=lambda t: -t[0]); out = []
        for lev, s, g, blk, sd in scr[:cfg.sel_screen]:
            sse, _ = KS.fwd_code(blk, None, (None,), base=False); self.n_fit += len(self.bidx) - 1
            gn = KS.code_gain(sse_base, sse, self.Nv)
            desc = np.log(len(srcs)) + gcost[key(g)] + np.log(kinds)
            out.append(dict(kind="sel_latent", src=s, gate=g, gain=gn, desc=desc, net=gn - desc, blk=blk, sd=sd, D=D, sse_base=sse_base, thr=0.0, replace=None))
        return out

    # ------------------------------------------------------------------ distillation / quantisation
    def _col_net(self, ev, e, D, y, sse_base, desc):
        c = ev.col(e)
        if c.std() < 1e-12:
            return None
        sse = KS.ols_fwd_sse(np.c_[D, c], y, self.bidx); self.n_cand += 1
        g = KS.code_gain(sse_base, sse, self.Nv); return dict(gain=g, desc=desc, net=g - desc)

    def _distil(self, ev, c, D, y, sse_base, H, hinfo):
        if c["kind"] == "lti_latent":
            return self._distil_lti(ev, c, D, y, sse_base, H, hinfo)
        return self._distil_sel(ev, c, D, y, sse_base)

    def _distil_lti(self, ev, c, D, y, sse_base, H, hinfo):
        cfg = self.cfg; lib = self.lib; n = ev.n(); src = c["src"]
        f = c.get("fit") or KS.fit(c["blk"].upto(len(self.bidx)), H, cfg.gens); w = f["w"] / c["sd"]; c["fit"] = f
        d_src = c["desc"]; out = []
        tmp = []                                             # (expr builder, desc, kind, parents)
        if cfg.knowledge_prior:
            prop = sorted(f["share"].items(), key=lambda t: -t[1])[:3]        # knowledge structures behind the posterior
        elif H is not None:                                                    # prior off: propose by cosine with the generic posterior
            cs = np.abs(H.T @ w) / (np.linalg.norm(w) + 1e-300); prop = [(int(i), float(cs[i])) for i in np.argsort(-cs)[:3]]
        else:
            prop = []
        for i, sh in prop:
            if sh < 0.1:
                continue
            m = hinfo[i]
            if m[0] == "mod":
                tmp.append((("ref", m[1]), lib.ref_cost(m[1]), "reuse", [m[1]]))
            elif m[0] == "comp":
                b, a = lib.compose(m[1], m[2]); lvl = _lvl(lib, [m[1], m[2]])
                tmp.append((("new", b, a, lvl), lib.ref_cost(m[1]) + lib.ref_cost(m[2]) + np.log(3), "compose", [m[1], m[2]]))
            else:
                r = lib.shift(m[1], m[2]); lvl = _lvl(lib, [m[1]])
                tmp.append((("new", r[0], r[1], lvl), lib.ref_cost(m[1]) + np.log(len(cfg.shifts)) + np.log(3), "shift_edit", [m[1]]))
        dl = int(np.argmax(np.abs(w)))                                            # pure delay
        tmp.append((("new", {dl: 1.0}, (), "exact"), lib.new_cost() + np.log(cfg.L), "delay", []))
        for q in (1, 2):                                                          # rational fits (Prony init, refined)
            r = _prony(w, q)
            if r is None:
                continue
            b, a = _rational_refine(ev.full(src), D, y, r[0], r[1])
            if b is None:
                continue
            snapped, parents = _snap_poles(lib, a)
            pc = sum(lib.ref_cost(p) for p in parents) if snapped is not None else q * 0.5 * np.log(n)
            a2 = snapped if snapped is not None else a
            tmp.append((("new", b, a2, "structured"), lib.new_cost() + np.log(cfg.L) + np.log(2) + len(b) * 0.5 * np.log(n) + pc,
                        "rational" + ("_pole_reuse" if snapped is not None else ""), parents))
        if cfg.realize:                                                           # D12-05 minimal realisation, order 1..R_MAX
            from .realize import realise, R_MAX
            for r_ in range(1, R_MAX + 1):
                res = realise(w, r_)
                if res is None:
                    continue
                b, a = res
                tmp.append((("new", b, a, "structured"), lib.new_cost() + np.log(cfg.L) + np.log(R_MAX) + (len(b) + len(a)) * 0.5 * np.log(n),
                            f"realised_r{r_}", []))
        for spec, dsc, kind, parents in tmp:
            if spec[0] == "ref":
                e = ("lti", spec[1], src)
            else:
                b, a, lvl = spec[1], spec[2], spec[3]
                if not np.all(np.isfinite(list(b.values()) + list(a))) or (a and max(abs(np.roots(np.r_[1.0, -np.asarray(a)]))) >= 1.0):
                    continue
                e = ("lti", lib.add_lti(b, a, level=lvl, status="candidate"), src)
            r = self._col_net(ev, e, D, y, sse_base, d_src + dsc)
            if r is None:
                continue
            r.update(kind=kind, expr=e, parents=parents, src=src); out.append(r)
        return out

    def _distil_sel(self, ev, c, D, y, sse_base):
        cfg = self.cfg; lib = self.lib; n = ev.n(); src, gate = c["src"], c["gate"]
        f = c.get("fit") or KS.fit(c["blk"].upto(len(self.bidx)), None, (None,)); c["fit"] = f
        imp = np.abs(f["w"]); out = []
        tops = list(np.argsort(-imp)[:2])
        specs = []
        for mid, M in lib.mods.items():                                           # reuse a library selective operator
            if M["kind"] == "sel" and M.get("status") in ("admitted", None):
                specs.append((M["sel"], lib.ref_cost(mid), "reuse_sel", [mid], mid))
        for jc in tops:
            po, pn, w = SEL_COLS[jc]
            specs.append(((po, pn, w), lib.new_cost() + np.log(len(SEL_COLS)), "sel_grid", [], None))
            x, g = ev.full(src), ev.full(gate)

            def neg(p, w=w):
                p = np.clip(p, -1.0, 1.0); col = sel_run(x, g, [(p[0], p[1], w)])[0].reshape(-1)
                Dc = np.c_[D, col]; beta = np.linalg.lstsq(Dc, y, rcond=None)[0]; r = y - Dc @ beta
                return float(r @ r)
            res = minimize(neg, np.array([po, pn], float), method="Nelder-Mead", options=dict(maxfev=40, xatol=1e-2, fatol=1e-4))
            p = np.clip(res.x, -1.0, 1.0)
            if np.abs(p - np.array([po, pn])).max() > 0.02:
                specs.append(((float(p[0]), float(p[1]), w), lib.new_cost() + np.log(len(SEL_COLS)) + np.log(n), "sel_refined", [], None))
        for (po, pn, w), dsc, kind, parents, mid in specs:
            if mid is None:
                mid = lib.add_sel(po, pn, w, level="exact" if kind == "sel_grid" else "structured", status="candidate")
            e = ("sel", mid, src, gate)
            r = self._col_net(ev, e, D, y, sse_base, c["desc"] + dsc)
            if r is None:
                continue
            r.update(kind=kind, expr=e, parents=parents + _gate_parents(lib, gate), src=src); out.append(r)
        return out

    # ------------------------------------------------------------------ admission
    def _admit(self, ev, best, j, born, H, hinfo, D, y, store=True):
        lib = self.lib; kind = best["kind"]; status = "admitted" if store else "working"
        if kind == "lti_latent":
            c = best; f = c.get("fit") or KS.fit(c["blk"].upto(len(self.bidx)), H, self.cfg.gens)
            w = f["w"] / c["sd"]
            parents = sorted({p for i, sh in f["share"].items() if sh >= 0.05 for p in _meaning_mods(hinfo[i])})
            mid = lib._new(dict(kind="lti", b={i: float(v) for i, v in enumerate(w)}, a=(), level="approx", exact=False,
                                parents=parents, how="latent", gen=1 + max([lib.gen(p) for p in parents] or [0]), born=born, target=j,
                                share_knowledge=float(sum(f["share"].values())), status=status))
            e = ("lti", mid, c["src"])
            z = KS.fwd_values(c["blk"], H, self.cfg.gens) * 1.0     # forward values (standardised lift x w == raw lift x w/sd)
            ev.fwd[key(e)] = z.reshape(ev.E, ev.T); ev.cache.pop(key(e), None)
        elif kind == "sel_latent":
            c = best; f = c.get("fit") or KS.fit(c["blk"].upto(len(self.bidx)), None, (None,))
            parents = _gate_parents(lib, c["gate"])
            mid = lib.add_lats(f["w"], c["sd"], parents=parents, how="sel_latent", gen=1 + max([lib.gen(p) for p in parents] or [0]),
                               born=born, target=j, status=status)
            e = ("lats", mid, c["src"], c["gate"])
            z = KS.fwd_values(c["blk"], None, (None,))
            ev.fwd[key(e)] = z.reshape(ev.E, ev.T); ev.cache.pop(key(e), None)
        else:
            e = best["expr"]; mid = e[1]; M = lib.mods[mid]
            if M.get("status") == "candidate":
                M.update(status="admitted", parents=best["parents"], how=kind, born=born, target=j,
                         gen=1 + max([lib.gen(p) for p in best["parents"]] or [0]))
        for k in _mods_in(e):
            lib.mods[k]["usage"] += 1.0
            for p in lib.mods[k].get("parents", []) if lib.mods[k].get("how") in ("compose", "shift_edit") else []:
                lib.mods[p]["usage"] += 0.5
        self.S.setdefault(j, []).append(e)
        if store and e[0] in ("sel", "lats"):
            gname = getattr(self, "_gate_group", {}).get(key(e[3]), "base")
            self.gate_use[gname] = self.gate_use.get(gname, 0.0) + 1.0
        self.log.append(dict(event="admit", target=j, expr=repr(e), kind=kind, net=float(best["net"]), score=float(best["score"]), gain=float(best["gain"]),
                             desc=float(best["desc"]), born=born))
        self._purge_candidates()
        return e

    def _purge_candidates(self):
        used = {k for fs in self.S.values() for e in fs for k in _mods_in(e)}
        for k in [k for k, M in self.lib.mods.items() if M.get("status") == "candidate" and k not in used]:
            del self.lib.mods[k]

    # ------------------------------------------------------------------ prediction / export
    def predict_nmse(self, O, A, Ot, At, targets=None):
        ev = Ev(O, A, self.m, self.lib, use_fwd=False); et = Ev(Ot, At, self.m, self.lib, use_fwd=False)
        out = {}
        for j in (targets if targets is not None else range(self.d)):
            fs = self.S.get(j, [])
            D = np.stack([np.ones(ev.n()), ev.col(("ch", j))] + [ev.col(e) for e in fs], 1)
            Dt = np.stack([np.ones(et.n()), et.col(("ch", j))] + [et.col(e) for e in fs], 1)
            y = ev.Y[:, :, j].reshape(-1); yt = et.Y[:, :, j].reshape(-1)
            beta = np.linalg.solve(KS._ridge(D.T @ D, 1e-8), D.T @ y)
            out[j] = float(((Dt @ beta - yt) ** 2).mean() / yt.var())
        return out

    def columns(self, O, A, j):
        ev = Ev(O, A, self.m, self.lib, use_fwd=False)
        return {repr(e): ev.full(e) for e in self.S.get(j, [])}

    def export(self):
        mods = {}
        for k, M in self.lib.mods.items():
            r = {kk: v for kk, v in M.items() if kk not in ("W", "sd")}
            if M["kind"] == "lti" and M["level"] == "approx":
                r["b"] = {"n_taps": len(M["b"]), "peak": int(max(M["b"], key=lambda t: abs(M["b"][t]))) if M["b"] else None}
            elif M["kind"] == "lti":
                r["b"] = {str(t): v for t, v in M["b"].items()}
            r["provenance"] = M.get("provenance", "CORE_GENERATED")
            mods[k] = r
        return dict(structures={str(j): [repr(e) for e in fs] for j, fs in self.S.items()}, modules=_jsonable(mods),
                    events=_jsonable(self.events), n_cand=self.n_cand, n_fit=self.n_fit, gate_use=dict(self.gate_use))


# ===================================================================== helpers
def _brief(c):
    return {k: (repr(v) if k in ("src", "gate", "expr") else float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in c.items() if k in ("kind", "src", "gate", "gain", "desc", "net", "store", "score", "expr", "parents")}


def _lvl(lib, mids):
    lv = [lib.mods[m]["level"] for m in mids]
    return "approx" if "approx" in lv else ("structured" if "structured" in lv else "exact")


def _meaning_mods(m):
    return [m[1]] if m[0] in ("mod", "shift") else [m[1], m[2]]


def _mods_in(e):
    out = []
    if isinstance(e, tuple):
        if e and e[0] in ("lti", "sel", "lats") and isinstance(e[1], str):
            out.append(e[1])
        for x in e[1:]:
            if isinstance(x, tuple):
                out += _mods_in(x)
    return out


def _gate_parents(lib, g):
    """a delayed-action gate whose delay equals an exact library delay was generated by that operator."""
    if g[0] != "dly":
        return []
    for k in lib.lti_ids():
        M = lib.mods[k]
        if M["exact"] and len(M["b"]) == 1 and not M["a"] and min(M["b"]) == g[1] and M.get("status") != "candidate":
            return [k]
    return []


def _prony(w, q):
    """rational approximation of an impulse response: numerator taps at the first significant lags, q poles (LS)."""
    L = len(w); a_ = np.abs(w)
    if a_.max() < 1e-9:
        return None
    d0 = int(np.flatnonzero(a_ > 0.2 * a_.max())[0])
    t = np.arange(d0 + q + 1, L)
    if len(t) < q + 3:
        return None
    X = np.stack([w[t - i] for i in range(1, q + 1)], 1)
    a = np.linalg.lstsq(X, w[t], rcond=None)[0]
    den = np.r_[1.0, -a]
    if np.max(np.abs(np.roots(den))) >= 0.995:
        return None
    nb = q                                               # numerator taps d0 .. d0 + q - 1 by LS on the impulse
    basis = []
    for k in range(nb):
        x = np.zeros(L); x[d0 + k] = 1.0; basis.append(lfilter([1.0], den, x))
    B = np.stack(basis, 1); bc = np.linalg.lstsq(B, w, rcond=None)[0]
    return {d0 + k: float(bc[k]) for k in range(nb)}, tuple(float(x) for x in a)


def _rational_refine(x, D, y, b0, a0):
    """refine the poles of a rational operator on the data (numerator taps by least squares at fixed tap positions)."""
    taps = sorted(b0); q = len(a0)

    def cols(a):
        den = np.r_[1.0, -np.asarray(a)]
        out = []
        for t in taps:
            bv = np.zeros(t + 1); bv[t] = 1.0; out.append(lfilter(bv, den, x, axis=1).reshape(-1))
        return np.stack(out, 1)

    def sse(a):
        if np.max(np.abs(np.roots(np.r_[1.0, -np.asarray(a)]))) >= 0.995:
            return 1e300
        Dc = np.c_[D, cols(a)]; beta = np.linalg.lstsq(Dc, y, rcond=None)[0]; r = y - Dc @ beta
        return float(r @ r)
    res = minimize(sse, np.asarray(a0, float), method="Nelder-Mead", options=dict(maxfev=80, xatol=1e-4, fatol=1e-6))
    a = res.x if res.fun < sse(a0) else np.asarray(a0, float)
    if sse(a) >= 1e300:
        return None, None
    Dc = np.c_[D, cols(a)]; beta = np.linalg.lstsq(Dc, y, rcond=None)[0]
    bt = beta[D.shape[1]:]; sc = float(np.max(np.abs(bt))) + 1e-300
    return {t: float(v / sc) for t, v in zip(taps, bt)}, tuple(float(v) for v in a)


def _snap_poles(lib, a, tol=0.03):
    """reuse the denominator of a library operator if the poles agree (structure sharing)."""
    r1 = np.sort_complex(np.roots(np.r_[1.0, -np.asarray(a)]))
    for k in lib.lti_ids():
        M = lib.mods[k]
        if len(M["a"]) == len(a) and M.get("status") != "candidate" and M["level"] != "approx":
            r2 = np.sort_complex(np.roots(np.r_[1.0, -np.asarray(M["a"])]))
            if np.max(np.abs(r1 - r2)) < tol:
                return tuple(M["a"]), [k]
    return None, []


def _dedupe(xs):
    seen, out = set(), []
    for x in xs:
        k = key(x)
        if k not in seen:
            seen.add(k); out.append(x)
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x
