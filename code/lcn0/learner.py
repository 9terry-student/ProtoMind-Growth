"""NOUS-LCN-0 life learner (CORE; never imports world / evaluator code).

One context (life) = one call of LCN0.learn(O, A, ctx). The learner of the context is FORMED FROM KNOWLEDGE (PR003 prop. 1-2):
  hypothesis space  = words over units (compiled cell groups) + latch gates built from delay cells   (structure prior: schema)
  prior             = each cell's applicability mixture (branches with pooled own evidence, borrowed prior, relax)
  update            = joint likelihood over every function that uses a cell (block coordinate, closed-form nuisance)
Free-fibre proposals (fitting.propose_lti / gates) compete with knowledge words under the same Laplace evidence; abduction
proposals (knowledge word x new factors) let knowledge condition the free learner.
After joint estimation: own evidence (likelihood only, lineage = this context) is committed; tension e-values are updated;
a fired cell is DIAGNOSED by minimal relaxation (R4 borrowed prior wrong, R5/R6 edge or tie wrong within the context,
R1 scope branch / reactivation, R2 value revision, LOCAL context-variable) and only its support is re-verified.
Sleep: forward credit (Laplace evidence of the chosen structure minus the best competitor without the cell, on data
lineage-disjoint from the cell's formation) promotes hold -> live; unverified hold / unsupported borrowed cells retire;
co-used cells compile into units; schema and type templates (phi level) are refit.
Ablations (cfg.ablate): 'nojoint' (per-function private estimates pooled after the fact), 'nolineage' (borrowed beliefs and
the posterior counted as evidence), 'noctx' (single value per cell, no branches / scope), 'nocredit' (no verification:
every formed cell is live), 'notemplate'."""
import itertools, time
import numpy as np
from rkl3.algebra import NPAR, WIDTH
from . import fitting as F
from .cells import Library, gauss_logpdf, RELAX_W, ALPHA, V_FLOOR, _arr, hedge

N_TYPES = len(F.TYPES)
DMAX = 48
TOL_MERGE = {"pole": 0.03, "pair": (0.03, 0.05), "zero": 0.06, "zpair": (0.06, 0.1)}


class Config:
    def __init__(self, targets=(3, 4, 5, 6), n_src=3, m=3, max_feat=2, beam=24, top_refine=6, ablate=(), check=None,
                 max_units=14, free=True, templates=True, ctxshift=False, unit_templates=False):
        self.targets, self.n_src, self.m, self.max_feat, self.beam, self.top_refine = list(targets), n_src, m, max_feat, beam, top_refine
        self.ablate, self.check, self.max_units, self.free, self.templates = tuple(ablate), (check or (lambda: None)), max_units, free, templates
        self.ctxshift, self.unit_templates = ctxshift, unit_templates


def fvals(lib, vals, word):
    """factor list of a word [(cid, mult)] under context values vals[cid]."""
    out = []
    for cid, m in word:
        t = lib.cells[cid]["type"] if cid in lib.cells else vals[cid][0]
        v = vals[cid] if cid in lib.cells else vals[cid][1]
        f = ("delay", int(v)) if t == "delay" else (t,) + tuple(float(x) for x in v)
        out += [f] * m
    return out


def lib_shift(lib, t):
    return lib.shift_of(t)


class LCN0:
    def __init__(self, cfg, lib=None):
        self.cfg = cfg; self.lib = lib or Library(); self.log = []; self.n_eval = 0

    # ================================================================== column / score helpers
    def _col(self, ld, feat, vals):
        if feat["kind"] == "lti":
            return ld.lti(fvals(self.lib, vals, feat["word"]), feat["src"])
        gd = 0
        if feat["gate"] is not None:
            cid, m = feat["gate"]; gd = int((vals[cid] if cid in self.lib.cells else vals[cid][1])) * m
        if gd >= ld.T:
            return np.zeros((ld.E, ld.T))
        return ld.latch(fvals(self.lib, vals, feat["word"]), feat["src"], feat["g"], gd)

    def _ll(self, ld, j, feats, vals, extra=()):
        self.n_eval += 1
        cols = [self._col(ld, f, vals) for f in feats] + list(extra)
        return F.loglik(F.sse_cols(ld.base(j), ld.y(j), cols), ld.n)

    def _cells_of(self, feats):
        out = {}
        for f in feats:
            for cid, m in f["word"]:
                out[cid] = out.get(cid, 0) + m
            if f["kind"] == "latch" and f["gate"] is not None:
                out[f["gate"][0]] = out.get(f["gate"][0], 0) + f["gate"][1]
        return out

    def _type(self, cid, vals):
        return self.lib.cells[cid]["type"] if cid in self.lib.cells else vals[cid][0]

    # ================================================================== prior components per cell
    def _comps(self, cid):
        if cid not in self._comp_cache:
            ab = self.cfg.ablate
            comps = self.lib.components(cid)
            if "noctx" in ab:                        # single value: the most supported branch only
                br = [c for c in comps if c[1] != "relax"]
                comps = ([max(br, key=lambda c: c[0])] if br else []) + [c for c in comps if c[1] == "relax"]
            if "nolineage" in ab:                    # borrowed belief counted as evidence -> no relax mass beyond the claim
                comps = [(c[0] if c[1] != "relax" else np.log(1e-3), *c[1:]) for c in comps]
            self._comp_cache[cid] = comps
        return self._comp_cache[cid]

    def _prior_mean(self, cid):
        best = max([c for c in self._comps(cid) if c[1] != "relax"], key=lambda c: c[0])
        return best[3]

    def _crp(self):
        """log P(a new cell) under a Chinese-restaurant prior over cell identities (alpha = 1): new cells become more
        expensive as the library explains more uses (structure prior, phi level)."""
        n = sum(self.lib.schema.values()); return float(np.log(1.0 / (n + 1.0)))

    def _relax_delay_lp(self, d, ref):
        """relaxed delay prior: 1/2 local shift (|d - ref| <= 8) + 1/2 global uniform."""
        loc = (0.5 / 17.0) if abs(d - ref) <= 8 else 0.0
        return float(np.log(loc + 0.5 / DMAX))

    def _value_logp(self, t, v):
        """phi-level value prior of a new cell: 1/2 type template (shifted to the current context) + 1/2 uniform."""
        tm = self.lib.templates.get(t) if (self.cfg.templates and "notemplate" not in self.cfg.ablate) else None
        if tm is not None:
            return float(np.logaddexp(np.log(0.5) + gauss_logpdf(v, _arr(tm["mu"]) + self.lib.shift_of(t), np.atleast_2d(tm["C"])), np.log(0.5) + F.uniform_logp(t)))
        return F.uniform_logp(t)

    def _new_logp(self, t, v, crp=True):
        """log prior density of a NEW cell value: CRP identity + type cost + value prior."""
        lp = -np.log(N_TYPES) + (self._crp() if crp else 0.0)
        if t == "delay":
            return lp - np.log(DMAX)
        return lp + self._value_logp(t, v)

    # ================================================================== Laplace scoring of a candidate (cells refined by ML)
    def _score(self, ld, j, feats, vals, base_feats=(), refine=True):
        """returns dict(score, ll, vals, choice, J) ; vals: context values for every cell in feats (ML refined)."""
        cells = self._cells_of(feats); vals = dict(vals); fixed_cols = [self._col(ld, f, vals) for f in base_feats]
        cont = [c for c in cells if self._type(c, vals) != "delay"]
        dly = [c for c in cells if self._type(c, vals) == "delay"]
        dchoice = {}
        for cid in dly:
            vals, dchoice[cid] = self._delay_choose(ld, j, feats, vals, cid, fixed_cols)
        if refine and cont:
            vals = self._refine(ld, j, feats, vals, cont, fixed_cols)
            for cid in dly:
                vals, dchoice[cid] = self._delay_choose(ld, j, feats, vals, cid, fixed_cols, span=2)
        vals_ml = dict(vals)
        ll = self._ll(ld, j, feats, vals, fixed_cols)
        occ, choice, Js = 0.0, {}, {}
        for cid in cont:
            t = self._type(cid, vals); th = _arr(vals[cid] if cid in self.lib.cells else vals[cid][1])
            J = self._info(ld, j, feats, vals, cid, fixed_cols); Js[cid] = J
            k = len(th); sign, ldJ = np.linalg.slogdet(J); base = 0.5 * k * np.log(2 * np.pi) - 0.5 * (ldJ if sign > 0 else 50.0)
            if cid in self.lib.cells:
                best = None
                for lw, kind, bid, mu, C in self._comps(cid):
                    if kind == "relax":
                        s = lw + self._new_logp(t, th, crp=False) + np.log(N_TYPES)
                    else:
                        s = lw + gauss_logpdf(th, mu, np.atleast_2d(C) + np.linalg.inv(J))
                    if best is None or s > best[0]:
                        best = (s, kind, bid, mu, C)
                occ += base + best[0]; choice[cid] = best[1:3]
                if best[1] != "relax":                    # posterior mean for prediction (Gaussian product)
                    P = J + np.linalg.inv(np.atleast_2d(best[4])); post = np.linalg.solve(P, J @ th + np.linalg.solve(np.atleast_2d(best[4]), _arr(best[3])))
                    if F.stable(t, post):
                        vals[cid] = tuple(float(x) for x in post)
            else:
                occ += base + self._new_logp(t, th); choice[cid] = ("new", None)
        for cid, (lp, kind, bid) in dchoice.items():
            occ += lp; choice[cid] = (kind, bid)
        if self.cfg.unit_templates and self.lib.utemplates and "notemplate" not in self.cfg.ablate:
            occ += self._unit_template_bonus(feats, vals)
        nfeat = len(feats); struct = nfeat * (np.log(self.cfg.n_src) + np.log(2))
        for f in feats:
            struct += self._word_cost(f)
        ll_post = self._ll(ld, j, feats, vals, fixed_cols)
        return dict(score=ll + occ - struct, ll=ll_post, ll_ml=ll, vals=vals, vals_ml=vals_ml, choice=choice, J=Js, feats=feats)

    def _unit_template_bonus(self, feats, vals):
        """replace independent value priors of NEW cells that form a known unit signature by the unit template mixture."""
        bonus = 0.0
        for f in feats:
            new = [(c, m) for c, m in f["word"] if c not in self.lib.cells and vals[c][0] != "delay"]
            for sig, ut in self.lib.utemplates.items():
                pick = []; used = set()
                for t_ in ut["types"]:
                    cand = [c for c, m in new if vals[c][0] == t_ and c not in used]
                    if not cand:
                        pick = None; break
                    pick.append(cand[0]); used.add(cand[0])
                if not pick:
                    continue
                x = np.concatenate([_arr(vals[c][1]) - self.lib.shift_of(vals[c][0]) for c in pick])
                ind = sum(self._value_logp(vals[c][0], _arr(vals[c][1])) for c in pick)
                jnt = gauss_logpdf(x, ut["mu"], np.atleast_2d(ut["C"]))
                bonus += float(np.logaddexp(np.log(0.5) + jnt, np.log(0.5) + ind) - ind); break
        return bonus

    def _word_cost(self, f):
        """-log P(word | schema): known units by schema frequency, new cells are paid for in _new_logp."""
        sch = self.lib.schema; tot = sum(sch.values()) + len(self.lib.cells) + 1; c = 0.0
        for cid, m in f["word"]:
            if cid in self.lib.cells:
                c += -np.log((sch.get(cid, 0) + 1.0) / tot) + np.log(m)
        if f["kind"] == "latch":
            nd = sum(1 for x in self.lib.cells.values() if x["type"] == "delay" and x["status"] in ("hold", "live"))
            c += np.log(self.cfg.m) + np.log(1 + 2 * nd)
            if f["gate"] is not None and f["gate"][0] in self.lib.cells:
                c += -np.log((sch.get(f["gate"][0], 0) + 1.0) / tot)
        return c

    def _refine(self, ld, j, feats, vals, cont, fixed_cols, maxfev=160):
        from scipy.optimize import minimize
        D = ld.base(j); y = ld.y(j); n = ld.n
        th0 = np.concatenate([_arr(vals[c] if c in self.lib.cells else vals[c][1]) for c in cont])
        types = [self._type(c, vals) for c in cont]

        def put(th):
            v = dict(vals); k = 0
            for c, t in zip(cont, types):
                p = NPAR[t]; x = tuple(float(z) for z in th[k:k + p]); v[c] = x if c in self.lib.cells else (t, x); k += p
            return v

        def obj(th):
            v = put(th); k = 0
            for c, t in zip(cont, types):
                p = NPAR[t]
                if not F.stable(t, th[k:k + p]):
                    return 1e30
                k += p
            return -self._ll(ld, j, feats, v, fixed_cols)
        f0 = obj(th0)
        r = minimize(obj, th0, method="Nelder-Mead", options=dict(maxfev=maxfev, xatol=1e-5, fatol=1e-6))
        return put(r.x if r.fun < f0 else th0)

    def _info(self, ld, j, feats, vals, cid, fixed_cols, h=2e-3):
        t = self._type(cid, vals); th0 = _arr(vals[cid] if cid in self.lib.cells else vals[cid][1]); k = len(th0)

        def ll(th):
            if not F.stable(t, th):
                return np.nan
            v = dict(vals); v[cid] = tuple(th) if cid in self.lib.cells else (t, tuple(th)); return self._ll(ld, j, feats, v, fixed_cols)
        f0 = ll(th0); H = np.zeros((k, k))
        for a in range(k):
            ea = np.zeros(k); ea[a] = h
            H[a, a] = (ll(th0 + ea) - 2 * f0 + ll(th0 - ea)) / h ** 2
            for b in range(a + 1, k):
                eb = np.zeros(k); eb[b] = h
                H[a, b] = H[b, a] = (ll(th0 + ea + eb) - ll(th0 + ea - eb) - ll(th0 - ea + eb) + ll(th0 - ea - eb)) / (4 * h * h)
        J = -H
        if not np.all(np.isfinite(J)):
            J = np.eye(k) * 1.0
        w, V = np.linalg.eigh(0.5 * (J + J.T)); return (V * np.maximum(w, 1.0)) @ V.T

    def _delay_choose(self, ld, j, feats, vals, cid, fixed_cols, span=6):
        known = cid in self.lib.cells
        cur = int(vals[cid] if known else vals[cid][1]); best = None
        comps = self._comps(cid) if known else []
        cand = set(range(max(1, cur - span), cur + span + 1))
        for c in comps:
            if c[1] != "relax":
                cand.add(int(c[3]))
        for d in sorted(cand):
            v = dict(vals); v[cid] = d if known else ("delay", d)
            ll = self._ll(ld, j, feats, v, fixed_cols)
            if known:
                lp, kind, bid = None, "relax", None
                for lw, k_, b_, mu, C in comps:
                    if k_ != "relax" and int(mu) == d and (lp is None or lw > lp):
                        lp, kind, bid = lw, k_, b_
                if lp is None:
                    nr = [c for c in comps if c[1] != "relax"]
                    ref = int(max(nr, key=lambda c: c[0])[3]) if nr else d
                    lp = np.log(RELAX_W) + self._relax_delay_lp(d, ref)
            else:
                lp, kind, bid = self._new_logp("delay", d), "new", None
            if best is None or ll + lp > best[0]:
                best = (ll + lp, d, lp, kind, bid)
        v = dict(vals); v[cid] = best[1] if known else ("delay", best[1])
        return v, (best[2], best[3], best[4])

    # ================================================================== candidate generation
    def _units(self):
        """units usable in words: compiled groups + singleton cells (not retired), capped by schema use."""
        cells = [c for c in self.lib.cells.values() if c["status"] in ("hold", "live") and c["merged_into"] is None]
        cells.sort(key=lambda c: -(self.lib.schema.get(c["cid"], 0) + (2 if c["status"] == "live" else 0)))
        us = [[(c["cid"], 1)] for c in cells if c["type"] != "delay"][:self.cfg.max_units]
        for u in self.lib.units.values():
            if u["status"] == "active" and all(self.lib.cells[c]["status"] in ("hold", "live") for c, _ in u["members"]):
                us.append(list(u["members"]))
        ds = [c["cid"] for c in cells if c["type"] == "delay"][:4]
        return us, ds

    def _knowledge_cands(self, ld, j, vals, base_feats):
        us, ds = self._units()
        if not us and not ds:
            return []
        letters = [("u", i) for i in range(len(us))] + [("d", c) for c in ds]
        D = ld.base(j); y = ld.y(j); fixed = [self._col(ld, f, vals) for f in base_feats]

        def word_of(ms):
            w = {}
            for kind, x in ms:
                if kind == "u":
                    for cid, m in us[x]:
                        w[cid] = w.get(cid, 0) + m
                else:
                    w[x] = w.get(x, 0) + 1
            return sorted(w.items())
        beam = [((), None)]; scored = {}
        for level in range(4):
            nxt = []
            for ms, _ in beam:
                for L in letters:
                    ms2 = tuple(sorted(ms + (L,)))
                    for s in range(self.cfg.n_src):
                        key = (ms2, s)
                        if key in scored:
                            continue
                        f = dict(kind="lti", src=s, word=word_of(ms2), g=None, gate=None)
                        ll = self._ll(ld, j, [f], vals, fixed)
                        scored[key] = ll - self._word_cost(f); nxt.append((ms2, s, scored[key]))
            nxt.sort(key=lambda t: -t[2])
            beam = [(ms, s) for ms, s, _ in nxt[:self.cfg.beam]]
            if not beam:
                break
        # delay-shift screen: the best words with their delay cell re-estimated in this context (scope / value change)
        top = sorted(scored.items(), key=lambda kv: -kv[1])[:60]; res = []
        rl = np.log(1 / RELAX_W) - np.log(0.5 / 17 + 0.5 / DMAX)
        for (ms, s), sc in top:
            f = dict(kind="lti", src=s, word=word_of(ms), g=None, gate=None); best = sc
            dl = [c for c, _ in f["word"] if self.lib.cells[c]["type"] == "delay"]
            for cid in dl:
                for sh in (-4, -3, -2, -1, 1, 2, 3, 4):
                    v = dict(vals); v[cid] = int(vals[cid]) + sh
                    if v[cid] < 1:
                        continue
                    best = max(best, self._ll(ld, j, [f], v, fixed) - self._word_cost(f) - rl)
            res.append((best, f))
        res.sort(key=lambda t: -t[0])
        return [f for _, f in res[:self.cfg.top_refine]]

    def _latch_cands(self, ld, j, vals, base_feats):
        us, ds = self._units(); out = []
        D = ld.base(j); y = ld.y(j); fixed = [self._col(ld, f, vals) for f in base_feats]
        gates = [None] + [(c, m) for c in ds for m in (1, 2)]
        res = []
        for gate in gates:
            for g in range(self.cfg.m):
                for s in range(self.cfg.n_src):
                    for w in [[]] + [u for u in us if len(u) <= 2] + [[(c, 1)] for c in ds]:
                        f = dict(kind="latch", src=s, word=w, g=g, gate=gate)
                        res.append((self._ll(ld, j, [f], vals, fixed) - self._word_cost(f), f))
        res.sort(key=lambda t: -t[0])
        return [f for _, f in res[:3]]

    def _free_cands(self, ld, j, vals, base_feats, tmp):
        """free-fibre LTI and latch proposals; new cells get temporary ids n<k> with values (type, value)."""
        out = []
        if not base_feats:
            props = F.propose_lti(ld, j)
        else:                                     # second feature: residualised target
            props = []
        for p in props:
            for fs in F.canon_variants(p["factors"]):
                word, vals2 = self._new_word(fs, tmp, vals)
                if word is None:
                    continue
                out.append((dict(kind="lti", src=p["src"], word=word, g=None, gate=None), vals2))
        for sse, s, g, d in F.propose_gates(ld, j, top=3):
            gate = None; vals2 = dict(vals)
            if d > 0:
                tid = f"n{tmp[0]}"; tmp[0] += 1; vals2[tid] = ("delay", d); gate = (tid, 1)
            out.append((dict(kind="latch", src=s, word=[], g=g, gate=gate), vals2))
            le, h = F.latch_source_fir(ld, j, s, g, d, L=32)
            ds_ = int(np.argmax(np.abs(h)))
            if ds_ > 0 and abs(h[ds_]) > 0.5 * np.sum(np.abs(h)):           # source is (mostly) a pure delay
                tid = f"n{tmp[0]}"; tmp[0] += 1; v4 = dict(vals2); v4[tid] = ("delay", ds_)
                out.append((dict(kind="latch", src=s, word=[(tid, 1)], g=g, gate=gate), v4))
            for na, nb in ((1, 0), (1, 1), (2, 1)):
                try:
                    b, a = F.prony_impulse(h, na, nb)
                except np.linalg.LinAlgError:
                    continue
                fs = F.factorise({i: float(v) for i, v in enumerate(b) if abs(v) > 1e-12}, tuple(float(v) for v in -a[1:]))
                fs = [f for f in fs if f[0] != "delay" and F.stable(f[0], f[1:])]
                if not fs:
                    continue
                word, vals3 = self._new_word(fs, tmp, vals2)
                if word is not None:
                    out.append((dict(kind="latch", src=s, word=word, g=g, gate=gate), vals3))
        return out

    def _new_word(self, fs, tmp, vals):
        vals2 = dict(vals); word = []
        for f, m in F.groups_of(fs):
            if f[0] != "delay" and not F.stable(f[0], f[1:]):
                return None, None
            tid = f"n{tmp[0]}"; tmp[0] += 1
            vals2[tid] = (f[0], int(f[1]) if f[0] == "delay" else tuple(float(x) for x in f[1:])); word.append((tid, m))
        return word, vals2

    def _abduce_cands(self, ld, j, kc_scored, vals, tmp):
        """knowledge word x new factors: SM on the knowledge-filtered input (knowledge conditions the free learner)."""
        out = []; y = ld.y(j); D = ld.base(j)
        for r in kc_scored[:2]:
            f = r["feats"][0]
            if f["kind"] != "lti":
                continue
            u = ld.lti(fvals(self.lib, r["vals"], f["word"]), f["src"])
            beta = np.linalg.lstsq(D, y, rcond=None)[0]; w = (y - D @ beta).reshape(ld.E, ld.T)
            for na, nb in ((1, 0), (1, 1), (2, 1), (2, 2)):
                try:
                    b, a = F.sm_fit(u, w, na, nb)
                except np.linalg.LinAlgError:
                    continue
                fs = F.factorise({i: float(v) for i, v in enumerate(b) if abs(v) > 1e-12}, tuple(float(v) for v in -a[1:]))
                fs = [x for x in fs if x[0] != "delay" and F.stable(x[0], x[1:])]
                if not fs:
                    continue
                word, vals2 = self._new_word(fs, tmp, r["vals"])
                if word is None:
                    continue
                out.append((dict(kind="lti", src=f["src"], word=list(f["word"]) + word, g=None, gate=None), vals2))
        return out

    # ================================================================== one target
    def _form_target(self, ld, j, vals):
        feats_done = []; results = []; tmp = self._tmp
        base_ll = F.loglik(F.sse_cols(ld.base(j), ld.y(j), []), ld.n); cur = base_ll
        for k in range(self.cfg.max_feat):
            self.cfg.check()
            cands = []
            for f in self._knowledge_cands(ld, j, vals, feats_done):
                cands.append(("knowledge", f, vals))
            for f in self._latch_cands(ld, j, vals, feats_done):
                cands.append(("knowledge_latch", f, vals))
            scored = []
            for kind, f, v in cands:
                r = self._score(ld, j, feats_done + [f], v, refine=True); r["kind"] = kind; scored.append(r)
            scored.sort(key=lambda r: -r["score"])
            if k == 0 and self.lib.cells:
                for f, v in self._abduce_cands(ld, j, scored, vals, tmp):
                    r = self._score(ld, j, [f], v); r["kind"] = "abduction"; scored.append(r)
            if self.cfg.free and k == 0:
                for f, v in self._free_cands(ld, j, vals, feats_done, tmp):
                    r = self._score(ld, j, [f], v); r["kind"] = "free"; scored.append(r)
            if not scored:
                break
            scored.sort(key=lambda r: -r["score"])
            best = scored[0]
            ref = cur if k == 0 else results[-1]["score"] + np.log(1 / ALPHA)
            if best["score"] <= ref:
                break
            if k > 0 and not self._cv_gain(ld, j, results[-1], best):
                break
            results.append(best); feats_done = best["feats"]; vals = {**vals, **{c: best["vals"][c] for c in self._cells_of(best["feats"])}}
            self._cands[j] = scored
        return results[-1] if results else None, base_ll

    def _cv_gain(self, ld, j, r1, r2):
        """episode-split forward check of an extra feature: nuisance fitted on one episode half, scored on the other."""
        if ld.E < 2:
            return True
        y = ld.y(j).reshape(ld.E, ld.T); D = ld.base(j).reshape(ld.E, ld.T, -1); tot = 0.0
        cols = {}
        for key, r in (("a", r1), ("b", r2)):
            cols[key] = np.stack([self._col(ld, f, r["vals_ml"]) for f in r["feats"]], 2)
        for tr, te in ((slice(0, ld.E // 2), slice(ld.E // 2, ld.E)), (slice(ld.E // 2, ld.E), slice(0, ld.E // 2))):
            for key, sgn in (("a", 1.0), ("b", -1.0)):
                M = np.concatenate([D, cols[key]], 2); Mtr = M[tr].reshape(-1, M.shape[2]); Mte = M[te].reshape(-1, M.shape[2])
                beta = np.linalg.lstsq(Mtr, y[tr].reshape(-1), rcond=None)[0]; e = y[te].reshape(-1) - Mte @ beta
                tot += sgn * 0.5 * len(e) * np.log(float(e @ e) / len(e))
        return tot > 0

    # ================================================================== a life
    def learn(self, O, A, ctx, lineage=None):
        if not self.cfg.ctxshift or "noctxshift" in self.cfg.ablate:
            return self._learn(O, A, ctx, lineage)
        import copy as _cp
        snap = _cp.deepcopy(self.lib); self.lib.cur_shift = {}
        rec = self._learn(O, A, ctx, lineage)
        sh = self._estimate_shift(ctx)
        if not sh:
            rec["shift"] = {}; return rec
        n_eval = self.n_eval; self.lib = snap; self.lib.cur_shift = sh; self.lib.shifts[ctx] = {k: list(map(float, v)) for k, v in sh.items()}
        self.log = self.log[:-1]
        rec2 = self._learn(O, A, ctx, lineage); rec2["shift"] = self.lib.shifts[ctx]; rec2["pass1_targets"] = rec["targets"]
        self.lib.cur_shift = {}
        return rec2

    def _estimate_shift(self, ctx):
        """per-type context shift from OLD cells used in this context: own ML estimate minus their base reference
        (J-weighted); kept only if the Laplace evidence favours a shift over none (+ log 1/alpha)."""
        lib = self.lib; users = self._users(); acc = {}
        for cid in users:
            c = lib.cells[cid]; t = c["type"]
            if t == "delay" or c["born"] == ctx or cid not in self.vals_ml or cid not in self._comp_cache:
                continue
            br = [x for x in self._comp_cache[cid] if x[1] == "branch"]          # references BEFORE this context
            if not br:
                continue
            _, _, _, mu, C = max(br, key=lambda x: x[0])
            J = np.zeros((NPAR[t], NPAR[t]))
            for j in users[cid]:
                J += self._info(self.ld, j, self.S[j], self.vals_ml, cid, [])
            acc.setdefault(t, []).append((_arr(self.vals_ml[cid]) - _arr(mu), np.linalg.inv(J) + np.atleast_2d(C)))
        out = {}
        for t, xs in acc.items():
            if len(xs) < 2:                       # a shared context effect needs >= 2 cells that agree (else identity change)
                continue
            dd = np.stack([d for d, _ in xs]); med = np.median(dd, 0)
            inl = [(d, V) for d, V in xs if np.all(np.abs(d - med) <= 3 * np.sqrt(np.diag(V)) + 0.02)]
            if len(inl) < 2:
                continue
            P = sum(np.linalg.inv(V) for _, V in inl); s_ = np.linalg.solve(P, sum(np.linalg.inv(V) @ d for d, V in inl))
            ll1 = sum(gauss_logpdf(d, s_, V) for d, V in inl); ll0 = sum(gauss_logpdf(d, np.zeros_like(d), V) for d, V in inl)
            if ll1 - ll0 - 0.5 * len(s_) * np.log(len(inl) * 64.0) > np.log(1 / ALPHA):
                out[t] = s_
        return out

    def _learn(self, O, A, ctx, lineage=None, final=True):
        t0 = time.process_time()
        lib = self.lib; ld = F.LifeData(O, A, self.cfg.n_src, self.cfg.m); self._tmp = [0]; self._cands = {}; self._comp_cache = {}
        vals = {}
        for cid in lib.cells:
            if lib.cells[cid]["status"] in ("hold", "live"):
                mu = self._prior_mean(cid)
                vals[cid] = int(mu) if lib.cells[cid]["type"] == "delay" else tuple(float(x) for x in _arr(mu))
        self.S = {}; rec = dict(ctx=ctx, targets={}, events=[]); self._ctx = ctx; vml = {}
        for j in self.cfg.targets:
            best, base_ll = self._form_target(ld, j, vals)
            if best is None:
                self.S[j] = []; rec["targets"][j] = dict(kind="none"); continue
            # materialise new cells (HOLD)
            feats = best["feats"]; ren = {}
            for cid in list(self._cells_of(feats)):
                if cid not in lib.cells:
                    t, v = best["vals_ml"][cid]
                    ren[cid] = lib.new_cell(t, [v] if t == "delay" else v, ctx, how=best["kind"])
                    vals[ren[cid]] = int(v) if t == "delay" else tuple(v); vml[ren[cid]] = vals[ren[cid]]
            feats = [self._rename(f, ren) for f in feats]
            for cid in self._cells_of(feats):
                if cid in lib.cells and cid in best["vals"]:
                    vals[cid] = best["vals"][cid]
                    vml.setdefault(cid, best["vals_ml"][cid])
            self.S[j] = feats
            rec["targets"][j] = dict(kind=best["kind"], score=best["score"], base=base_ll, ll=best["ll"],
                                     choice={ren.get(c, c): list(v) if isinstance(v, tuple) else v for c, v in best["choice"].items()})
        self.vals_ml = vml; self.ld = ld
        self._joint(ld, vml, rec)
        self._tie_new(ld, rec, ctx)
        if not final:
            return rec
        self._commit_and_tension(ld, ctx, rec, lineage or dict(ctx=ctx))
        self._sleep(ctx, rec)
        lib.n_ctx += 1; rec["cpu_s"] = time.process_time() - t0; rec["n_eval"] = self.n_eval
        self.log.append(rec); return rec

    def _power(self, f, a, b, m):
        f = dict(f); w = {}
        for c, k in f["word"]:
            c2, k2 = (b, k * m) if c == a else (c, k); w[c2] = w.get(c2, 0) + k2
        f["word"] = sorted(w.items())
        if f.get("gate") is not None and f["gate"][0] == a:
            f["gate"] = (b, f["gate"][1] * m)
        return f

    def _rename(self, f, ren):
        f = dict(f); f["word"] = [(ren.get(c, c), m) for c, m in f["word"]]
        if f.get("gate") is not None:
            f["gate"] = (ren.get(f["gate"][0], f["gate"][0]), f["gate"][1])
        return f

    # ================================================================== joint estimation over functions (joint explanation)
    def _users(self):
        u = {}
        for j, feats in self.S.items():
            for cid, m in self._cells_of(feats).items():
                u.setdefault(cid, []).append(j)
        return u

    def _joint(self, ld, vals, rec, sweeps=2):
        if "nojoint" in self.cfg.ablate:
            return
        from scipy.optimize import minimize
        users = self._users()
        for _ in range(sweeps):
            for cid, js in users.items():
                if len(js) < 2:
                    continue
                t = self.lib.cells[cid]["type"]
                if t == "delay":
                    cur = vals[cid]; best = None
                    for d in range(max(1, cur - 3), cur + 4):
                        v = dict(vals); v[cid] = d; s = sum(self._ll(ld, j, self.S[j], v) for j in js)
                        if best is None or s > best[0]:
                            best = (s, d)
                    vals[cid] = best[1]; continue
                th0 = _arr(vals[cid])

                def obj(th):
                    if not F.stable(t, th):
                        return 1e30
                    v = dict(vals); v[cid] = tuple(th); return -sum(self._ll(ld, j, self.S[j], v) for j in js)
                r = minimize(obj, th0, method="Nelder-Mead", options=dict(maxfev=100, xatol=1e-5, fatol=1e-6))
                if r.fun < obj(th0):
                    vals[cid] = tuple(float(x) for x in r.x)
        rec["joint_cells"] = [c for c, js in users.items() if len(js) >= 2]

    def _tie_new(self, ld, rec, ctx):
        """within-context identity hypotheses: two same-type cells used by different functions with compatible values are
        tied if the Laplace evidence favours one cell (joint explanation). Identity status: value-tied, single context."""
        if "nojoint" in self.cfg.ablate:
            return
        lib = self.lib; vals = self.vals_ml; users = self._users(); ties = []
        dl = [c for c in users if lib.cells[c]["type"] == "delay"]
        for a, b in itertools.combinations(dl, 2):
            ca, cb = lib.cells[a], lib.cells[b]
            if ca["merged_into"] or cb["merged_into"] or (ca["born"] != ctx and cb["born"] != ctx) or int(vals[a]) != int(vals[b]):
                continue
            keep, drop = (a, b) if ca["born"] <= cb["born"] else (b, a)
            for j in users[drop]:
                self.S[j] = [self._rename(f, {drop: keep}) for f in self.S[j]]
            lib.cells[drop]["merged_into"] = keep; lib.cells[drop]["status"] = "retired"; ties.append(dict(keep=keep, drop=drop, d_ll=0.0))
        users = self._users()
        # delay powers: d_a = m * d_b (m = 2, 3) -> a is re-expressed as b^m (one cell fewer, same likelihood)
        dl = [c for c in users if lib.cells[c]["type"] == "delay" and not lib.cells[c]["merged_into"]]
        for a in dl:
            for b in dl:
                if a == b or lib.cells[a]["merged_into"] or lib.cells[b]["merged_into"] or lib.cells[a]["born"] != ctx:
                    continue
                da, db = int(vals[a]), int(vals[b])
                if db > 0 and da % db == 0 and da // db in (2, 3):
                    m = da // db
                    for j in users[a]:
                        self.S[j] = [self._power(f, a, b, m) for f in self.S[j]]
                    lib.cells[a]["merged_into"] = b; lib.cells[a]["status"] = "retired"; ties.append(dict(keep=b, drop=a, power=m))
        users = self._users()
        cids = [c for c in users if lib.cells[c]["born"] == ctx and lib.cells[c]["type"] != "delay"]
        cids += [c for c in users if lib.cells[c]["born"] != ctx and lib.cells[c]["type"] != "delay"]
        for a, b in itertools.combinations(cids, 2):
            ca, cb = lib.cells[a], lib.cells[b]
            if ca["type"] != cb["type"] or ca["merged_into"] or cb["merged_into"] or (ca["born"] != ctx and cb["born"] != ctx):
                continue
            va, vb = _arr(vals[a]), _arr(vals[b]); t = ca["type"]
            tol = np.atleast_1d(TOL_MERGE[t]) * 2
            if np.any(np.abs(va - vb) > tol):
                continue
            keep, drop = (a, b) if ca["born"] <= cb["born"] else (b, a)
            js = sorted(set(users[a]) | set(users[b]))
            ll_sep = sum(self._ll(ld, j, self.S[j], vals) for j in js)
            S2 = {j: [self._rename(f, {drop: keep}) for f in self.S[j]] for j in js}
            from scipy.optimize import minimize
            th0 = _arr(vals[keep])

            def obj(th):
                if not F.stable(t, th):
                    return 1e30
                v = dict(vals); v[keep] = tuple(th); return -sum(self._ll(ld, j, S2[j], v) for j in js)
            r = minimize(obj, th0, method="Nelder-Mead", options=dict(maxfev=100))
            ll_tie = -r.fun; k = NPAR[t]
            saving = k * 0.5 * np.log(ld.n) + np.log(N_TYPES)          # one cell fewer (BIC-scale Occam saving)
            if ll_tie - ll_sep + saving > 0:
                for j in js:
                    self.S[j] = S2[j]
                vals[keep] = tuple(float(x) for x in r.x); lib.cells[drop]["merged_into"] = keep; lib.cells[drop]["status"] = "retired"
                ties.append(dict(keep=keep, drop=drop, d_ll=ll_tie - ll_sep)); users = self._users()
        rec["ties"] = ties
        if ties:
            self._joint(ld, vals, rec)

    # ================================================================== evidence commit, tension, diagnosis
    def _commit_and_tension(self, ld, ctx, rec, lineage):
        lib = self.lib; vals = self.vals_ml; users = self._users(); rec["commits"] = {}
        post = dict(vals); stats = {}
        for cid, js in users.items():                 # own (likelihood-only) statistics of this context
            c = lib.cells[cid]; t = c["type"]
            if t == "delay":
                ll = {}; cur = int(vals[cid]); rng_ = set(range(max(1, cur - 8), cur + 9))
                for b in c["branches"]:
                    rng_.add(int(b["d"]))
                if c["borrowed"] is not None:
                    rng_.add(int(c["borrowed"]["mu"][0]))
                for d in sorted(rng_):
                    v = dict(vals); v[cid] = d; ll[str(d)] = float(sum(self._ll(ld, j, self.S[j], v) for j in js))
                stats[cid] = ([int(max(ll, key=ll.get))], None, ll)
                lp = {}
                for lw, kind, bid, mu, C in self._comps(cid):
                    if kind != "relax":
                        lp[str(int(mu))] = max(lp.get(str(int(mu)), -1e9), lw)
                refd = int(max(lp, key=lp.get)) if lp else cur
                post[cid] = int(max(ll, key=lambda d: ll[d] + lp.get(d, np.log(RELAX_W) + self._relax_delay_lp(int(d), refd))))
            else:
                est = _arr(vals[cid]); J = np.zeros((len(est), len(est)))
                for j in js:
                    J += self._info(ld, j, self.S[j], vals, cid, [])
                stats[cid] = (est, J, None)
                if c["born"] != ctx or c["borrowed"] is not None:
                    best = None
                    for lw, kind, bid, mu, C in self._comps(cid):
                        s = lw + (self._new_logp(t, est, crp=False) + np.log(N_TYPES) if kind == "relax" else gauss_logpdf(est, mu, np.atleast_2d(C) + np.linalg.inv(J)))
                        if best is None or s > best[0]:
                            best = (s, kind, mu, C)
                    if best[1] != "relax":
                        P = J + np.linalg.inv(np.atleast_2d(best[3])); pm = np.linalg.solve(P, J @ est + np.linalg.solve(np.atleast_2d(best[3]), _arr(best[2])))
                        if F.stable(t, pm):
                            post[cid] = tuple(float(x) for x in pm)
        self.vals = post
        for cid, js in users.items():
            c = lib.cells[cid]; t = c["type"]; c["uses"] += 1; c["last_used"] = ctx
            est, info, ll = stats[cid]
            if "nolineage" in self.cfg.ablate and t != "delay":       # ablation: the posterior is committed as evidence
                comps = [x for x in self._comps(cid) if x[1] != "relax"]
                if comps and (c["born"] != ctx):
                    C = np.atleast_2d(max(comps, key=lambda x: x[0])[4]); info = info + np.linalg.inv(C); est = _arr(post[cid])
            branch, kind = self._assign_branch(cid, est, info, ll)
            # tension against the reference branch (before adding this context)
            le = 0.0
            if c["branches"] and branch is not None:
                le = lib.tension(cid, branch, est, info, ll)
            elif c["borrowed"] is not None and not lib.has_own(cid):
                le = self._tension_borrowed(cid, est, info, ll)
            key = str(branch)
            c["e_log"][key] = c["e_log"].get(key, 0.0) + le
            fired = c["e_log"][key] >= np.log(1 / ALPHA)
            rec["commits"][cid] = dict(est=[float(x) for x in _arr(est)], branch=branch, kind=kind, e_log=c["e_log"][key], le=le, funcs=js)
            if fired:
                self._diagnose(cid, est, info, ll, js, ctx, branch, rec)
            else:
                own = "nolineage" not in self.cfg.ablate
                if not own and c["borrowed"] is not None and not lib.has_own(cid):   # ablation: borrowed counted as evidence
                    lib.commit(cid, -1, 0, c["borrowed"]["mu"], np.linalg.inv(np.atleast_2d(c["borrowed"]["V"])) if t != "delay" else None,
                               [], dict(ctx="borrowed"), own=True, ll={str(int(c["borrowed"]["mu"][0])): 0.0} if t == "delay" else None)
                    branch = 0
                lib.commit(cid, ctx, branch if branch is not None else self._next_bid(cid), est, info, js, lineage, own=True, ll=ll)

    def _next_bid(self, cid):
        bs = [b["bid"] for b in self.lib.cells[cid]["branches"]]
        return (max(bs) + 1) if bs else 0

    def _assign_branch(self, cid, est, info, ll):
        """branch of this context = the existing branch with the highest predictive density (reactivation if not the most
        recent), or None for a cell with no own evidence yet."""
        c = self.lib.cells[cid]
        if not c["branches"]:
            return None, "first"
        if "noctx" in self.cfg.ablate:
            return c["branches"][0]["bid"], "single"
        best = None
        for b in c["branches"]:
            if c["type"] == "delay":
                s = ll.get(str(int(b["d"])), -1e18)
            else:
                k = len(est); S = np.linalg.inv(info + 1e-9 * np.eye(k))
                s = gauss_logpdf(_arr(est) - lib_shift(self.lib, c["type"]), b["mu"], S + np.atleast_2d(b["V"]) + np.diag(_arr(b["psi"])) + np.diag([V_FLOOR[c["type"]]] * k))
            if best is None or s > best[0]:
                best = (s, b["bid"])
        last = max(c["branches"], key=lambda b: max(b["ctxs"]))["bid"]
        return best[1], ("reactivate" if best[1] != last else "same")

    def _tension_borrowed(self, cid, est, info, ll):
        c = self.lib.cells[cid]; bw = c["borrowed"]
        if c["type"] == "delay":
            ref = str(int(bw["mu"][0]))
            if ll is None or ref not in ll:
                return hedge(10.0)
            alt = [v for d, v in ll.items() if d != ref]; m = max(alt)
            return hedge(float(m + np.log(np.mean(np.exp(np.array(alt) - m))) - ll[ref]))
        k = len(est); S = np.linalg.inv(info + 1e-9 * np.eye(k)); R = S + np.atleast_2d(bw["V"])
        T = np.diag(np.array(F.TAU_ALT[c["type"]]) ** 2)
        return hedge(gauss_logpdf(est, bw["mu"], R + T) - gauss_logpdf(est, bw["mu"], R))

    def _diagnose(self, cid, est, info, ll, js, ctx, branch, rec):
        """minimal relaxation for a fired cell (PR003-02 sec. 5.3), computed from stored information-form statistics."""
        lib = self.lib; c = lib.cells[cid]; t = c["type"]; ev = dict(cell=cid, type=t, ctx=ctx, funcs=js)
        k = 1 if t == "delay" else NPAR[t]
        if not lib.has_own(cid) and "nolineage" not in self.cfg.ablate:
            # R4: the borrowed prior is wrong; own evidence replaces it (prior is not evidence)
            ev["relax"] = "R4_drop_borrowed"; c["borrowed_dropped"] = c["borrowed"]; c["borrowed"] = None
            lib.commit(cid, ctx, 0, est, info, js, dict(ctx=ctx), own=True, ll=ll)
            dup = self._duplicate_of(cid)
            if dup:
                self._merge(cid, dup, ctx); ev["merged_into"] = dup
        elif self._reassign(cid, est, js, ctx, ev):
            pass
        else:
            # within-context: do the functions agree? (R5 / R6)
            split = self._function_split(cid, js) if len(js) >= 2 and t != "delay" else None
            if split:
                ev["relax"] = split["relax"]; ev["moved"] = split["moved"]
                lib.commit(cid, ctx, branch, est, info, split["keep"], dict(ctx=ctx), own=True, ll=ll)
            else:
                ev.update(self._context_relax(cid, est, info, ll, js, ctx, branch))
        c["e_log"] = {}; c["history"].append(ev); rec["events"].append(ev)

    def _reassign(self, cid, est, js, ctx, ev):
        """R5 (edge): the context estimate of a fired cell coincides with ANOTHER existing cell -> the functions should use that
        cell (identity resolution); no evidence is committed to the fired cell."""
        lib = self.lib; t = lib.cells[cid]["type"]
        for o in lib.cells.values():
            if o["cid"] == cid or o["type"] != t or o["status"] == "retired" or o["merged_into"] or not o["branches"]:
                continue
            for b in o["branches"]:
                hit = int(b["d"]) == int(est[0]) if t == "delay" else bool(np.all(np.abs(_arr(b["mu"]) - _arr(est)) <= np.atleast_1d(TOL_MERGE[t])))
                if hit:
                    for j in js:
                        self.S[j] = [self._rename(f, {cid: o["cid"]}) for f in self.S[j]]
                    self.vals[o["cid"]] = self.vals.get(cid); self.vals_ml[o["cid"]] = self.vals_ml.get(cid)
                    ev["relax"] = "R5_reassign"; ev["to"] = o["cid"]; return True
        return False

    def _context_relax(self, cid, est, info, ll, js, ctx, branch):
        """SAME (R2 value revision) vs BRANCH (R1 scope) vs REACT (other branch) vs LOCAL (context-variable)."""
        lib = self.lib; c = lib.cells[cid]; t = c["type"]
        if "noctx" in self.cfg.ablate:
            lib.commit(cid, ctx, branch, est, info, js, dict(ctx=ctx), own=True, ll=ll); return dict(relax="R2_revise_single")
        bl = [x for x in c["branches"] if x["bid"] == branch]
        if not bl:                                          # no own reference yet (e.g. nolineage ablation): first evidence (erratum E-01)
            nb = self._next_bid(cid); lib.commit(cid, ctx, nb, est, info, js, dict(ctx=ctx), own=True, ll=ll); return dict(relax="first_context")
        b = bl[0]
        ctxs_b = [e for e in c["ledger"] if e["own"] and e["branch"] == branch]
        if t == "delay":
            d_new = int(est[0]); d_old = int(b["d"])
            pooled_same = sum(e["ll"].get(str(d_new), -1e9) for e in ctxs_b) if all(e["ll"] for e in ctxs_b) else -1e9
            pooled_old = sum(e["ll"].get(str(d_old), 0.0) for e in ctxs_b)
            if pooled_same >= pooled_old - np.log(1 / ALPHA):          # old contexts also accept the new value -> revision
                lib.commit(cid, ctx, branch, est, info, js, dict(ctx=ctx), own=True, ll=ll); return dict(relax="R2_revise", old=d_old, new=d_new)
            nb = self._next_bid(cid); lib.commit(cid, ctx, nb, est, info, js, dict(ctx=ctx), own=True, ll=ll)
            return dict(relax="R1_branch", old=d_old, new=d_new, bid=nb)
        k = NPAR[t]; ests = [lib.base_est(e, t) for e in ctxs_b]; Js = [np.atleast_2d(e["J"]) for e in ctxs_b]
        x_new = _arr(est) - lib.shift_of(t); J_new = np.atleast_2d(info)
        # SAME: one value for all contexts of the branch (ML pooled)
        allx, allJ = ests + [x_new], Js + [J_new]
        P = sum(allJ); mu_all = np.linalg.solve(P, sum(J @ x for J, x in zip(allJ, allx)))
        ll_same = sum(gauss_logpdf(x, mu_all, np.linalg.inv(J)) for J, x in zip(allJ, allx))
        P0 = sum(Js); mu0 = np.linalg.solve(P0, sum(J @ x for J, x in zip(Js, ests)))
        ll_branch = sum(gauss_logpdf(x, mu0, np.linalg.inv(J)) for J, x in zip(Js, ests)) + gauss_logpdf(x_new, x_new, np.linalg.inv(J_new))
        pen = k * 0.5 * np.log(64.0) + np.log(2.0)                      # a new branch value (Occam) + branch choice
        # LOCAL: >= 3 contexts all mutually inconsistent -> context-variable cell (psi large)
        n_ctx = len(allx)
        if n_ctx >= 3:
            psi = np.var(np.stack(allx), axis=0) + 1e-9
            ll_local = sum(gauss_logpdf(x, np.mean(allx, 0), np.linalg.inv(J) + np.diag(psi)) for J, x in zip(allJ, allx))
        else:
            ll_local = -1e18
        opts = dict(SAME=ll_same, BRANCH=ll_branch - pen, LOCAL=ll_local - k * 0.5 * np.log(64.0))
        ch = max(opts, key=opts.get)
        if ch == "SAME":
            lib.commit(cid, ctx, branch, est, info, js, dict(ctx=ctx), own=True, ll=ll)
            return dict(relax="R2_revise", old=list(map(float, mu0)), new=list(map(float, mu_all)), opts={k_: float(v) for k_, v in opts.items()})
        if ch == "LOCAL":
            c["scope"] = "local"; lib.commit(cid, ctx, branch, est, info, js, dict(ctx=ctx), own=True, ll=ll)
            return dict(relax="LOCAL_context_variable", opts={k_: float(v) for k_, v in opts.items()})
        nb = self._next_bid(cid); lib.commit(cid, ctx, nb, est, info, js, dict(ctx=ctx), own=True, ll=ll)
        return dict(relax="R1_branch", old=list(map(float, mu0)), new=list(map(float, x_new)), bid=nb, opts={k_: float(v) for k_, v in opts.items()})

    def _function_split(self, cid, js):
        """per-function own estimates of the cell in this context; heterogeneous -> untie the deviating functions."""
        lib = self.lib; vals = self.vals_ml; t = lib.cells[cid]["type"]; ests = {}
        from scipy.optimize import minimize
        for j in js:
            th0 = _arr(vals[cid])

            def obj(th, j=j):
                if not F.stable(t, th):
                    return 1e30
                v = dict(vals); v[cid] = tuple(th); return -self._ll(self.ld, j, self.S[j], v)
            r = minimize(obj, th0, method="Nelder-Mead", options=dict(maxfev=80))
            v = dict(vals); v[cid] = tuple(r.x); ests[j] = (_arr(r.x), self._info(self.ld, j, self.S[j], v, cid, []))
        P = sum(J for _, J in ests.values()); mu = np.linalg.solve(P, sum(J @ x for x, J in ests.values()))
        chi = {j: float((x - mu) @ J @ (x - mu)) for j, (x, J) in ests.items()}
        from scipy.stats import chi2
        if sum(chi.values()) < chi2.ppf(1 - ALPHA, NPAR[t] * (len(js) - 1)):
            return None
        ref = _arr(self._prior_mean(cid)) if lib.cells[cid]["branches"] else mu
        keep = [j for j, (x, J) in ests.items() if float((x - ref) @ J @ (x - ref)) < chi2.ppf(1 - ALPHA, NPAR[t])]
        moved = [j for j in js if j not in keep]
        if not keep or not moved:
            return None
        nc = lib.new_cell(t, list(np.mean([ests[j][0] for j in moved], 0)), self._ctx, how="untie", provenance="CORE_GENERATED")
        for j in moved:
            self.S[j] = [self._rename(f, {cid: nc}) for f in self.S[j]]
        v = tuple(float(x) for x in np.mean([ests[j][0] for j in moved], 0)); self.vals[nc] = v; self.vals_ml[nc] = v
        Jm = sum(ests[j][1] for j in moved)
        lib.commit(nc, self._ctx, 0, v, Jm, moved, dict(ctx=self._ctx, how="untie"), own=True)
        return dict(relax="R6_untie" if len(moved) >= 2 else "R5_edge", keep=keep, moved=moved, new_cell=nc)

    def _ctx_now(self):
        return self.lib.n_ctx

    def _duplicate_of(self, cid):
        lib = self.lib; c = lib.cells[cid]; t = c["type"]
        mine = c["branches"][-1] if c["branches"] else None
        if mine is None:
            return None
        for o in lib.cells.values():
            if o["cid"] == cid or o["type"] != t or o["status"] == "retired" or o["merged_into"]:
                continue
            for b in o["branches"]:
                if t == "delay":
                    if int(b["d"]) == int(mine["d"]):
                        return o["cid"]
                elif np.all(np.abs(_arr(b["mu"]) - _arr(mine["mu"])) <= np.atleast_1d(TOL_MERGE[t])):
                    return o["cid"]
        return None

    def _merge(self, cid, into, ctx):
        lib = self.lib; lib.cells[cid]["merged_into"] = into; lib.cells[cid]["status"] = "retired"
        for d_ in (self.vals, self.vals_ml):                 # the merged identity carries the context value (erratum E-01)
            if cid in d_ and into not in d_:
                d_[into] = d_[cid]
        for j in self.S:
            self.S[j] = [self._rename(f, {cid: into}) for f in self.S[j]]

    # ================================================================== sleep: credit, verification, retirement, units, schema
    def _sleep(self, ctx, rec):
        lib = self.lib; users = self._users(); ab = self.cfg.ablate
        # forward credit: chosen structure vs best competitor without the cell (cells formed in EARLIER contexts only)
        for j, feats in self.S.items():
            if not feats:
                continue
            earlier = [cid for cid in self._cells_of(feats) if lib.cells[cid]["born"] != ctx and lib.cells[cid]["status"] != "retired"]
            if not earlier:
                continue
            chosen = self._score(self.ld, j, feats, self.vals_ml)["score"]
            for cid in earlier:
                c = lib.cells[cid]; wo = self._without(feats, cid)
                alt = self._score(self.ld, j, wo, self.vals_ml)["score"] if wo else F.loglik(F.sse_cols(self.ld.base(j), self.ld.y(j), []), self.ld.n)
                cr = chosen - alt
                c["credits"].append(dict(ctx=ctx, func=j, credit=float(cr))); c["credit"] += float(cr)
        for c in lib.cells.values():
            if c["status"] == "retired":
                continue
            if "nocredit" in ab:
                c["status"] = "live"; continue
            ok = [x for x in c["credits"] if x["credit"] > np.log(1 / ALPHA)]
            if c["status"] == "hold" and ok and lib.has_own(c["cid"]):
                c["status"] = "live"; rec["events"].append(dict(event="promote", cell=c["cid"], ctx=ctx))
            if c["status"] == "hold" and ctx - c["born"] >= 2 and not ok:
                c["status"] = "retired"; rec["events"].append(dict(event="retire_unverified", cell=c["cid"], ctx=ctx, borrowed=c["borrowed"] is not None))
        # schema (phi-level structure prior): unit usage counts
        for cid in users:
            lib.schema[cid] = lib.schema.get(cid, 0) + 1
        # compile co-used groups into units: same functions, same multiplicity ratio, >= 2 uses overall
        self._compile(ctx, rec)
        # type templates (phi-level parameter prior) over live cells
        tm = {}
        for c in lib.cells.values():
            if c["status"] == "live" and c["type"] != "delay" and c["branches"]:
                for b in c["branches"]:
                    tm.setdefault(c["type"], []).append(_arr(b["mu"]))
        lib.templates = {t: dict(mu=np.mean(v, 0).tolist(), C=(np.cov(np.stack(v).T) + np.eye(len(v[0])) * 1e-3).tolist() if len(v) >= 2 else (np.eye(len(v[0])) * 0.01).tolist(), n=len(v))
                         for t, v in tm.items() if len(v) >= 2}
        if self.cfg.unit_templates:
            ut = {}
            for u in lib.units.values():
                mem = [lib.cells[c] for c, _ in u["members"]]
                if u["status"] != "active" or any(m["status"] != "live" or not m["branches"] or m["type"] == "delay" for m in mem):
                    continue
                order = sorted(range(len(mem)), key=lambda i: mem[i]["type"])
                sig = tuple(mem[i]["type"] for i in order)
                x = np.concatenate([_arr(max(mem[i]["branches"], key=lambda b: len(b["ctxs"]))["mu"]) for i in order])
                ut.setdefault(sig, []).append(x)
            lib.utemplates = {sig: dict(types=list(sig), mu=np.mean(v, 0).tolist(), C=(np.cov(np.stack(v).T) + np.eye(len(v[0])) * 2e-4).tolist(), n=len(v))
                              for sig, v in ut.items() if len(v) >= 3}

    def _without(self, feats, cid):
        """counterfactual structure: the cell removed (word factor dropped, gate cleared, empty feature dropped)."""
        out = []
        for f in feats:
            g = dict(f); g["word"] = [(c, m) for c, m in f["word"] if c != cid]
            if g.get("gate") is not None and g["gate"][0] == cid:
                g["gate"] = None
            if g["kind"] == "lti" and not g["word"] and f["word"]:
                continue
            out.append(g)
        return out

    def _compile(self, ctx, rec):
        lib = self.lib; hist = lib.__dict__.setdefault("cooc", {})
        for j, feats in self.S.items():
            for f in feats:
                w = tuple(sorted((c, m) for c, m in f["word"] if lib.cells[c]["type"] != "delay"))
                if len(w) >= 2:
                    hist[w] = hist.get(w, 0) + 1
        # a pair (a, b) is compiled if it always co-occurs with a fixed multiplicity ratio and co-occurred >= 2 times
        pairs = {}
        for w, n in hist.items():
            for (a, ma), (b, mb) in itertools.combinations(w, 2):
                pairs.setdefault((a, b), []).append((ma, mb, n))
        for (a, b), occ in pairs.items():
            tot = sum(n for _, _, n in occ)
            ratios = {round(ma / mb, 3) for ma, mb, _ in occ}
            if tot < 2 or len(ratios) != 1:
                continue
            use_a = sum(n for w, n in hist.items() if any(c == a for c, _ in w))
            use_b = sum(n for w, n in hist.items() if any(c == b for c, _ in w))
            if use_a == tot and use_b == tot and lib.cells[a]["status"] != "retired" and lib.cells[b]["status"] != "retired":
                ma, mb, _ = occ[0]; g = np.gcd(ma, mb)
                n0 = len(lib.units); uid = lib.add_unit([(a, ma // g), (b, mb // g)], ctx, how="compile")
                if len(lib.units) > n0:
                    rec["events"].append(dict(event="compile", cell=uid, members=[a, b]))

    # ================================================================== prediction
    def predict_nmse(self, O, A, Ot, At):
        ld = F.LifeData(O, A, self.cfg.n_src, self.cfg.m); lt = F.LifeData(Ot, At, self.cfg.n_src, self.cfg.m); out = {}
        for j in self.cfg.targets:
            feats = self.S.get(j, []); y = ld.y(j); yt = lt.y(j)
            D = np.c_[ld.base(j)] if not feats else np.c_[ld.base(j), np.stack([self._col(ld, f, self.vals).reshape(-1) for f in feats], 1)]
            Dt = np.c_[lt.base(j)] if not feats else np.c_[lt.base(j), np.stack([self._col(lt, f, self.vals).reshape(-1) for f in feats], 1)]
            beta = np.linalg.lstsq(D, y, rcond=None)[0]; out[j] = float(((Dt @ beta - yt) ** 2).mean() / yt.var())
        return out

    def structures(self):
        lib = self.lib; out = {}
        for j, feats in self.S.items():
            fs = []
            for f in feats:
                fs.append(dict(kind=f["kind"], src=f["src"], g=f["g"], gate=list(f["gate"]) if f["gate"] else None,
                               word=[(c, m, lib.cells[c]["type"], [float(x) for x in _arr(self.vals[c])]) for c, m in f["word"]],
                               gate_val=int(self.vals[f["gate"][0]]) if f["gate"] else 0))
            out[str(j)] = fs
        return out
