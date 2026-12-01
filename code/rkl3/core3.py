"""RKL-3: Knowledge-Algebra Learner (R013). CORE module: never imports world / evaluator / experiment code.

RKL-2 (R012) showed that the CONTENT of stored operators shortens later learning at a fixed span, but its library is a flat
list: natural chains stored monolithic composites (D.K.K, K.R) whose shared factors were never formed, so content could not
recombine (L: carry/fresh 1.09), and wrong content hurt at n=1 (rand/fresh 2.1). RKL-3 makes the knowledge SYSTEM itself
an object of learning:
  1. Knowledge algebra (algebra.py): operators are words over CONCEPTS (factors with uncertainty, immutable id, monotone
     revisions, Hold / active / historical / retired). Words reference concepts LIVE, so revising one concept re-computes
     every dependent word (falsification propagation through the dependency DAG), while historical revisions are kept.
  2. Generative schema (schema.py): a grammar over concept words learned from the stored words. It proposes words that were
     never stored (new combinations) before the data are seen: KSE knowledge directions, structural description lengths.
  3. In-loop factorisation moves (this file): (a) WORD candidates (schema words, by posterior share and by cosine);
     (b) ABDUCTION: the posterior kernel is divided by a known word (deconvolution) and the remainder is fitted as NEW factors
     (delay / pole / pair / zero), refined on the data with the known part fixed -> known knowledge + one new concept;
     (c) RKL-2 monolithic forms remain available. All compete in one storage-aware sequential code.
  4. Inclusion prior (kse3): a knowledge direction enters the KSE prior only if its evidence gain beats log((1-pi)/pi),
     pi from the schema mass -> calibrated refusal of irrelevant / random content at small n.
  5. Life-end consolidation (consolidate()): factorise monolithic operators against concepts (Bayes-factor matching),
     form shared concepts from recurring orphan factors (>= 2 operators), re-express covered operators as words, chunk
     concepts that always co-occur, identify revisions by substitution, then the trust / revision state machine:
     Hold -> promotion after independent confirmation; reactivation of historical revisions; retirement of unsupported ones;
     propagation to dependents with re-verification bookkeeping; library description length before / after.
Provenance: design EXTERNAL_RESEARCH_AGENT; factor types, SEL grid, FIR span HUMAN_SPECIFIED_PRIOR; concepts, revisions,
words, chunks, schema parameters, lineage CORE_GENERATED."""
import copy
import numpy as np
from scipy.signal import lfilter
from rkl2.core2 import RKL2, Config2, Library, Ev, impulse_ba, key, _brief, _lvl, _meaning_mods, _mods_in, _gate_parents, _prony, \
    _rational_refine, _snap_poles, _dedupe
from rkl2.core2 import _jsonable
from . import kse3 as KS
from .algebra import (Concepts, factorise, deconvolve, refine, factor_sd, word_ba, word_poly, word_impulse, word_level, stable, profile_sse,
                      library_code, log_bf_same, TYPES, NPAR)
from .schema import Schema


# ===================================================================== library with a knowledge system
class Library3(Library):
    def __init__(self):
        super().__init__(); self.K = Concepts(); self.orphans = []; self.events = []

    def carried(self, decay=0.5):
        L2 = super().carried(decay)
        for C in L2.K.c.values():
            C["use"] *= decay
        return L2

    def words(self):
        return [k for k, M in self.mods.items() if M["kind"] == "lti" and M.get("word") and M.get("status") in ("admitted", None)]

    def refresh(self, mid):
        M = self.mods[mid]; fs = []
        for c, rid, m in M["word"]:
            fs += self.K.factor(c) * m
        b, a = word_ba(fs); M["b"], M["a"] = b, a; M["level"] = word_level(fs); M["exact"] = M["level"] == "exact"


class Config3(Config2):
    def __init__(self, **kw):
        self.algebra = True          # concepts / words / abduction
        self.schema_learned = True   # learned schema mass (False: flat schema, same words)
        self.incl_prior = True       # spike-and-slab inclusion odds for knowledge directions
        self.abduce = True
        self.pool = True             # pool concept estimates from every admitted word (precision grows with use)
        self.max_words_dir = 36; self.word_cos = 4; self.max_known = 4
        self.mono_dirs = 4; self.mono_compose = False
        self.revise = True           # revision identification / Hold / promotion / reactivation (False: replace + delete)
        self.retire_unconfirmed = 2  # lives proposed without any confirmation before an unconfirmed revision retires
        self.strict_confirm = False  # D13-11 (exploratory): confirmation requires agreement of the re-estimated value
        super().__init__(**kw)


# ===================================================================== learner
class RKL3(RKL2):
    def __init__(self, n_ch, n_act, cfg, lib=None):
        lib = lib if lib is not None else Library3()
        super().__init__(n_ch, n_act, cfg, lib)
        self.K = self.lib.K; self._sch = None; self._sig = None; self.proposed = set(); self._pen = None
        self.n_abduce = 0; self.n_word_cand = 0

    # ------------------------------------------------------------------ schema
    def schema(self):
        sig = (self.K.nc, self.K.nr, len(self.lib.words()), round(sum(C["use"] for C in self.K.c.values()), 6),
               tuple(sorted((c, tuple(sorted((r["rid"], r["status"]) for r in C["revs"].values()))) for c, C in self.K.c.items())))
        if sig != self._sig:
            self._sch = Schema(self.K, [self.lib.mods[k]["word"] for k in self.lib.words()], learned=self.cfg.schema_learned, L=self.cfg.L)
            self._sig = sig
        return self._sch

    def _mono_ids(self):
        return [k for k in self.lib.lti_ids() if not self.lib.mods[k].get("word")]

    # ------------------------------------------------------------------ proposals
    def directions(self):
        cfg = self.cfg; L = cfg.L; cand = []
        if cfg.algebra and self.K.c:
            sch = self.schema()
            for units, lp in sch.top(cfg.max_words_dir):
                fs = sch.factors(units)
                if sum(int(f[1]) for f in fs if f[0] == "delay") >= L - 2:
                    continue
                cand.append((("word", units), word_impulse(fs, L), np.exp(lp)))
                for c, rid, _ in units:
                    self.proposed.add((c, rid))
        mono = sorted(self._mono_ids(), key=lambda k: -self.lib.mods[k]["usage"])[:cfg.mono_dirs]
        if mono:
            U = sum(self.lib.mods[k]["usage"] + 1.0 for k in mono); share = 0.5 if cand else 1.0
            for k in mono:
                base = share * (self.lib.mods[k]["usage"] + 1.0) / U
                der = [(("mod", k), self.lib.impulse(k))]
                for s in cfg.shifts:
                    r = self.lib.shift(k, s)
                    if r is not None:
                        der.append((("shift", k, s), impulse_ba(r[0], r[1], L)))
                if cfg.mono_compose:
                    for k2 in mono:
                        if k2 >= k:
                            b, a = self.lib.compose(k, k2); der.append((("comp", k, k2), impulse_ba(b, a, L)))
                for m, h in der:
                    cand.append((m, h, base / len(der)))
            if cand and share < 1.0:
                tw = sum(w for m, _, w in cand if m[0] == "word")
                cand = [(m, h, (0.5 * w / tw if m[0] == "word" else w)) for m, h, w in cand]
        cand.sort(key=lambda t: -t[2])
        H, info, wts = [], [], []
        for meaning, h, wt in cand:
            nh = np.linalg.norm(h)
            if nh < 1e-9 or not np.all(np.isfinite(h)):
                continue
            h = h / nh
            if any(abs(h @ g) > 0.999 for g in H):
                continue
            H.append(h); info.append(meaning); wts.append(wt)
        if not H:
            self._pen = None
            return None, info
        wts = np.array(wts); pi = np.clip(wts / wts.sum(), 1e-4, 0.5)
        self._pen = np.log((1 - pi) / pi) if cfg.incl_prior else None
        return np.stack(H, 1), info

    def gates(self, ev, stage=None):
        """RKL-2 gate groups; the knowledge group is generated by delay CONCEPTS (all live revisions: active, hold and
        historical -> competing hypotheses) and pure-delay words, plus exact single-tap monolithic operators."""
        base = [("act", b) for b in range(self.m)] + [("start",)] + [("ch", i) for i in range(self.d) if ev.binary(("ch", i))]
        know = []
        if self.cfg.knowledge_gates:
            ds = set()
            for cid, C in self.K.c.items():
                if C["type"] == "delay":
                    for r in self.K.live_revs(cid):
                        ds.add(int(r["mu"][0]))
            for k in self.lib.lti_ids():
                M = self.lib.mods[k]
                if M["exact"] and len(M["b"]) == 1 and not M["a"] and min(M["b"]) > 0:
                    ds.add(min(M["b"]))
            for d in sorted(ds):
                if 0 < d < self.cfg.L:
                    know += [("dly", d, ("act", b)) for b in range(self.m)]
        bk = {key(x) for x in base}
        know = [g for g in _dedupe(know) if key(g) not in bk]
        prim = [("dly", j, ("act", b)) for j in range(1, self.cfg.L) for b in range(self.m)] if self.cfg.prim_gates else []
        fk = {key(g) for g in base + know}; prim = [g for g in prim if key(g) not in fk]
        groups = {"base": base, "know": know, "prim": prim}
        self._gate_group = {key(g): gname for gname, gs in groups.items() for g in gs}
        cost = {}
        if self.cfg.meta is not None:
            cnt = self.cfg.meta.get("gate_counts", {}); live = [g for g, gs in groups.items() if gs]
            tot = sum(cnt.get(g, 0.0) + 1.0 for g in live)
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

    # ------------------------------------------------------------------ formation (RKL-2 loop with kse3 + inclusion prior)
    def _form_target(self, ev, j, born, sweep):
        cfg = self.cfg; y = ev.Y[:, :, j].reshape(-1); changed = False
        for _round in range(cfg.max_feat + 3):
            self._chk()
            S_j = self.S.get(j, []); full = len(S_j) >= cfg.max_feat
            D = self._design(ev, j); sse_base = KS.ols_fwd_sse(D, y, self.bidx)
            Hall, hinfo = self.directions(); pen_all = self._pen
            H = Hall if cfg.knowledge_prior else None; pen = pen_all if cfg.knowledge_prior else None
            used = {}
            for i, e in enumerate(S_j):
                k_ = key(e[2]) if e[0] == "lti" else ((key(e[2]), key(e[3])) if len(e) > 3 else key(e))
                used[k_] = i
            ctx = {}

            def context(i):
                if i not in ctx:
                    Dm = np.delete(D, 2 + i, axis=1); sm = KS.ols_fwd_sse(Dm, y, self.bidx)
                    ctx[i] = (Dm, sm, KS.code_gain(sm, sse_base, self.Nv))
                return ctx[i]
            cands = []; src_l = self.lti_sources(); kinds = 2 if cfg.sel else 1
            for s_ in src_l:
                i_old = used.get(key(s_))
                if full and i_old is None:
                    continue
                Dc, sc, thr = (D, sse_base, 0.0) if i_old is None else context(i_old)
                Phi = ev.fir(s_, cfg.L); sd = Phi[:, 0].std() + 1e-12
                if sd < 1e-9:
                    continue
                blk = KS.Blocks(Phi / sd, Dc, y, self.bidx)
                sse, _ = KS.fwd_code(blk, H, cfg.gens, base=False, pen=pen); self.n_fit += len(self.bidx) - 1; self.n_cand += 1
                g = KS.code_gain(sc, sse, self.Nv); desc = np.log(len(src_l)) + np.log(kinds)
                cands.append(dict(kind="lti_latent", src=s_, gain=g, desc=desc, net=g - desc, blk=blk, sd=sd, D=Dc, sse_base=sc, thr=thr, replace=i_old))
            lazy = cfg.sel and self.lazy_active()
            if cfg.sel and not full:
                cands += [c for c in self._sel_cands(ev, D, y, sse_base, kinds, stage=1 if lazy else None) if (key(c["src"]), key(c["gate"])) not in used]
            if not full:
                cands += self._extra_cands(ev, j, D, y, sse_base)          # hook (R13-X); RKL3 itself adds nothing
            if not cands:
                break
            best = self._choose(ev, cands, y, H, Hall, hinfo, pen, pen_all)
            stage2 = False
            if lazy and not full and best["score"] <= 0:
                extra = [c for c in self._sel_cands(ev, D, y, sse_base, kinds, stage=2) if (key(c["src"]), key(c["gate"])) not in used]
                stage2 = True
                if extra:
                    cands = cands + extra; best = self._choose(ev, cands, y, H, Hall, hinfo, pen, pen_all)
            cands.sort(key=lambda c: -c["score"])
            rec = dict(born=born, target=j, sweep=sweep, n_cands=len(cands), best_latent=_brief(cands[0]), chosen=_brief(best),
                       top=[_brief(c) for c in cands[:5]], lazy=lazy, stage2=stage2)
            store = True
            if best["score"] <= 0:
                lat = max(cands, key=lambda c: c["net"] - c.get("thr", 0.0))
                if lat["net"] - lat.get("thr", 0.0) <= 0 or lat.get("replace") is not None:
                    rec["outcome"] = "none"; self.events.append(rec); self._purge_candidates(); break
                best, store = lat, False
                rec["chosen"] = _brief(best); rec["working"] = True
            rep = best.get("replace", best.get("_latent", {}).get("replace"))
            if rep is not None:
                old = self.S[j].pop(rep); rec["replaced"] = repr(old)
                self.log.append(dict(event="revise", target=j, out=repr(old), born=born))
            e = self._admit(ev, best, j, born, H, hinfo, best.get("D", best.get("_latent", {}).get("D", D)), y, store, pen)
            rec["outcome"] = best["kind"]; rec["expr"] = repr(e); self.events.append(rec); changed = True
        return changed

    def _choose(self, ev, cands, y, H, Hall, hinfo, pen=None, pen_all=None):
        cfg = self.cfg
        for c in cands:
            if "score" in c:
                continue
            Hc = H if c["kind"] == "lti_latent" else None; gc = cfg.gens if c["kind"] == "lti_latent" else (None,)
            c["fit"] = KS.fit(c["blk"].upto(len(self.bidx)), Hc, gc, pen=pen if c["kind"] == "lti_latent" else None); self.n_fit += 1
            c["store"] = 0.5 * c["fit"]["deff"] * np.log(ev.n()); c["score"] = c["net"] - c["store"] - c.get("thr", 0.0)
        cands.sort(key=lambda c: -c["score"])
        best = None
        pool = cands[:2] + [c for c in sorted(cands, key=lambda c: -(c["net"] - c.get("thr", 0.0)))[:2] if c not in cands[:2]]
        for c in pool:                       # D13-02: distil the best latents by score AND by net gain (a high-gain latent is
            if c["kind"] not in ("lti_latent", "sel_latent"):
                c["_alts"] = []              # exact constructed structures (hook) carry their own score
            if "_alts" not in c:             # expensive to store as a kernel exactly when it should be quantised)
                c["_alts"] = self._distil(ev, c, c["D"], y, c["sse_base"], Hall, hinfo) if cfg.snap else []
                for a_ in c["_alts"]:
                    a_["score"] = a_["net"] - c.get("thr", 0.0); a_["replace"] = c.get("replace"); a_["D"] = c["D"]
            b_ = max(c["_alts"] + [c], key=lambda a_: a_["score"])
            if best is None or b_["score"] > best["score"]:
                best = b_; best["_latent"] = c
        return best

    def _extra_cands(self, ev, j, D, y, sse_base):
        return []

    def _admit_construct(self, ev, best, j, born, store):
        raise NotImplementedError

    # ------------------------------------------------------------------ distillation with words and abduction
    def _newcost(self, f, n):
        return np.log(len(TYPES)) + (np.log(self.cfg.L) if f[0] == "delay" else NPAR[f[0]] * 0.5 * np.log(n))

    def _word_logp(self, units):
        lp = self.schema().logp(units)
        return lp if lp is not None else -50.0

    def _distil_lti(self, ev, c, D, y, sse_base, H, hinfo):
        cfg = self.cfg; lib = self.lib; n = ev.n(); src = c["src"]
        f = c.get("fit") or KS.fit(c["blk"].upto(len(self.bidx)), H, cfg.gens, pen=self._pen if cfg.knowledge_prior else None)
        w = f["w"] / c["sd"]; c["fit"] = f
        d_src = c["desc"]; tmp = []          # (factors or spec, desc, kind, parents, pending)
        if cfg.knowledge_prior:
            prop = sorted(f["share"].items(), key=lambda t: -t[1])[:3]
        elif H is not None:
            cs = np.abs(H.T @ w) / (np.linalg.norm(w) + 1e-300); prop = [(int(i), float(cs[i])) for i in np.argsort(-cs)[:3]]
        else:
            prop = []
        known = {}
        for i, sh in prop:
            if sh < 0.1:
                continue
            m = hinfo[i]
            if m[0] == "word":
                known[m[1]] = self._word_logp(m[1])
            elif m[0] == "mod":
                tmp.append((("ref", m[1]), lib.ref_cost(m[1]), "reuse", [m[1]], None))
            elif m[0] == "comp":
                b, a = lib.compose(m[1], m[2])
                tmp.append((("new", b, a, _lvl(lib, [m[1], m[2]])), lib.ref_cost(m[1]) + lib.ref_cost(m[2]) + np.log(3), "compose", [m[1], m[2]], None))
            else:
                r = lib.shift(m[1], m[2])
                tmp.append((("new", r[0], r[1], _lvl(lib, [m[1]])), lib.ref_cost(m[1]) + np.log(len(cfg.shifts)) + np.log(3), "shift_edit", [m[1]], None))
        sch = self.schema() if (cfg.algebra and self.K.c) else None
        if sch is not None:                                   # schema words closest to the posterior kernel
            nw = np.linalg.norm(w) + 1e-300; sc = []
            for units, lp in sch.top(4 * cfg.max_words_dir):
                h = sch.impulse(units); nh = np.linalg.norm(h)
                if nh > 1e-9 and np.all(np.isfinite(h)):
                    sc.append((abs(float(h @ w)) / (nh * nw), units, lp))
            sc.sort(key=lambda t: -t[0])
            for cs_, units, lp in sc[:cfg.word_cos]:
                known.setdefault(units, lp)
            for units, lp in known.items():
                tmp.append((("word", sch.factors(units)), -lp, "word", [], dict(units=units, new=[])))
                self.n_word_cand += 1
        if cfg.algebra and cfg.abduce:                         # abduction: known word + new factor(s)
            kp = sorted(known.items(), key=lambda t: -t[1])[:cfg.max_known]
            kp = [(u, lp) for u, lp in kp if sum(m for _, _, m in u) <= 3] + [((), None)]
            for spec in self._abduce(ev, src, w, D, y, kp, n):
                tmp.append(spec)
        dl = int(np.argmax(np.abs(w)))                                            # RKL-2 forms (monolithic)
        tmp.append((("new", {dl: 1.0}, (), "exact"), lib.new_cost() + np.log(cfg.L), "delay", [], None))
        for q in (1, 2):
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
                        "rational" + ("_pole_reuse" if snapped is not None else ""), parents, None))
        if cfg.realize:
            from rkl2.realize import realise, R_MAX
            for r_ in range(1, R_MAX + 1):
                res = realise(w, r_)
                if res is None:
                    continue
                b, a = res
                tmp.append((("new", b, a, "structured"), lib.new_cost() + np.log(cfg.L) + np.log(R_MAX) + (len(b) + len(a)) * 0.5 * np.log(n),
                            f"realised_r{r_}", [], None))
        out = []; seen = set()
        for spec, dsc, kind, parents, pend in tmp:
            if spec[0] == "ref":
                e = ("lti", spec[1], src)
            else:
                if spec[0] == "word":
                    fs = spec[1]
                    if not all(stable(g) for g in fs):
                        continue
                    b, a = word_ba(fs); lvl = word_level(fs)
                else:
                    b, a, lvl = spec[1], spec[2], spec[3]
                if not np.all(np.isfinite(list(b.values()) + list(a))) or (a and max(abs(np.roots(np.r_[1.0, -np.asarray(a)]))) >= 1.0):
                    continue
                if b and max(b) >= 3 * cfg.L:
                    continue
                mid = lib.add_lti(b, a, level=lvl, status="candidate")
                if pend is not None and lib.mods[mid].get("status") == "candidate":
                    lib.mods[mid]["pending"] = dict(pend, factors=spec[1])
                e = ("lti", mid, src)
            sig = (repr(e), kind)
            if sig in seen:
                continue
            seen.add(sig)
            r = self._col_net(ev, e, D, y, sse_base, d_src + dsc)
            if r is None:
                continue
            r.update(kind=kind, expr=e, parents=parents, src=src); out.append(r)
        return out

    def _abduce(self, ev, src, w, D, y, known, n):
        x = ev.full(src); L = self.cfg.L; out = []; seen = set(); lib = self.lib
        for units, lp in known:
            kf = self.schema().factors(units) if units else []
            r = deconvolve(w, kf, L)
            if r is None or not np.all(np.isfinite(r)) or np.abs(r).max() < 1e-9:
                continue
            props = []
            dl = int(np.argmax(np.abs(r)))
            if dl > 0:
                props.append([("delay", dl)])
            for q, nz in ((1, 0), (2, 0), (2, 1), (3, 1)):
                pr = prony2(r, q, nz)
                if pr is not None:
                    nf = [g for g in factorise(pr[0], pr[1]) if structural(g)]
                    if nf and all(stable(g) for g in nf):
                        props.append(nf)
            for nf in props:
                fs = kf + nf; free = list(range(len(kf), len(fs)))
                fs, sse = refine(x, D, y, fs, free, maxfev=50); self.n_abduce += 1
                for i in free:                                  # integer refinement of new delays
                    if fs[i][0] == "delay":
                        best_d = (sse, fs[i][1])
                        for dd in (fs[i][1] - 1, fs[i][1] + 1):
                            if dd >= 1:
                                f2 = list(fs); f2[i] = ("delay", dd); s2 = profile_sse(x, D, y, f2)
                                if s2 < best_d[0]:
                                    best_d = (s2, dd)
                        fs[i] = ("delay", int(best_d[1])); sse = best_d[0]
                if not all(stable(g) for g in fs):
                    continue
                keep = [i for i in range(len(fs)) if i not in free or structural(fs[i])]
                if len(keep) < len(fs):
                    free = [keep.index(i) for i in free if i in keep]; fs = [fs[i] for i in keep]
                fs, free = self._prune(x, D, y, fs, free, n)     # D13-03: every new factor must pay for itself
                if not free:
                    continue
                newf = [fs[i] for i in free]
                sig = (units, tuple((g[0],) + tuple(round(v, 3) for v in g[1:]) for g in newf))
                if sig in seen:
                    continue
                seen.add(sig)
                desc = (-lp if units else 0.0) + sum(self._newcost(g, n) for g in newf) + lib.new_cost()
                out.append((("word", fs), desc, "abduce", [], dict(units=units, new=free)))
        return out

    def _prune(self, x, D, y, fs, free, n):
        """greedy MDL pruning of new factors: drop the new factor whose removal costs fewer nats than its description."""
        while free:
            s0 = profile_sse(x, D, y, fs); best = None
            for i in free:
                f2 = [g for k, g in enumerate(fs) if k != i]
                if not f2:
                    continue
                s1 = profile_sse(x, D, y, f2)
                dl = 0.5 * n * (np.log(max(s1, 1e-300)) - np.log(max(s0, 1e-300))) - self._newcost(fs[i], n)
                if best is None or dl < best[0]:
                    best = (dl, i)
            if best is None or best[0] >= 0:
                break
            i = best[1]; fs = [g for k, g in enumerate(fs) if k != i]; free = [k - (k > i) for k in free if k != i]
            if free:
                fs, _ = refine(x, D, y, fs, free, maxfev=30)
        return fs, free

    # ------------------------------------------------------------------ admission with concept registration
    def _admit(self, ev, best, j, born, H, hinfo, D, y, store=True, pen=None):
        lib = self.lib; kind = best["kind"]
        if kind == "lti_latent":
            c = best; f = c.get("fit") or KS.fit(c["blk"].upto(len(self.bidx)), H, self.cfg.gens, pen=pen)
            w = f["w"] / c["sd"]
            parents = sorted({p for i, sh in f["share"].items() if sh >= 0.05 for p in _dir_mods(hinfo[i])})
            ccp = sorted({u[0] for i, sh in f["share"].items() if sh >= 0.05 and hinfo[i][0] == "word" for u in hinfo[i][1]})
            mid = lib._new(dict(kind="lti", b={i: float(v) for i, v in enumerate(w)}, a=(), level="approx", exact=False,
                                parents=parents, concept_parents=ccp, how="latent", gen=1 + max([lib.gen(p) for p in parents] + [self._cgen(c_) for c_ in ccp] + [0]),
                                born=born, target=j, share_knowledge=float(sum(f["share"].values())), status="admitted" if store else "working"))
            e = ("lti", mid, c["src"])
            z = KS.fwd_values(c["blk"], H, self.cfg.gens, pen=pen)
            ev.fwd[key(e)] = z.reshape(ev.E, ev.T); ev.cache.pop(key(e), None)
            if store and not self.cfg.strict_confirm:
                for i, sh in f["share"].items():
                    if sh >= 0.05 and hinfo[i][0] == "word":
                        for cid, rid, _ in hinfo[i][1]:
                            self.K.confirm(cid, rid, born, target=j)
            return self._finish_admit(ev, best, j, born, e, store)
        if kind == "sel_latent":
            return RKL2._admit(self, ev, best, j, born, H, hinfo, D, y, store)
        if kind not in ("lti_latent",) and best.get("construct"):
            return self._admit_construct(ev, best, j, born, store)
        e = best["expr"]; mid = e[1]; M = lib.mods[mid]
        if M.get("status") == "candidate":
            M.update(status="admitted", parents=best["parents"], how=kind, born=born, target=j,
                     gen=1 + max([lib.gen(p) for p in best["parents"]] or [0]))
        pend = M.pop("pending", None)
        if pend is not None and self.cfg.algebra:
            self._register_word(ev, M, pend, best["src"], D, y, born, j, best["gain"])
        elif M.get("word"):
            for cid, rid, _ in M["word"]:
                if cid in self.K.c and rid in self.K.c[cid]["revs"]:
                    self.K.confirm(cid, rid, born, target=j)
        elif kind in ("delay", "rational", "rational_pole_reuse", "compose", "shift_edit") or kind.startswith("realised"):
            self._attach_factors(ev, M, best["src"], D, y)
        if e[0] == "sel":
            g = e[3]
            if g[0] == "dly":
                for cid, C in self.K.c.items():
                    if C["type"] == "delay":
                        for r in self.K.live_revs(cid):
                            if int(r["mu"][0]) == g[1]:
                                M.setdefault("concept_parents", []); M["concept_parents"].append(cid); self.K.confirm(cid, r["rid"], born, target=j)
        return self._finish_admit(ev, best, j, born, e, store)

    def _finish_admit(self, ev, best, j, born, e, store):
        lib = self.lib; kind = best["kind"]
        for k in _mods_in(e):
            lib.mods[k]["usage"] += 1.0
            for p in lib.mods[k].get("parents", []) if lib.mods[k].get("how") in ("compose", "shift_edit") else []:
                if p in lib.mods:
                    lib.mods[p]["usage"] += 0.5
        self.S.setdefault(j, []).append(e)
        if store and e[0] in ("sel", "lats"):
            gname = getattr(self, "_gate_group", {}).get(key(e[3]), "base")
            self.gate_use[gname] = self.gate_use.get(gname, 0.0) + 1.0
        self.log.append(dict(event="admit", target=j, expr=repr(e), kind=kind, net=float(best["net"]), score=float(best["score"]), gain=float(best["gain"]),
                             desc=float(best["desc"]), born=born))
        self._purge_candidates()
        return e

    def _cgen(self, cid):
        return self.K.c[cid].get("gen", 1) if cid in self.K.c else 0

    def _register_word(self, ev, M, pend, src, D, y, born, j, gain=None):
        """known units are confirmed (and their estimates pooled if consistent); new factors become concepts: matched to an
        existing revision (Bayes factor) -> pooled, otherwise a new concept (provisional; identity decided at consolidation)."""
        K = self.K; fs = list(pend["factors"]); units = list(pend["units"]); x = ev.full(src); new_idx = pend["new"]
        known_units = []
        pos = 0
        for cid, rid, m in units:
            nf = len(K.factor(cid, rid)) * m; known_units.append((cid, rid, m, list(range(pos, pos + nf)))); pos += nf
        sds = factor_sd(x, D, y, fs, list(range(len(fs)))) if (new_idx or self.cfg.pool) else {}
        word = []
        for cid, rid, m, idx in known_units:
            C = K.c[cid]
            if self.cfg.strict_confirm:                       # D13-11: use is not evidence; the data must agree with the value
                self._strict_check(x, D, y, fs, cid, rid, m, idx, sds, born, j)
            elif self.cfg.pool and C["type"] not in ("chunk", "delay") and m == 1 and len(idx) == 1 and idx[0] in sds:
                est = np.array(fs[idx[0]][1:], float); r = C["revs"][rid]
                fs_r, _ = refine(x, D, y, fs, [idx[0]], maxfev=30); est = np.array(fs_r[idx[0]][1:], float)
                lb = log_bf_same(C["type"], est, sds[idx[0]], r["mu"], r["sd"])
                if lb > 0:
                    K.pool(cid, rid, est, sds[idx[0]], born, target=j)
                else:
                    K.confirm(cid, rid, born, target=j); r["tension"] = r.get("tension", 0.0) + 1.0
            else:
                K.confirm(cid, rid, born, target=j)
            word.append((cid, rid, m))
        gen = 1 + max([self._cgen(c) for c, _, _ in word] + [0])
        for i in new_idx:
            f = fs[i]; sd = sds.get(i) if f[0] != "delay" else None
            mt = match_factor(K, f, sd)
            if mt is not None:
                if len(mt) == 1:
                    K.pool(mt[0][0], mt[0][1], np.array(f[1:], float), sd, born, target=j)
                else:
                    K.confirm(mt[0][0], mt[0][1], born, target=j)
                word += [(c, r, 1) for c, r in mt]
            else:
                cid, rid = K.new(f[0], np.array(f[1:], float), sd, born, how="abduced")
                K.c[cid]["gen"] = gen; K.c[cid]["provisional"] = True; K.c[cid]["revs"][rid]["targets"] = {str(born): [j]}
                word.append((cid, rid, 1))
                if gain is not None and self.cfg.revise:          # refutation test of existing concepts of the same type
                    K.c[cid]["substitutes"] = self._refute(x, D, y, fs, i, cid, gain, born, j)
        merged = {}
        for cid, rid, m in word:
            merged[(cid, rid)] = merged.get((cid, rid), 0) + m
        M["word"] = [(c, r, m) for (c, r), m in sorted(merged.items())]; M["word_rids"] = {c: r for (c, r) in merged}
        M["concept_parents"] = sorted({c for c, _ in merged}); M["gen"] = 1 + max(self._cgen(c) for c, _ in merged)
        M["how"] = pend.get("kind", M.get("how"))

    def _strict_check(self, x, D, y, fs, cid, rid, m, idx, sds, born, j, margin=3.0):
        """strict confirmation (D13-11, exploratory): a known concept used in an admitted word is re-estimated on this data
        with the rest of the word fixed. Confirm (and pool) only if the estimate agrees with the stored revision (Bayes
        factor > 0; delays: no alternative d +- 1, 2 better by > margin nats); otherwise record a COUNTEREXAMPLE.
        Chunks and repeated continuous units are confirmed only through their members' single-copy checks (lenient)."""
        K = self.K; C = K.c[cid]; r = C["revs"][rid]; n = len(y)
        if C["type"] == "delay":
            d = int(r["mu"][0]); s0 = profile_sse(x, D, y, fs); best = (s0, d)
            for dd in (d - 2, d - 1, d + 1, d + 2):
                if dd < 1:
                    continue
                f2 = [(("delay", dd) if k in idx else g) for k, g in enumerate(fs)]
                s2 = profile_sse(x, D, y, f2)
                if s2 < best[0]:
                    best = (s2, dd)
            if best[1] != d and 0.5 * n * (np.log(s0) - np.log(best[0])) > margin:
                r["cex"] += 1.0; r.setdefault("cex_life", {}).setdefault(str(born), []).append(dict(target=j, better=int(best[1])))
            else:
                K.confirm(cid, rid, born, target=j)
            return
        if C["type"] == "chunk" or m != 1 or len(idx) != 1:
            K.confirm(cid, rid, born, target=j); return
        i = idx[0]; fs_r, _ = refine(x, D, y, fs, [i], maxfev=40); est = np.array(fs_r[i][1:], float)
        sd = factor_sd(x, D, y, fs_r, [i]).get(i)
        if sd is None:
            K.confirm(cid, rid, born, target=j); return
        if log_bf_same(C["type"], est, sd, r["mu"], r["sd"]) > 0:
            K.pool(cid, rid, est, sd, born, target=j)
        else:
            r["cex"] += 1.0; r.setdefault("cex_life", {}).setdefault(str(born), []).append(dict(target=j, est=[float(v) for v in est]))

    def _refute(self, x, D, y, fs, i, cid, gain, born, j, margin=3.0):
        """try every existing concept of the new factor's type in its place on this target; a decisive loss (> margin
        nats of sequential code) is a recorded counterexample to that concept's active revision in this life."""
        K = self.K; f = fs[i]; subs = []
        sse_b = KS.ols_fwd_sse(D, y, self.bidx)
        for cid2, C2 in K.c.items():
            if cid2 == cid or C2["type"] != f[0] or C2.get("provisional") or C2["active"] is None:
                continue
            alt = [g for k, g in enumerate(fs) if k != i] + K.factor(cid2)
            if not all(stable(g) for g in alt):
                continue
            num, den = word_poly(alt); col = lfilter(num, den, x, axis=1).reshape(-1)
            if col.std() < 1e-12 or not np.all(np.isfinite(col)):
                continue
            d_ = gain - KS.code_gain(sse_b, KS.ols_fwd_sse(np.c_[D, col], y, self.bidx), self.Nv)
            if d_ > margin:
                rr = C2["revs"][C2["active"]]
                rr.setdefault("refuted", {}).setdefault(str(born), []).append(dict(target=j, by=cid, delta=float(d_)))
                subs.append((cid2, float(d_)))
        return subs

    def _attach_factors(self, ev, M, src, D, y):
        fs = factorise(M["b"], M["a"])
        if not fs:
            return
        sds = factor_sd(ev.full(src), D, y, fs, list(range(len(fs))))
        M["factors"] = [list(f) for f in fs]; M["factor_sd"] = {str(i): [float(v) for v in s] for i, s in sds.items()}

    # ------------------------------------------------------------------ export
    def export(self):
        out = super().export()
        out["concepts"] = _jsonable(self.K.snapshot()); out["n_abduce"] = self.n_abduce; out["n_word_cand"] = self.n_word_cand
        out["words"] = {k: [list(u) for u in self.lib.mods[k]["word"]] for k in self.lib.words()}
        return out


def structural(f, eps=0.05):
    """a factor carries structure (a pole / zero at the origin is only a gain)."""
    return f[0] == "delay" or abs(f[1]) >= eps


def prony2(r, q, nz):
    """rational approximation of a kernel with q poles and nz zeros: poles by least squares on the tail beyond the
    numerator, numerator taps d0..d0+nz by least squares on the kernel."""
    L = len(r); a_ = np.abs(r)
    if a_.max() < 1e-9:
        return None
    d0 = int(np.flatnonzero(a_ > 0.2 * a_.max())[0]); t = np.arange(d0 + nz + q, L)
    if len(t) < q + 4:
        return None
    X = np.stack([r[t - i] for i in range(1, q + 1)], 1); a = np.linalg.lstsq(X, r[t], rcond=None)[0]
    den = np.r_[1.0, -a]
    if np.max(np.abs(np.roots(den))) >= 0.995:
        return None
    basis = []
    for k in range(nz + 1):
        x = np.zeros(L); x[d0 + k] = 1.0; basis.append(lfilter([1.0], den, x))
    bc = np.linalg.lstsq(np.stack(basis, 1), r, rcond=None)[0]
    return {d0 + k: float(bc[k]) for k in range(nz + 1)}, tuple(float(x) for x in a)


def _dir_mods(m):
    if m[0] == "mod" or m[0] == "shift":
        return [m[1]]
    if m[0] == "comp":
        return [m[1], m[2]]
    return []


# ===================================================================== life-end consolidation ("sleep")
def consolidate(lib, born, proposed=(), cfg=None, decay_orphans=4):
    """knowledge acting on knowledge between lives. Returns a report; modifies lib (the carried library) in place."""
    cfg = cfg or Config3(); K = lib.K; rep = dict(born=born, events=[])
    mono_before = _mono_params(lib)
    code_before = library_code(K, [lib.mods[k]["word"] for k in lib.words()], mono_before)
    for cid, rid in proposed:
        if cid in K.c and rid in K.c[cid]["revs"]:
            K.c[cid]["revs"][rid]["proposed"] += 1
    # 1. factorise monolithic operators against concepts; orphans wait for a second sharer
    for k in list(lib.mods):
        M = lib.mods[k]
        if M["kind"] != "lti" or M.get("word") or M.get("status") not in ("admitted", None) or not M.get("factors"):
            continue
        fs = [tuple(f) for f in M["factors"]]; sds = {int(i): np.array(v) for i, v in M.get("factor_sd", {}).items()}
        units, miss = [], []
        for i, f in enumerate(fs):
            mt = match_factor(K, f, sds.get(i))
            if mt is not None:
                units += mt
            else:
                miss.append(i)
        if not miss:
            _to_word(lib, k, units, born, rep, "refactor")
        else:
            for i in miss:
                if not any(o["mid"] == k and o["i"] == i for o in lib.orphans):
                    lib.orphans.append(dict(mid=k, i=i, f=fs[i], sd=sds.get(i), born=born))
    # 2. shared orphan factors -> new concepts (Bayes-factor clusters over >= 2 different operators)
    lib.orphans = [o for o in lib.orphans if o["mid"] in lib.mods and born - o["born"] < decay_orphans and not lib.mods[o["mid"]].get("word")]
    used = set()
    for a_ in range(len(lib.orphans)):
        if a_ in used:
            continue
        oa = lib.orphans[a_]; cl = [a_]
        for b_ in range(a_ + 1, len(lib.orphans)):
            ob = lib.orphans[b_]
            if b_ in used or ob["mid"] == oa["mid"] or ob["f"][0] != oa["f"][0]:
                continue
            lb = log_bf_same(oa["f"][0], np.array(oa["f"][1:], float), oa["sd"], np.array(ob["f"][1:], float), ob["sd"]) if oa["f"][0] != "delay" \
                else (5.0 if oa["f"][1] == ob["f"][1] else -np.inf)
            if lb > 0:
                cl.append(b_)
        if len({lib.orphans[i]["mid"] for i in cl}) >= 2:
            t = oa["f"][0]
            if t == "delay":
                mu, sd = np.array([oa["f"][1]]), None
            else:
                P = sum(1.0 / np.maximum(lib.orphans[i]["sd"], 1e-6) ** 2 for i in cl)
                mu = sum(np.array(lib.orphans[i]["f"][1:], float) / np.maximum(lib.orphans[i]["sd"], 1e-6) ** 2 for i in cl) / P; sd = 1 / np.sqrt(P)
            cid, rid = K.new(t, mu, sd, born, how="shared_factor")
            K.c[cid]["gen"] = 1 + max(lib.gen(lib.orphans[i]["mid"]) for i in cl); K.c[cid]["revs"][rid]["n_obs"] = len(cl)
            K.c[cid]["revs"][rid]["conf"] = float(len(cl)); K.c[cid]["use"] = float(len(cl))
            rep["events"].append(dict(event="shared_concept", cid=cid, type=t, mu=[float(v) for v in np.atleast_1d(mu)], ops=sorted({lib.orphans[i]["mid"] for i in cl})))
            used.update(cl)
    if used:
        lib.orphans = [o for i, o in enumerate(lib.orphans) if i not in used]
        for k in list(lib.mods):                                   # re-express operators now fully covered
            M = lib.mods[k]
            if M["kind"] == "lti" and not M.get("word") and M.get("factors") and M.get("status") in ("admitted", None):
                fs = [tuple(f) for f in M["factors"]]; sds = {int(i): np.array(v) for i, v in M.get("factor_sd", {}).items()}
                ms = [match_factor(K, f, sds.get(i)) for i, f in enumerate(fs)]
                if all(m is not None for m in ms):
                    _to_word(lib, k, [u for m in ms for u in m], born, rep, "refactor")
                    lib.orphans = [o for o in lib.orphans if o["mid"] != k]
    # 2b. concept-level factorisation: a delay concept that is an integer multiple of another delay concept is that
    #     concept's power (e.g. a delay 2 delta formed from D.D before delta itself was known)
    _delay_powers(lib, born, rep)
    # 3. revision identification by substitution (a provisional concept that takes an existing concept's place)
    if cfg.revise:
        _identify_revisions(lib, born, rep)
    # 4. chunking: concepts that always co-occur in >= 2 words become one unit
    _chunk(lib, born, rep)
    # 5. trust state machine: promotion, reactivation, retirement, propagation
    _trust(lib, born, rep, cfg)
    for C in K.c.values():
        C.pop("provisional", None)
    code_after = library_code(K, [lib.mods[k]["word"] for k in lib.words()], _mono_params(lib))
    rep.update(code_before=code_before, code_after=code_after, n_concepts=sum(1 for C in K.c.values() if K.live_revs(C["cid"])),
               n_words=len(lib.words()), n_mono=len(_mono_params(lib)), n_orphans=len(lib.orphans))
    lib.events.append(rep)
    return rep


def _mono_params(lib):
    return [len(M["b"]) + len(M["a"]) for M in lib.mods.values()
            if M["kind"] == "lti" and not M.get("word") and M.get("status") in ("admitted", None)]


def match_factor(K, f, sd):
    """units [(cid, rid), ...] explaining factor f: a consistent revision (Bayes factor), or for a delay an integer
    multiple (<= 3) of a delay concept; None if unexplained."""
    mt = K.match(f, sd if sd is not None else np.zeros(1))
    if mt is not None:
        return [(mt[0], mt[1])]
    if f[0] == "delay":
        for cid, C in K.c.items():
            if C["type"] == "delay" and C["active"] is not None:
                d = int(C["revs"][C["active"]]["mu"][0])
                if d > 0 and f[1] % d == 0 and 2 <= f[1] // d <= 3:
                    return [(cid, C["active"])] * (f[1] // d)
    return None


def _to_word(lib, k, units, born, rep, how):
    M = lib.mods[k]; merged = {}
    for c, r in units:
        merged[(c, r)] = merged.get((c, r), 0) + 1
    M["word"] = [(c, r, m) for (c, r), m in sorted(merged.items())]; M["word_rids"] = {c: r for (c, r) in merged}
    M["refactored"] = born; M["concept_parents"] = sorted({c for c, _ in merged})
    old = (dict(M["b"]), tuple(M["a"])); lib.refresh(k)
    h0 = impulse_ba(old[0], old[1], lib.L); h1 = lib.impulse(k)
    err = float(np.linalg.norm(h0 / (np.linalg.norm(h0) + 1e-300) - np.sign(h0 @ h1) * h1 / (np.linalg.norm(h1) + 1e-300)))
    for c, r in merged:
        lib.K.c[c]["use"] += 1.0
    rep["events"].append(dict(event=how, mid=k, word=[list(u) for u in M["word"]], impulse_err=err))


def _delay_powers(lib, born, rep):
    K = lib.K; ds = [(cid, int(C["revs"][C["active"]]["mu"][0])) for cid, C in K.c.items()
                     if C["type"] == "delay" and C["active"] is not None and C["revs"][C["active"]]["status"] == "active"]
    for cid, d in ds:
        for cid2, d2 in ds:
            if cid2 == cid or d2 <= 0 or d % d2 or not 2 <= d // d2 <= 3 or K.c[cid2]["revs"][K.c[cid2]["active"]]["status"] == "retired":
                continue
            if K.c[cid2]["revs"][K.c[cid2]["active"]]["conf"] < K.c[cid]["revs"][K.c[cid]["active"]]["conf"]:
                continue                                  # the generator must carry at least as much evidence as its power
            m = d // d2; rid2 = K.c[cid2]["active"]
            for k in lib.words():
                wd = lib.mods[k]["word"]
                if any(c == cid for c, _, _ in wd):
                    mult = sum(mm for c, _, mm in wd if c == cid) * m
                    rest = [u for u in wd if u[0] not in (cid, cid2)]; mult += sum(mm for c, _, mm in wd if c == cid2)
                    lib.mods[k]["word"] = sorted(rest + [(cid2, rid2, mult)]); lib.refresh(k)
            for r in K.c[cid]["revs"].values():
                K.c[cid2]["revs"][rid2]["conf"] += r["conf"]; r["status"] = "retired"
            K.c[cid]["merged_into"] = cid2; K.c[cid2]["use"] += K.c[cid]["use"]
            rep["events"].append(dict(event="concept_power", cid=cid, of=cid2, power=m))
            break


def _identify_revisions(lib, born, rep):
    """a provisional concept becomes a HOLD revision of an existing concept a when (i) a's active revision was tried on the
    same target in this life and refuted decisively (recorded at registration) and (ii) a's active revision explains
    nothing else in this life. Otherwise it stays a distinct concept."""
    K = lib.K
    for cid, C in list(K.c.items()):
        if not C.get("provisional") or C["type"] == "chunk" or not C.get("substitutes"):
            continue
        for cid2, d_ in sorted(C["substitutes"], key=lambda t: -t[1]):
            C2 = K.c[cid2]; act = C2["active"]
            if act is None or C2["revs"][act]["conf_life"].get(str(born), 0.0) > 0 or str(born) not in C2["revs"][act].get("refuted", {}):
                continue
            rid_new = C["active"]; r_new = C["revs"][rid_new]
            rid = K.revise(cid2, r_new["mu"], r_new["sd"], born, how="refutation")
            nr = C2["revs"][rid]; nr["conf"] = r_new["conf"]; nr["conf_life"] = dict(r_new["conf_life"]); nr["targets"] = dict(r_new["targets"])
            for k3 in lib.words():
                lib.mods[k3]["word"] = [((cid2, rid, m) if c == cid else (c, r, m)) for c, r, m in lib.mods[k3]["word"]]
            for r in C["revs"].values():
                r["status"] = "retired"
            C["merged_into"] = cid2; C2["use"] += C["use"]
            rep["events"].append(dict(event="revision_identified", new_cid=cid, concept=cid2, rid=rid, old_rid=act, refutation_nats=d_))
            break


def _chunk(lib, born, rep):
    K = lib.K; words = [lib.mods[k]["word"] for k in lib.words()]
    occ = {}
    for wd in words:
        cs = sorted({c for c, _, _ in wd if K.c[c]["type"] != "chunk"})
        for c in cs:
            occ.setdefault(c, set()).add(id(wd))
    cs = sorted(occ)
    for i, a in enumerate(cs):
        for b in cs[i + 1:]:
            if len(occ[a]) >= 2 and occ[a] == occ[b] and not K.c[a].get("in_chunk") and not K.c[b].get("in_chunk"):
                cid, rid = K.new("chunk", None, None, born, how="chunk", members=[a, b])
                K.c[cid]["revs"][rid]["conf"] = float(len(occ[a])); K.c[cid]["use"] = float(len(occ[a]))
                K.c[cid]["gen"] = 1 + max(K.c[a].get("gen", 1), K.c[b].get("gen", 1))
                K.c[a]["in_chunk"] = K.c[b]["in_chunk"] = cid
                for k in lib.words():
                    wd = lib.mods[k]["word"]; ma = sum(m for c, _, m in wd if c == a); mb = sum(m for c, _, m in wd if c == b)
                    if ma and ma == mb:
                        lib.mods[k]["word"] = sorted([u for u in wd if u[0] not in (a, b)] + [(cid, rid, ma)])
                rep["events"].append(dict(event="chunk", cid=cid, members=[a, b], n_words=len(occ[a])))


def _trust(lib, born, rep, cfg):
    K = lib.K; changed = set()
    for cid, C in list(K.c.items()):
        if C["type"] == "chunk":
            continue
        act = C["active"]
        if act is None:
            continue
        ra = C["revs"].get(act)
        a_now = ra["conf_life"].get(str(born), 0.0) if ra else 0.0
        for rid, r in C["revs"].items():
            if rid == act or r["status"] == "retired":
                continue
            r_now = r["conf_life"].get(str(born), 0.0)
            if r["status"] == "hold" and r_now > 0 and a_now > 0:      # both explain data in one life: not a revision
                cid_n, rid_n = K.new(C["type"], r["mu"], r["sd"], born, how="split")
                K.c[cid_n]["revs"][rid_n].update(conf=r["conf"], conf_life=dict(r["conf_life"]), targets=dict(r["targets"]))
                for k in lib.words():
                    lib.mods[k]["word"] = [((cid_n, rid_n, m) if (c == cid and rr == rid) else (c, rr, m)) for c, rr, m in lib.mods[k]["word"]]
                r["status"] = "retired"; ra["cex"] = max(ra["cex"] - 1.0, 0.0)
                rep["events"].append(dict(event="split", cid=cid, rid=rid, new_cid=cid_n)); continue
            if r["status"] == "hold":
                indep = sum(len(v) for v in r["targets"].values())
                if indep >= 2 and a_now == 0:
                    if cfg.revise:
                        ra["status"] = "historical"; r["status"] = "active"; C["active"] = rid
                    else:                                         # no revision memory: the old revision is deleted
                        ra["status"] = "retired"; r["status"] = "active"; C["active"] = rid
                    changed.add(cid); rep["events"].append(dict(event="promote", cid=cid, rid=rid, old=act, evidence_targets=indep))
                    act, ra, a_now = rid, r, r_now
            elif r["status"] == "historical" and r_now > 0 and a_now == 0:
                ra["status"] = "historical"; r["status"] = "active"; C["active"] = rid; changed.add(cid)
                rep["events"].append(dict(event="reactivate", cid=cid, rid=rid, old=act)); act, ra, a_now = rid, r, r_now
        for rid, r in C["revs"].items():                           # retirement of unsupported revisions
            if r["status"] == "retired":
                continue
            unconf_lives = born - (r["last_conf"] if isinstance(r["last_conf"], int) else born)
            if r["conf"] < 1.0 and (r["proposed"] >= cfg.retire_unconfirmed or (getattr(cfg, "strict_confirm", False) and r["cex"] >= 1.0)):
                r["status"] = "retired"; rep["events"].append(dict(event="retire_unsupported", cid=cid, rid=rid))
            elif K.correctness(cid, rid) < 0.25 and unconf_lives >= 3:
                r["status"] = "retired"; rep["events"].append(dict(event="retire_refuted", cid=cid, rid=rid))
        if C["revs"].get(C["active"], {}).get("status") == "retired":
            alive = [r for r in C["revs"].values() if r["status"] != "retired"]
            C["active"] = max(alive, key=lambda r: r["conf"])["rid"] if alive else None
            if alive:
                C["revs"][C["active"]]["status"] = "active"
            changed.add(cid)
    for cid, C in K.c.items():                                     # chunks follow their members
        if C["type"] == "chunk" and any(m in changed for m in C["members"]):
            changed.add(cid)
    n_dep = 0
    for k in lib.words():                                          # propagation: dependents re-computed (Live) + re-verify flag
        M = lib.mods[k]
        if any(c in changed for c, _, _ in M["word"]):
            if any(K.c[c]["active"] is None for c, _, _ in M["word"]):
                M["status"] = "retired"; rep["events"].append(dict(event="dependent_retired", mid=k)); continue
            M["word"] = [(c, (K.c[c]["active"] if c in changed else r), m) for c, r, m in M["word"]]
            lib.refresh(k); M["reverify"] = born; n_dep += 1
        elif M.get("reverify") is not None and any(K.c[c]["revs"].get(r, {}).get("conf_life", {}).get(str(born), 0) > 0 for c, r, _ in M["word"] if c in K.c):
            rep["events"].append(dict(event="reverified", mid=k, since=M.pop("reverify")))
    if n_dep:
        rep["events"].append(dict(event="propagate", concepts=sorted(changed), dependents=n_dep))
