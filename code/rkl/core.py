"""RKL-0: Representation-Knowledge Loop core (R010). CORE module: never imports world / evaluator code.

One objective: two-part code length of the Core's own one-step predictions (per-target, as CPS-0)
    L = sum_j [ n/2 log RSS_j ] + 1/2 log n per coefficient + log|C| per admitted structure.
Moves (all must shorten L):
  M1 admit an expression from the grammar G(V, Omega, U)         (CPS-0 forward admission, swap / delete revision)
  M2 grow a latent channel when NO grammar candidate shortens L  (insufficiency of the current hypothesis space);
     gain measured out-of-fold, selection paid by an index cost   (latent.py)
  M3 distill the latent into explicit knowledge                  (distill.py): primitive form, or a NEW rational
     operator (kern) that joins Omega and is applied to every source afterwards; if no distilled form keeps
     >= DISTILL_KEEP of the latent's gain, the latent itself is admitted as a continuous knowledge channel ("lat").
  M4 vocabulary recursion: every admitted sub-structure (including kern / lat nodes) becomes a source  -> depth.
Knowledge-conditioned representation: with lift="kc" the latent's sources include the current vocabulary items and
item x channel products, so existing knowledge is the basis on which new representations are learned.
Provenance: design EXTERNAL_RESEARCH_AGENT; grammar, lift bank, rational family HUMAN_SPECIFIED_PRIOR;
admitted structures, latents, created operators CORE_GENERATED."""
import itertools
import numpy as np
from cps.core0 import Target, fit_predict, _subst, _n_args
from .expr import key, depth, subexprs, leaves, has_act, uses, Evaluator, Registry
from . import latent as LAT
from . import distill as DST

DISTILL_KEEP = 0.5


class Config:
    def __init__(self, **kw):
        self.poles = (0.5, 0.75, 0.9, 0.97)
        self.refine = True
        self.swap = True
        self.vocab = True
        self.max_feat = 3
        self.max_items = 24
        self.latent = True            # M2/M3 on
        self.distill = True           # M3 on (False: latents stay continuous)
        self.lift = "kc"              # kc (knowledge-conditioned) | raw
        self.K = 4                    # sources per latent
        self.rep_rounds = 4           # representation rounds per sweep
        self.ops = []                 # operator ids usable in the grammar (created or human temporal)
        self.units = []               # operation units (template, poles) as CPS-0
        self.unit_args = "all"        # all | channels (cost control: unit arguments restricted to channels)
        self.cand_budget = None       # cap on candidates per round (cost-aware); None = exhaustive
        self.gates = "all"            # all | none (ungated latents only)
        self.seed = 0
        self.check = None             # budget check callback (soft cap)
        self.grad_latent = False      # gradient residual-GRU latent when the closed-form latent fails (approved path)
        self.max_grad_fits = 16       # registered: <= 16 gradient fits per life (3 fits per attempt)
        self.ckpt_dir = None
        self.__dict__.update(kw)


def candidates(items, d, m, poles, ops=(), units=(), unit_args="all"):
    """CPS-0 generic grammar (identical order) + operators in `ops` + units."""
    ch = [("ch", i) for i in range(d)]
    acts = [("act", b) for b in range(m)]
    S = ch + acts + list(items)
    out = list(S)
    pairs = [(s, t) for s, t in itertools.combinations_with_replacement(S, 2) if not (s[0] == "act" and t[0] == "act")]
    out += [("prod", s, t) for s, t in pairs]
    for p in poles:
        out += [("leak", p, s) for s in S]
        out += [("leak", p, ("prod", s, t)) for s, t in pairs]
        out += [("prod", ("leak", p, s), t) for s in S for t in ch + acts if s[0] != "act"]
    for kid in ops:
        out += [("kern", kid, s) for s in S]
        out += [("prod", ("kern", kid, s), t) for s in S for t in ch + acts if s[0] != "act"]
    if units:
        L = ch + (list(items) if unit_args == "all" else [])
        for tmpl, upoles in units:
            na = _n_args(tmpl)
            for args in itertools.product(L, repeat=na):
                e = _subst(tmpl, list(args), list(upoles))
                out.append(e)
                if na <= 2:
                    out += [("prod", e, u) for u in ch]
                    out += [("leak", p, e) for p in poles[-2:]]
    seen, uniq = set(), []
    for c in out:
        k = key(c)
        if k not in seen:
            seen.add(k); uniq.append(c)
    return uniq


class RKL:
    def __init__(self, n_ch, n_act, cfg, reg=None):
        self.d, self.m, self.cfg = n_ch, n_act, cfg
        self.reg = reg if reg is not None else Registry()
        self.items = []
        self.item_meta = {}
        self.S = {}
        self.log = []
        self.events = []              # representation events (insufficiency, latent, distillation)
        self.n_cand_evals = 0
        self.n_latent_evals = 0
        self.birth = {}
        self.rng = np.random.default_rng(cfg.seed)
        self.lat_count = 0
        self.grad_fits = 0
        self.grad_tried = set()

    # ------------------------------------------------------------ data
    def _y(self, ev, j):
        return ev.O[:, 1:ev.T + 1, j].reshape(-1)

    def _base(self, ev, j):
        return [np.ones(ev.E * ev.T), ev.col(("ch", j))]

    def targets(self):
        """prediction targets (default: every observed channel, as CPS-0)."""
        return list(range(self.d)) if getattr(self.cfg, "target_list", None) is None else list(self.cfg.target_list)

    def ops(self):
        return list(self.cfg.ops) + [k for k, v in self.reg.kern.items() if v.get("status") == "admitted" and k not in self.cfg.ops]

    def _cands(self):
        its = self.items if self.cfg.vocab else []
        C = candidates(its, self.d, self.m, self.cfg.poles, self.ops(), self.cfg.units, self.cfg.unit_args)
        if self.cfg.cand_budget is not None and len(C) > self.cfg.cand_budget:
            idx = self.rng.choice(len(C), self.cfg.cand_budget, replace=False)
            C = [C[i] for i in sorted(idx)]
        return C

    def _chk(self):
        if self.cfg.check:
            self.cfg.check()

    # ------------------------------------------------------------ formation
    def form(self, ev, born=None):
        cfg = self.cfg
        tg = {j: Target(self._y(ev, j), self._base(ev, j)) for j in self.targets()}
        for j in self.targets():
            for e in self.S.get(j, []):
                tg[j].set_cols(tg[j].cols + [ev.col(e)])
        for sweep in range(2):
            self._forward(ev, tg, born)
            if cfg.latent:
                for _ in range(cfg.rep_rounds):
                    if not self._represent(ev, tg, born):
                        break
                    self._forward(ev, tg, born)
            if not (cfg.swap and cfg.vocab) or sweep == 1:
                break
            for j in self.targets():
                if self.S.get(j):
                    self._swap(ev, tg[j], j, born)
                    self._add_items(self.S[j], j, 0.0, born)
        return self

    def _forward(self, ev, tg, born):
        cfg = self.cfg
        while True:
            self._chk()
            C = self._cands()
            cost = np.log(len(C))
            best = None
            for j in self.targets():
                if len(self.S.get(j, [])) >= cfg.max_feat:
                    continue
                have = {key(e) for e in self.S.get(j, [])}
                cand = [c for c in C if key(c) not in have]
                if not cand:
                    continue
                gbest, ibest = -np.inf, 0
                for c0 in range(0, len(cand), 1500):
                    Mc = np.stack([ev.col(c) for c in cand[c0:c0 + 1500]], 1)
                    gc = tg[j].gains(Mc) - cost
                    self.n_cand_evals += Mc.shape[1]
                    k = int(np.argmax(gc))
                    if gc[k] > gbest:
                        gbest, ibest = gc[k], c0 + k
                if best is None or gbest > best[0]:
                    best = (gbest, j, cand[ibest])
            if best is None or best[0] <= 0:
                return
            gain, j, e = best
            if cfg.refine:
                e = self._refine(ev, tg[j], e)
            self._admit(ev, tg, j, e, gain, born, how="grammar")

    def _admit(self, ev, tg, j, e, gain, born, how):
        self.S.setdefault(j, []).append(e)
        self.birth.setdefault(key(e), born)
        tg[j].set_cols(tg[j].cols + [ev.col(e)])
        for s in [e] + subexprs(e):
            if s[0] == "kern" and self.reg.kern[s[1]].get("status") != "admitted":
                self.reg.kern[s[1]]["status"] = "admitted"; self.reg.kern[s[1]]["born"] = born
        self.log.append(dict(event="admit", target=j, expr=repr(e), gain=float(gain), born=born, how=how))
        if self.cfg.swap:
            self._swap(ev, tg[j], j, born)
        if self.cfg.vocab:
            self._add_items(self.S[j], j, gain, born)

    # ------------------------------------------------------------ representation (M2, M3)
    def sources(self):
        ch = [("ch", i) for i in range(self.d)]
        src = ch + [("act", b) for b in range(self.m)]
        src += [("prod", s, t) for s, t in itertools.combinations_with_replacement(ch, 2)]
        if self.cfg.lift == "kc":
            its = [x for x in self.items if x[0] != "act"]
            src += its
            src += [("prod", x, c) for x in its if depth(x) >= 1 or x[0] in ("lat", "glat") for c in ch]
        seen, out = set(), []
        for s in src:
            k = key(s)
            if k not in seen:
                seen.add(k); out.append(s)
        return out

    def gates(self):
        if self.cfg.gates == "none":
            return [None]
        return [None] + [("ch", i) for i in range(self.d)] + [("act", b) for b in range(self.m)]

    def _represent(self, ev, tg, born):
        """M2/M3 for every target. A target with free slots needs G_cf > 0; a full target needs the latent (fitted on the
        design WITHOUT its weakest structure w) to beat w's marginal code-length gain: representation-driven revision."""
        cfg = self.cfg
        any_admit = False
        src = self.sources(); gts = self.gates()
        for j in self.targets():
            self._chk()
            y = tg[j].y
            feats = list(self.S.get(j, []))
            nb = len(tg[j].cols) - len(feats)
            full = len(feats) >= cfg.max_feat
            w_out, thr, t_use = None, 0.0, tg[j]
            if full:
                margs = []
                for i in range(len(feats)):
                    rest = feats[:i] + feats[i + 1:]
                    t_i = Target(y, tg[j].cols[:nb] + [ev.col(e) for e in rest])
                    margs.append(float(t_i.gains(ev.col(feats[i])[:, None])[0]))
                i_w = int(np.argmin(margs)); w_out = feats[i_w]; thr = margs[i_w]
                t_use = Target(y, tg[j].cols[:nb] + [ev.col(e) for k, e in enumerate(feats) if k != i_w])
            lat = LAT.grow(ev, y, t_use.cols, src, gts, K=cfg.K, check=cfg.check)
            self.n_latent_evals += len(src) * len(gts) * 3
            ev_rec = dict(born=born, target=j, G_cf=lat["G_cf"], gate=repr(lat["gate"]), threshold=thr, full=full,
                          replaces=repr(w_out) if full else None, sources=[repr(s) for s in lat["sources"]], n_sources=len(src))
            if lat["G_cf"] <= thr:
                ev_rec["outcome"] = "no_representation_needed"
                if cfg.grad_latent and j not in self.grad_tried and self.grad_fits + 3 <= cfg.max_grad_fits:
                    g = self._grad_represent(ev, tg, j, t_use, thr, w_out, feats, nb, born, ev_rec)
                    any_admit = any_admit or g
                    continue
                self.events.append(ev_rec)
                continue
            gv = np.ones(len(y)) if lat["gate"] is None else ev.col(lat["gate"])
            blocks = [ev.filtered(s).reshape(LAT.B, -1).T for s in lat["sources"]]
            term = gv * sum(blocks[k] @ lat["W"][k] for k in range(len(blocks)))
            g_lat = float(t_use.gains(term[:, None])[0])
            ev_rec["latent_insample_gain"] = g_lat
            chosen = None
            if cfg.distill:
                origin = dict(target=j, born=born, latent_sources=ev_rec["sources"], gate=ev_rec["gate"])
                cands = DST.distill(ev, self.reg, lambda c: float(t_use.gains(c[:, None])[0]), lat, origin)
                ncost = np.log(max(len(cands), 1))
                have = {key(x) for x in feats if w_out is None or key(x) != key(w_out)}
                cands = [c for c in cands if key(c["expr"]) not in have]
                ev_rec["distill_candidates"] = [dict(expr=repr(c["expr"]), kind=c["kind"], gain=c["gain"], cls=list(c["cls"]),
                                                     rel_sse=c["kernel_rel_sse"]) for c in sorted(cands, key=lambda c: -c["gain"])[:6]]
                if cands:
                    top = max(cands, key=lambda c: c["gain"])
                    if top["gain"] - ncost > thr and top["gain"] >= DISTILL_KEEP * g_lat:
                        chosen = ("distilled", top["expr"], top["gain"] - ncost, top["kind"])
            if chosen is None:
                lid = f"z{self.lat_count}"; self.lat_count += 1
                self.reg.lat[lid] = dict(sources=lat["sources"], W=lat["W"], born=born, target=j, G_cf=lat["G_cf"])
                self._fix_lat(lid)
                e = ("lat", lid) if lat["gate"] is None else ("prod", ("lat", lid), lat["gate"])
                chosen = ("latent", e, g_lat - lat["cost"], "latent_channel")
            ev_rec["outcome"] = chosen[0]; ev_rec["expr"] = repr(chosen[1]); ev_rec["kind"] = chosen[3]
            self.events.append(ev_rec)
            if full:
                self.S[j] = [e for e in feats if key(e) != key(w_out)]
                tg[j].set_cols(tg[j].cols[:nb] + [ev.col(e) for e in self.S[j]])
                self.log.append(dict(event="representation_swap", target=j, out=repr(w_out), inp=repr(chosen[1]), born=born))
            self._admit(ev, tg, j, chosen[1], chosen[2], born, how=chosen[0])
            any_admit = True
        return any_admit

    def _grad_represent(self, ev, tg, j, t_use, thr, w_out, feats, nb, born, ev_rec):
        """gradient residual-GRU latent (approved path); same admission rule, then distillation into a grammar expression."""
        from . import grad as GR
        self.grad_tried.add(j)
        items = [x for x in self.items if x[0] != "act"] if self.cfg.lift == "kc" else []
        res = GR.grow_glatent(ev, t_use.y, t_use.cols, items, self.d, self.m, seed=int(self.cfg.seed) * 31 + j, check=self.cfg.check)
        self.grad_fits += 3
        ev_rec.update(grad_G_cf=res["G_cf"], grad_info=res["fold_infos"] + [{k: v for k, v in res["final_info"].items() if k != "opt_state"}])
        if res["G_cf"] <= thr:
            ev_rec["outcome"] = "grad_no_representation"; self.events.append(ev_rec); return False
        gid = f"g{len(self.reg.glat)}"
        self.reg.glat[gid] = dict(obj=res["glat"], born=born, target=j, G_cf=res["G_cf"],
                                  info={k: v for k, v in res["final_info"].items() if k != "opt_state"}, items=[repr(x) for x in items])
        if self.cfg.ckpt_dir:
            import os, torch
            os.makedirs(self.cfg.ckpt_dir, exist_ok=True)
            torch.save(dict(model=res["glat"].model.state_dict(), optimizer=res["final_info"]["opt_state"], mu=res["glat"].mu, sd=res["glat"].sd,
                            items=[repr(x) for x in items]), os.path.join(self.cfg.ckpt_dir, f"{gid}_t{j}.pt"))
        z = ev.col(("glat", gid))
        g_z = float(t_use.gains(z[:, None])[0])
        chosen = None
        if self.cfg.distill:                                   # which grammar expression explains the gradient latent?
            C = self._cands(); ncost = np.log(len(C))
            zs = (z - z.mean()) / (z.std() + 1e-12); sc = np.zeros(len(C))
            for c0 in range(0, len(C), 1500):
                M = np.stack([ev.col(c) for c in C[c0:c0 + 1500]], 1)
                M = (M - M.mean(0)) / (M.std(0) + 1e-12); sc[c0:c0 + M.shape[1]] = np.abs(M.T @ zs) / len(zs)
            top = np.argsort(-sc)[:20]
            gains = [(float(t_use.gains(ev.col(C[i])[:, None])[0]), i) for i in top]
            gb, ib = max(gains)
            ev_rec["grad_distill"] = dict(best=repr(C[ib]), corr=float(sc[ib]), gain=gb, glat_gain=g_z)
            if gb - ncost > thr and gb >= DISTILL_KEEP * g_z:
                chosen = ("grad_distilled", C[ib], gb - ncost, "grammar_expression")
        if chosen is None:
            chosen = ("grad_latent", ("glat", gid), g_z - np.log(2.0), "gradient_latent_channel")
        ev_rec["outcome"] = chosen[0]; ev_rec["expr"] = repr(chosen[1]); self.events.append(ev_rec)
        if w_out is not None:
            self.S[j] = [e for e in feats if key(e) != key(w_out)]
            tg[j].set_cols(tg[j].cols[:nb] + [ev.col(e) for e in self.S[j]])
            self.log.append(dict(event="representation_swap", target=j, out=repr(w_out), inp=repr(chosen[1]), born=born))
        self._admit(ev, tg, j, chosen[1], chosen[2], born, how=chosen[0])
        return True

    def _fix_lat(self, lid):
        """store latent weights in the registry layout used by the evaluator: W (K, B) raw, mu = 0, sd = 1."""
        L = self.reg.lat[lid]
        L["mu"] = np.zeros_like(L["W"]); L["sd"] = np.ones_like(L["W"])

    # ------------------------------------------------------------ revision (ported from CPS-0)
    def _refine(self, ev, t, e):
        for path in _pole_paths(e):
            def f(p):
                c = ev.col(_set_pole(e, path, p))[:, None]
                return float(t.gains(c)[0])
            lo, hi, gr = 0.3, 1.0, (np.sqrt(5) - 1) / 2
            a, b = hi - gr * (hi - lo), lo + gr * (hi - lo); fa, fb = f(a), f(b)
            for _ in range(14):
                if fa > fb:
                    hi, b, fb = b, a, fa; a = hi - gr * (hi - lo); fa = f(a)
                else:
                    lo, a, fa = a, b, fb; b = lo + gr * (hi - lo); fb = f(b)
            cur = _get_pole(e, path)
            best = max([(f(cur), cur), (fa, a), (fb, b), (f(1.0), 1.0)])
            e = _set_pole(e, path, float(best[1]))
        return e

    def _swap(self, ev, t, j, born, passes=2):
        C = self._cands(); cost = np.log(len(C))
        for _ in range(passes):
            improved = False
            i = -1
            while i + 1 < len(self.S[j]):
                i += 1
                self._chk()
                cur = self.S[j]
                rest = cur[:i] + cur[i + 1:]
                base_cols = t.cols[:len(t.cols) - len(cur)]
                t.set_cols(base_cols + [ev.col(e) for e in rest])
                have = {key(x) for x in rest}
                cand = [c for c in C if key(c) not in have]
                g = np.concatenate([t.gains(np.stack([ev.col(c) for c in cand[c0:c0 + 1500]], 1))
                                    for c0 in range(0, len(cand), 1500)]) - cost
                self.n_cand_evals += len(cand)
                gi = int(np.argmax(g))
                gcur = float(t.gains(ev.col(cur[i])[:, None])[0]) - cost
                protected = uses(cur[i], "lat") or uses(cur[i], "glat") or uses(cur[i], "kern")
                if g[gi] > gcur + 1e-6 and key(cand[gi]) != key(cur[i]) and not protected:
                    new = cand[gi]
                    if self.cfg.refine:
                        new = self._refine(ev, t, new)
                    cur = rest[:i] + [new] + rest[i:]
                    improved = True
                    self.log.append(dict(event="swap", target=j, out=repr(self.S[j][i]), inp=repr(new), born=born))
                    self.birth.setdefault(key(new), born)
                elif float(t.gains(ev.col(cur[i])[:, None])[0]) - (0.0 if protected else cost) <= 0:
                    cur = rest
                    self.log.append(dict(event="delete", target=j, out=repr(self.S[j][i]), born=born))
                    improved = True
                    i -= 1
                self.S[j] = cur
                t.set_cols(base_cols + [ev.col(e) for e in cur])
            if not improved:
                break

    def _add_items(self, feats, j, gain, born):
        for f in feats:
            for s in subexprs(f) + [l for l in leaves(f) if l[0] in ("lat", "glat")]:
                k = key(s)
                if k in self.item_meta or len(self.items) >= self.cfg.max_items:
                    continue
                self.items.append(s)
                self.item_meta[k] = dict(gain=float(gain), born=born, target=j, depth=depth(s), act=has_act(s))

    # ------------------------------------------------------------ prediction
    def predict_nmse(self, ev_tr, ev_te, targets):
        out = {}
        for j in targets:
            feats = self.S.get(j, [])
            cols = lambda ev: self._base(ev, j) + [ev.col(e) for e in feats]
            ytr, yte = self._y(ev_tr, j), self._y(ev_te, j)
            p = fit_predict(cols(ev_tr), ytr, cols(ev_te))
            out[j] = float(((p - yte) ** 2).mean() / yte.var())
        return out

    def all_structures(self):
        return [f for fs in self.S.values() for f in fs]

    def export(self):
        """knowledge components with provenance (JSON-serialisable)."""
        return dict(structures={str(j): [repr(f) for f in fs] for j, fs in self.S.items()},
                    created_operators={k: dict(b={str(d): v for d, v in x["b"].items()}, a=list(x["a"]), born=x.get("born"),
                                               origin=x.get("origin"), provenance="CORE_GENERATED" if x.get("origin") != "HUMAN" else "HUMAN_SPECIFIED_PRIOR")
                                       for k, x in self.reg.kern.items() if x.get("status") == "admitted"},
                    latents={k: dict(sources=[repr(s) for s in x["sources"]], born=x.get("born"), target=x.get("target"),
                                     G_cf=x.get("G_cf"), provenance="CORE_GENERATED") for k, x in self.reg.lat.items()},
                    grad_latents={k: dict(born=x["born"], target=x["target"], G_cf=x["G_cf"], info=x["info"], items=x["items"],
                                          provenance="CORE_GENERATED (gradient, approved path)") for k, x in self.reg.glat.items()},
                    grad_fits=self.grad_fits,
                    events=self.events, n_items=len(self.items))


def _pole_paths(e, path=()):
    t = e[0]
    if t in ("ch", "act", "lat", "glat"):
        return []
    if t == "prod":
        return _pole_paths(e[1], path + (1,)) + _pole_paths(e[2], path + (2,))
    if t == "kern":
        return _pole_paths(e[2], path + (2,))
    return [path] + _pole_paths(e[2], path + (2,))


def _set_pole(e, path, p):
    if not path:
        return ("leak", p, e[2])
    l = list(e); l[path[0]] = _set_pole(e[path[0]], path[1:], p); return tuple(l)


def _get_pole(e, path):
    return e[1] if not path else _get_pole(e[path[0]], path[1:])
