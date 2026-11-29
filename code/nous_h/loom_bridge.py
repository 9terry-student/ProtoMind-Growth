"""LOOM <-> learned-coordinate bridge (R004 NOUS-LOOM-H).

* install(): lets R003's LoomCore host LEARNED blocks without changing R003 files:
    - learned recurrent block = 'res' coordinates whose block dict carries a `step` function (frozen GRU);
      LiftSet.res_series / Predictor.rollout / LoomCore.model_floats dispatch on it. Random reservoir blocks
      (R003 LOOM-R) take the original code path unchanged (regression check: R003 root 942001 -> 0 diffs).
* enc_block / rec_block: expose a trained NousH as LOOM candidate coordinates.
* LoomH(LoomCore): learned coordinates do not count against the grammar's max_coords prior and are not
  abstracted into the R003 template library (they are not grammar expressions).
* offer(): a learned block enters LOOM exactly like a grammar candidate: SHADOW now, LIVE only if the
  prospective test on episodes that arrive AFTER its birth improves k-step observation prediction >= 2%.
* defect_table(): LOOM -> JEPA feedback F2, per-time k-step closure defect of the current LIVE system.
Provenance: EXTERNAL_RESEARCH_AGENT.
"""
import numpy as np
from loom0 import core as LC
from loom0.core import LoomCore, LiftSet, Predictor, Coord, stack_transitions, fit_ops
from . import ad
from .ad import V
from .lift_ad import LiftAD

_ORIG = {}


def install():
    if _ORIG:
        return
    _ORIG["res_series"] = LiftSet.res_series
    _ORIG["rollout"] = Predictor.rollout
    _ORIG["model_floats"] = LoomCore.model_floats

    def res_series(blk, O, A):
        if "step" not in blk:
            return _ORIG["res_series"](blk, O, A)
        T = len(A); R = np.zeros((T + 1, blk["N"]))
        for t in range(T):
            R[t + 1] = blk["step"](R[t][None], O[t][None], np.array([A[t]]))[0]
        return R

    def rollout(self, P0, futA, mode=None):
        if not any("step" in blk for blk, _ in self.res) and getattr(self, "guard", None) is None:
            return _ORIG["rollout"](self, P0, futA, mode)
        mode = self.mode if mode is None else mode
        lift, K = self.lift, self.K
        N, H = futA.shape
        P = P0.copy(); out = np.zeros((N, H, lift.d_o))
        for j in range(H):
            a = futA[:, j]
            Y = np.zeros((N, len(self.tgt)))
            for b in range(lift.m):
                idx = a == b
                if idx.any():
                    Y[idx] = P[idx] @ K[b]
            Y = np.clip(np.nan_to_num(Y, nan=0.0, posinf=1e4, neginf=-1e4), -1e4, 1e4)
            o_hat = Y[:, self.obs_pos]; out[:, j] = o_hat
            Pn = np.zeros_like(P)
            if mode == "linear":
                Pn[:, 0] = 1.0; Pn[:, self.tgt] = Y
            else:
                g = getattr(self, "guard", None)
                if g is not None:      # knowledge validity domain: coordinates evaluated inside the observed support
                    Pn[:, self.meas] = lift.eval_meas(np.clip(o_hat, g[0], g[1]))[:, self.meas]
                    Pn[:, 1:1 + lift.d_o] = o_hat
                else:
                    Pn[:, self.meas] = lift.eval_meas(o_hat)[:, self.meas]
            for k in self.mem:
                lam, src = lift.coords[k].args
                u = (a == src[1]).astype(float) if src[0] == "act" else P[:, src[1]]
                Pn[:, k] = lam * P[:, k] + u
            for blk, idxs in self.res:
                R = P[:, idxs]
                if "step" in blk:
                    Pn[:, idxs] = blk["step"](R, P[:, 1:1 + lift.d_o], a)
                else:
                    uin = np.hstack([(P[:, 1:1 + lift.d_o] - blk["mu"]) / blk["sd"], np.eye(blk["m"])[a]])
                    Pn[:, idxs] = (1 - blk["leak"]) * R + blk["leak"] * np.tanh(R @ blk["W"].T + uin @ blk["U"].T + blk["b"])
            P = np.clip(Pn, -1e4, 1e4)
        return out

    def model_floats(self):
        d, q = self.lift.d, len(self.lift.tgt_idx())
        par = 0; seen = set()
        for c in self.lift.coords:
            if c.kind == "tanh":
                par += self.d_o * 3 + 1
            elif c.kind in ("prod", "gate", "mem"):
                par += 2
            elif c.kind == "tanh_enc":
                w = c.args[0]
                if id(w) not in seen:
                    seen.add(id(w)); par += w.n_params
            elif c.kind == "res":
                blk = c.args[0]
                if "step" in blk:
                    if blk["id"] not in seen:
                        seen.add(blk["id"]); par += blk["n_params"]
                else:
                    par += int((blk["W"][c.args[1]] != 0).sum()) + blk["U"].shape[1] + 2
        return self.m * d * q + par

    LiftSet.res_series = staticmethod(res_series)
    Predictor.rollout = rollout
    LoomCore.model_floats = model_floats


class EncWrapper:
    """Frozen Markov encoder of a trained NousH, as LOOM measurement coordinates (kind 'tanh_enc')."""

    def __init__(self, model):
        self.mu, self.sd = model.mu.copy(), model.sd.copy()
        self.p = {k: model.p[k].v.copy() for k in ("W1", "b1", "W2", "b2")}
        self.k = model.kz
        self.n_params = int(sum(v.size for v in self.p.values()))
        self._ck = None; self._cz = None

    def encode(self, O):
        key = (id(O), O.shape, float(O.ravel()[0]), float(O.ravel()[-1]))
        if key != self._ck:
            X = (O - self.mu) / self.sd; p = self.p
            self._cz = np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]; self._ck = key
        return self._cz, None

    def encode_ad(self, o_raw):
        p = {k: V(v) for k, v in self.p.items()}
        x = ad.mul(ad.add(o_raw, V(-self.mu)), V(1.0 / self.sd))
        return ad.tanh(x @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]


def enc_block(model, bid):
    w = EncWrapper(model)
    return [Coord("tanh_enc", (w, j), f"enc{bid}[{j}]", origin="nous_h") for j in range(w.k)]


def rec_block(model, bid):
    """Frozen learned recurrent coordinates h_{t+1} = GRU(h_t, [x_t, e(a_t)]) as a LOOM 'res' block with a step fn."""
    pr = {k: model.p[k].v.copy() for k in model.gru.p}
    mu, sd, m, kh = model.mu.copy(), model.sd.copy(), model.m, model.kh
    from .model import GRUCell
    cell = GRUCell(model.d_o + m, kh, np.random.default_rng(0), pre="g_")
    for k in cell.p:
        cell.p[k] = V(pr[k])
    oh = np.eye(m)

    def step(R, O, a):
        return cell.np_step(R, np.hstack([(O - mu) / sd, oh[np.asarray(a, int)]]))

    def step_ad(R, o_raw, a):
        x = ad.mul(ad.add(o_raw, V(-mu)), V(1.0 / sd))
        return cell(R, ad.concat([x, V(oh[np.asarray(a, int)])], -1))

    blk = dict(id=f"L{bid}", N=kh, m=m, step=step, step_ad=step_ad, learned=True,
               n_params=int(sum(v.size for v in pr.values())), mu=mu, sd=sd)
    return [Coord("res", (blk, u), f"rec{bid}[{u}]", origin="nous_h") for u in range(kh)]


class LoomH(LoomCore):
    BASE_MAX = 24

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for f in ("enc", "rec"):
            self.fam_outcomes.setdefault(f, [0, 0])
            self.library.fam.setdefault(f, [1.0, 1.0])

    def n_learned(self):
        return sum(1 for c in self.lift.coords if c.kind == "tanh_enc")

    K_ADM_LEARNED = 10      # learned blocks are admitted at the horizon they are used and trained for (R003-04 bottleneck 2)

    def grammar_round(self):
        self.cfg["max_coords"] = self.BASE_MAX + self.n_learned()
        self._admit_learned()
        return super().grammar_round()

    def _admit_learned(self):
        """Prospective admission of learned blocks (same rule as R003 for grammar candidates: operators fit on
        pre-birth data, judged on post-birth data, gain >= gamma_adm; min over rollout modes), at horizon K_ADM_LEARNED."""
        n_ep = len(self.eps); keep = []
        for sh in self.shadows:
            if sh["fam"] not in ("enc", "rec") or n_ep - sh["born_ep"] < self.cfg["adm_min_eps"]:
                keep.append(sh); continue
            pre, post = self.eps[: sh["born_ep"]], self.eps[sh["born_ep"]:]
            coords = self._rebase(sh)
            if coords is None:
                self.log.append(dict(ep=n_ep, ev="shadow_dropped", sig=sh["sig"])); continue
            k = self.K_ADM_LEARNED
            base = self._fit(self.lift, pre)
            e0 = min(self._kerr(base, post, k).values())
            L2 = self._lift_after(coords)
            pre2 = self._with_cols(pre, self._cand_cols(coords, pre, L2))
            post2 = self._with_cols(post, self._cand_cols(coords, post, L2))
            p2 = Predictor(L2, fit_ops(*self._xy(pre2, L2), self.m, self.ridge), "linear", self.obs_sd())
            e1 = min(self._kerr(p2, post2, k).values())
            gain = (e0 - e1) / e0
            ev = "PROMOTE" if gain >= self.cfg["gamma_adm"] else "REJECT"
            if ev == "PROMOTE":
                self._promote(coords)
            self.fam_outcomes[sh["fam"]][0 if ev == "PROMOTE" else 1] += 1
            self.log.append(dict(ep=n_ep, ev=ev, sig=coords[-1].sig, fam=sh["fam"], gain_prospective=gain, k_adm=k,
                                 gain_selection=sh["sel_gain"], audit=dict(born_ep=sh["born_ep"], n_pre=len(pre), n_post=len(post))))
        self.shadows = keep

    def end_life(self):
        saved = self.lift.coords
        self.lift.coords = [c for c in saved if c.origin != "nous_h"]
        try:
            return super().end_life()
        finally:
            self.lift.coords = saved

    def learned_live(self):
        return sorted({c.sig.split("[")[0] for c in self.lift.coords if c.origin == "nous_h"})


def offer(core, coords, fam, note=""):
    """Learned block -> SHADOW (born now). Selection gain on pre-birth data is logged only (no gating here: the
    gradient learner already used all pre-birth data; the decision is the prospective test)."""
    tr, va = core._split(core.eps)
    base = core._fit(core.lift, tr)
    k = getattr(core, "K_ADM_LEARNED", core.cfg["k_sel"]); ks = core.cfg["k_sel"]; core.cfg["k_sel"] = k
    e0 = min(core._kerr(base, va, k).values())
    try:
        g, e, errs = core._full_eval(dict(coords=coords, fam=fam), tr, va, e0)
        core.cfg["k_sel"] = ks
    except Exception as ex:          # recorded, not hidden
        core.cfg["k_sel"] = ks
        g, errs = float("nan"), dict(error=repr(ex))
    n_ep = len(core.eps)
    core.shadows.append(dict(coords=coords, fam=fam, born_ep=n_ep, sel_gain=g, sig=coords[-1].sig,
                             base_sigs=[c.sig for c in core.lift.coords], template=None))
    core.log.append(dict(ep=n_ep, ev="OFFER_LEARNED", sig=coords[-1].sig, fam=fam, sel_gain=g, note=note,
                         modes={k: v for k, v in errs.items()} if isinstance(errs, dict) else None))
    return g


def defect_table(core, k=3):
    """Per-episode, per-start k-step observation error of the current LIVE system (fit on all own data)."""
    pred = core._fit(core.lift, core.eps)
    sd = pred.obs_sd
    for e in core.eps:
        T = len(e["A"]); starts = np.arange(0, T - k + 1)
        P0 = e["Psi"][starts]; FA = np.array([e["A"][t:t + k] for t in starts]); FO = np.array([e["O"][t + 1:t + k + 1] for t in starts])
        errs = {md: (((pred.rollout(P0, FA, md) - FO) / sd) ** 2).mean(axis=(1, 2)) for md in ("linear", "relift")}
        dfc = np.minimum(errs["linear"], errs["relift"])
        full = np.full(T + 1, dfc.mean()); full[starts] = dfc
        e["defect"] = full
    allv = np.concatenate([e["defect"] for e in core.eps])
    return float(allv.mean())


def loom_structure(core):
    """F5: LOOM's own structural evidence -> which learned block type to grow (history vs Markov)."""
    live = [c for c in core.lift.coords if c.origin != "nous_h"]
    n_mem = sum(1 for c in live if c.kind in ("mem", "res"))
    n_meas = sum(1 for c in live if c.kind in ("prod", "tanh", "gate"))
    prom = [ev for ev in core.log if ev.get("ev") == "PROMOTE"]
    fam_mem = sum(1 for ev in prom if ev.get("fam") in ("mem", "res"))
    fam_meas = sum(1 for ev in prom if ev.get("fam") in ("prod", "tanh", "gate"))
    # Markov block only when LOOM has positive evidence for measurement structure and none for history;
    # otherwise (history evidence, or no evidence yet) the general block (Markov + recurrent) is grown.
    history = not ((n_meas + fam_meas) > 0 and (n_mem + fam_mem) == 0)
    return dict(history=bool(history), n_mem=n_mem, n_meas=n_meas, prom_mem=fam_mem, prom_meas=fam_meas)
