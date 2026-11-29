"""Differentiable evaluation of a frozen LOOM LIVE lift (R004 feedback path F1: knowledge-conditioned coordinates).

Given a frozen copy of the Core's LIVE LiftSet, `step` advances the full LOOM coordinate vector one time step
exactly as loom0.core.Predictor.rollout does in relift mode (measurement coordinates from the new observation;
linear memory  z <- lam z + u ; recurrent blocks from the previous observation and action), but as nous_h.ad
graph nodes so gradients flow from a multi-step loss through the LIVE coordinates into the learned encoder.
LOOM's coordinates themselves have no trainable parameters here (they are knowledge, held fixed).
Provenance: EXTERNAL_RESEARCH_AGENT.
"""
import numpy as np
from . import ad
from .ad import V, concat, tanh, mul, add


class LiftAD:
    def __init__(self, lift):
        self.lift = lift                        # frozen LiftSet copy (coords list is not mutated afterwards)
        self.d_o, self.m = lift.d_o, lift.m
        self.coords = list(lift.coords)
        self.extra = [k for k, c in enumerate(self.coords) if c.kind not in ("const", "obs")]
        self.ne = len(self.extra)
        self.guard = None                       # (lo, hi): knowledge validity domain = observed support of the Core's data

    def set_guard(self, O_all, margin=0.05):
        lo, hi = O_all.min(0), O_all.max(0); span = hi - lo
        self.guard = (lo - margin * span, hi + margin * span)

    def step(self, Pprev, o_new, a_prev):
        """Pprev: V (N, d_L) LOOM coordinates at time t; o_new: V (N, d_o) raw observation at t+1 (predicted);
        a_prev: np ints (N,) action at t. Returns V (N, d_L) at t+1."""
        N = o_new.shape[0]
        cols = [None] * len(self.coords)
        res_cache = {}
        o_obs = o_new
        if self.guard is not None:               # LOOM coordinates are evaluated only inside their support
            o_new = ad.clip(o_new, self.guard[0], self.guard[1])
        o_np = o_new.v
        for k, c in enumerate(self.coords):
            kd = c.kind
            if kd == "const":
                cols[k] = V(np.ones((N, 1)))
            elif kd == "obs":
                cols[k] = o_obs[:, c.args[0]:c.args[0] + 1]
            elif kd == "prod":
                cols[k] = mul(cols[c.args[0]], cols[c.args[1]])
            elif kd == "tanh":
                w, b, mu, sd = c.args
                cols[k] = tanh(ad.matmul(mul(add(o_new, V(-mu)), V(1.0 / sd)), V(w[:, None])) + b)
            elif kd == "gate":
                i, thr, src = c.args
                cols[k] = mul(cols[src], V((o_np[:, i:i + 1] > thr).astype(float)))
            elif kd == "tanh_enc":
                model, j = c.args
                cols[k] = model.encode_ad(o_new)[:, j:j + 1]
            elif kd == "mem":
                lam, src = c.args
                u = V((a_prev == src[1]).astype(float)[:, None]) if src[0] == "act" else Pprev[:, src[1]:src[1] + 1]
                cols[k] = add(mul(Pprev[:, k:k + 1], lam), u)
            elif kd == "res":
                blk, uidx = c.args
                bid = blk["id"]
                if bid not in res_cache:
                    idxs = [kk for kk, cc in enumerate(self.coords) if cc.kind == "res" and cc.args[0]["id"] == bid]
                    R = concat([Pprev[:, kk:kk + 1] for kk in idxs], -1)
                    oprev = Pprev[:, 1:1 + self.d_o]
                    oh = np.eye(blk["m"])[a_prev]
                    if "step_ad" in blk:
                        Rn = blk["step_ad"](R, oprev, a_prev)
                    else:
                        uin = concat([mul(add(oprev, V(-blk["mu"])), V(1.0 / blk["sd"])), V(oh)], -1)
                        Rn = add(mul(R, 1 - blk["leak"]), mul(tanh(add(ad.matmul(R, V(blk["W"].T)), add(ad.matmul(uin, V(blk["U"].T)), V(blk["b"])))), blk["leak"]))
                    res_cache[bid] = (Rn, idxs)
                Rn, idxs = res_cache[bid]
                cols[k] = Rn[:, idxs.index(k):idxs.index(k) + 1]
            else:
                raise ValueError(kd)
        return concat(cols, -1)
