"""KRO learner: NumPy port of the v2.6 KRC model + v2.7 lifecycle + v2.8 CRG edges, with v2.9 additions.

Port scope (verbatim semantics unless noted):
  * omega_v26_krc_core.OmegaV26KRCModel: GRU belief, base MLP, twin heads, logvar/res/aux heads,
    FunctionalRevision (context gate, raw branch, bilinear parent branch, output), immutable archive,
    autonomous Ridge-R^2 parent selection, replay, all training losses.
  * lifecycle_v27.update_revisions with hold_slots=1, mechanism='aux' (additive).
  * core_v28.CRG: identity-seeded revision init, max_depth=3, candidate edge interventions.
  Not ported (unused by v2.9): StructuralReparamBank probe adapter, ELP inquiry state, orthogonal/convex mixes.
v2.9 additions are NON-causal instrumentation unless an intervention is explicitly installed:
  gate_log (every residual-gate component every block), learnability audit probes, parent-criterion scores,
  generalized bus interventions (blocked/sham/flat/reorg/subset), re-parenting of a candidate in forks.
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np

import ag
from ag import V, cat, clamp, const, exp, linear, mean, relu, sigmoid, silu, softplus, square, tanh

OBS, ACT = 4, 3
TRACE = OBS * 3 + ACT * 2
MAX_PARENTS = 3
LOG2PI = math.log(2 * math.pi)


def seed_int(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


CFG = dict(hidden=60, mlp=64, max_rev=8, rank=12, ctx_hidden=14, enable_rev=True, compose=True,
           anti_off=0.25, replay_cap=64, replay_w=0.5, lr_base=3.5e-3, lr_rev=7.0e-3, epochs=6,
           spawn_resid=0.0035, spawn_rel=1.03, parent_r2=0.025, novelty=0.15, hold_min=2,
           prov_gain=0.016, prov_se=1.85, ctx_active=0.10, cert_null=0.010, cert_wealth=2.20,
           cert_min_active=2, harm_delta=0.015, harm_cusum=0.12, react_gain=0.04, max_depth=3)

ARMS = {
    "CRG": dict(),
    "NoComposition": dict(compose=False),
    "MonoSame": dict(max_rev=0, enable_rev=False, compose=False, anti_off=0.0),
    "MonoActive": dict(hidden=70, mlp=78, max_rev=0, enable_rev=False, compose=False, anti_off=0.0),
    "MonoMax": dict(hidden=88, mlp=104, max_rev=0, enable_rev=False, compose=False, anti_off=0.0),
    "MonoReplay": dict(hidden=70, mlp=78, max_rev=0, enable_rev=False, compose=False, anti_off=0.0, replay_cap=256),
}


def trace_of(obs, act):
    """compute_invariant_trace: (B,T,18) = [o, ema.5, ema.85, a_t, a_{t-1}]."""
    B, T, _ = act.shape
    o = obs[:, :-1]
    a_prev = np.concatenate([np.zeros((B, 1, ACT)), act[:, :-1]], axis=1)
    e5 = o[:, 0].copy(); e85 = o[:, 0].copy()
    E5 = np.zeros_like(o); E85 = np.zeros_like(o)
    for t in range(T):
        e5 = 0.5 * e5 + 0.5 * o[:, t]
        e85 = 0.85 * e85 + 0.15 * o[:, t]
        E5[:, t] = e5; E85[:, t] = e85
    return np.concatenate([o, E5, E85, act, a_prev], axis=-1)


def nll_step(mu, lv, target):
    """gaussian_nll_per_step (mean over observation dims)."""
    t = const(target)
    return mean(0.5 * (LOG2PI + lv + square(t - mu) * exp(-1.0 * lv)), axis=-1)


def nll_np(mu, lv, target):
    return (0.5 * (LOG2PI + lv + (target - mu) ** 2 * np.exp(-lv))).mean(-1)


def torch_linear(rng, n_in, n_out, bias=True):
    b = 1.0 / math.sqrt(n_in)
    W = ag.param(rng.uniform(-b, b, size=(n_out, n_in)))
    return [W, ag.param(rng.uniform(-b, b, size=(n_out,)))] if bias else [W]


def xavier(rng, n_in, n_out, gain):
    b = gain * math.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-b, b, size=(n_out, n_in))


def lin(x, p):
    return linear(x, p[0], p[1] if len(p) > 1 else None)


def ridge_r2(X, Y, lam=1e-2):
    """compute_ridge_relevance_r2: chronological 70/30 split."""
    X = X.reshape(-1, X.shape[-1]); Y = Y.reshape(-1, Y.shape[-1])
    n = X.shape[0]; sp = int(0.7 * n)
    if sp < 10 or n - sp < 5:
        return 0.0
    Xtr, Xte, Ytr, Yte = X[:sp], X[sp:], Y[:sp], Y[sp:]
    xm, ym = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
    ss = float(((Yte - Yte.mean(0, keepdims=True)) ** 2).sum())
    if ss < 1e-10:
        return 0.0
    W = np.linalg.solve((Xtr - xm).T @ (Xtr - xm) + lam * np.eye(X.shape[1]), (Xtr - xm).T @ (Ytr - ym))
    return float(1.0 - (((Yte - ((Xte - xm) @ W + ym)) ** 2).sum()) / ss)


def novelty_np(parent_outs, child):
    if not parent_outs:
        return 1.0
    Y = child.reshape(-1, child.shape[-1])
    X = np.concatenate([p.reshape(-1, p.shape[-1]) for p in parent_outs], -1)
    yc = Y - Y.mean(0, keepdims=True)
    ss = float((yc ** 2).sum())
    if ss < 1e-10:
        return 0.0
    xc = X - X.mean(0, keepdims=True)
    W = np.linalg.solve(xc.T @ xc + 1e-4 * np.eye(xc.shape[1]), xc.T @ yc)
    r2 = max(0.0, min(1.0, 1.0 - float(((yc - xc @ W) ** 2).sum()) / ss))
    return 1.0 - r2


class Revision:
    FIELDS = ("status", "cid", "rev", "depth", "parents", "reason", "born", "hold_age", "active_blocks",
              "pos_active", "inactive_blocks", "e_cert", "s_harm", "dormant_streak", "last_gain", "last_ctx",
              "novelty", "cum_utility")

    def __init__(self, rank=12, ctx_hidden=14):
        self.rank, self.ctx_hidden = rank, ctx_hidden
        self.fdim = rank + OBS
        self.bus_dim = MAX_PARENTS * self.fdim
        self.p = {}
        self.reset(np.random.default_rng(0))
        self.status = "EMPTY"; self.cid = -1; self.rev = 0; self.depth = 0; self.parents = []
        self.reason = "NONE"; self.born = -1; self.hold_age = 0; self.active_blocks = 0; self.pos_active = 0
        self.inactive_blocks = 0; self.e_cert = 0.0; self.s_harm = 0.0; self.dormant_streak = 0
        self.last_gain = 0.0; self.last_ctx = 0.0; self.novelty = 1.0; self.cum_utility = 0.0
        self.edge = None
        self.witness = None

    def reset(self, rng):
        r, h, d = self.rank, self.ctx_hidden, self.bus_dim
        P = self.p
        P["c1W"] = ag.param(xavier(rng, TRACE, h, 0.8)); P["c1b"] = ag.param(np.zeros(h))
        P["c2W"] = ag.param(xavier(rng, h, 1, 0.5)); P["c2b"] = ag.param(np.full(1, -0.5))
        P["x1W"] = ag.param(xavier(rng, TRACE, 2 * r, 0.9)); P["x1b"] = ag.param(np.zeros(2 * r))
        P["x2W"] = ag.param(xavier(rng, 2 * r, r, 0.9)); P["x2b"] = ag.param(np.zeros(r))
        P["pf"] = ag.param(xavier(rng, d, r, 0.85)); P["pa"] = ag.param(xavier(rng, d, r, 0.85))
        P["pb"] = ag.param(xavier(rng, d, r, 0.85)); P["pp"] = ag.param(xavier(rng, r, r, 0.85))
        P["FW"] = ag.param(np.zeros((OBS, r))); P["Fb"] = ag.param(np.zeros(OBS))

    def params(self):
        return list(self.p.values())

    def n_params(self):
        return int(sum(v.data.size for v in self.p.values()))

    def forward(self, x, bus=None):
        """(c, phi, F) as V. x and bus are numpy arrays (constant)."""
        P = self.p
        xv = const(x)
        c = sigmoid(linear(tanh(linear(xv, P["c1W"], P["c1b"])), P["c2W"], P["c2b"]))
        hx = linear(silu(linear(xv, P["x1W"], P["x1b"])), P["x2W"], P["x2b"])
        if bus is not None:
            m = (np.abs(bus).sum(-1, keepdims=True) > 0).astype(float)
            bv = const(bus)
            q = tanh(linear(bv, P["pf"]) + linear(linear(bv, P["pa"]) * linear(bv, P["pb"]), P["pp"])) * const(m)
            phi = tanh(hx + q)
        else:
            phi = tanh(hx)
        F = linear(phi, P["FW"], P["Fb"])
        return c, phi, F

    def forward_np(self, x, bus=None):
        with ag.no_grad():
            c, phi, F = self.forward(x, bus)
        return c.data, phi.data, F.data

    def frozen_copy(self):
        snap = copy.deepcopy(self)
        for v in snap.p.values():
            v.req = False
        return snap


class Learner:
    def __init__(self, root, arm="CRG", **override):
        self.arm = arm
        self.root = int(root)
        cfg = dict(CFG); cfg.update(ARMS[arm]); cfg.update(override)
        self.cfg = cfg
        D, M = cfg["hidden"], cfg["mlp"]
        init_name = "KRC_Unified" if cfg["enable_rev"] else arm
        rng = np.random.default_rng(seed_int("kro_init", init_name, root))
        b = 1.0 / math.sqrt(D)
        self.gru = [ag.param(rng.uniform(-b, b, size=s)) for s in ((3 * D, OBS + ACT), (3 * D, D), (3 * D,), (3 * D,))]
        u = D + OBS + ACT
        self.fc1 = torch_linear(rng, u, M); self.fc2 = torch_linear(rng, M, D)
        self.h1 = torch_linear(rng, D, D // 2) + torch_linear(rng, D // 2, OBS)
        self.h2 = torch_linear(rng, D, D // 2) + torch_linear(rng, D // 2, OBS)
        self.lv = torch_linear(rng, D, OBS); self.lv[1].data[:] = -1.2
        self.res = torch_linear(rng, D, 1); self.res[0].data[:] = 0; self.res[1].data[:] = 0
        self.aux = torch_linear(rng, D, OBS) if cfg["enable_rev"] else None
        self.revisions = [Revision(cfg["rank"], cfg["ctx_hidden"]) for _ in range(cfg["max_rev"])]
        self.archive = {}
        self.opt = ag.Adam(self.base_params(), cfg["lr_base"])
        self.replay = []
        self.replay_rng = np.random.default_rng(seed_int("kro_replay", init_name, root))
        self.next_cid = 1
        self.block = 0
        self.events = []
        self.gate_log = []
        self.selection_log = []
        self.hidden_parent = None
        self.hold_updates = 0
        self.steps_train = 0
        self.flops = 0.0
        self.audit = None  # callable(model, ctx) -> dict, optional non-causal probe
        self.audit_log = []

    # ------------------------------------------------------------------ parameters / accounting
    def base_params(self):
        ps = list(self.gru) + self.fc1 + self.fc2 + self.h1 + self.h2 + self.lv + self.res
        if self.aux is not None:
            ps += self.aux
        return ps

    def n_base(self):
        return int(sum(p.data.size for p in self.base_params()))

    def active_params(self):
        per = self.revisions[0].n_params() if self.revisions else 0
        n = sum(r.status in ("PROVISIONAL", "CERTIFIED") for r in self.revisions)
        return self.n_base() + n * per

    def log(self, action, **kw):
        self.events.append({"block": self.block, "action": action, **kw})

    # ------------------------------------------------------------------ knowledge evaluation
    def eval_archive(self, trace):
        cache = {}
        for key, rev in sorted(self.archive.items(), key=lambda kv: kv[1].depth):
            bus = self.bus(trace, rev, cache)
            cache[key] = rev.forward_np(trace, bus)
            self.flops += 2.0 * rev.n_params() * trace.shape[0] * trace.shape[1]
        return cache

    @staticmethod
    def feat(entry):
        c, phi, F = entry
        return np.concatenate([c * phi, c * F], -1)

    def bus(self, trace, rev, cache, parents=None):
        """_assemble_parent_bus with the candidate's (optional) intervention applied."""
        parents = rev.parents if parents is None else parents
        if not parents:
            return None
        d = rev.fdim
        out = np.zeros(trace.shape[:-1] + (MAX_PARENTS * d,))
        for i, k in enumerate(parents[:MAX_PARENTS]):
            if k in cache:
                out[..., i * d:(i + 1) * d] = self.feat(cache[k])
        e = rev.edge
        if e is None or e["mode"] == "real":
            return out
        mode, slots = e["mode"], e.get("slots", "all")
        idx = range(len(parents)) if slots == "all" else slots
        if mode == "block_all":
            return np.zeros_like(out)
        if mode == "reorg":
            R = e["reorg"]
            allf = np.concatenate([self.feat(cache[k]) if k in cache else np.zeros(trace.shape[:-1] + (d,))
                                   for k in R["keys"]], -1)
            z = (allf.reshape(-1, allf.shape[-1]) - R["mean"]) @ R["W"].T
            new = np.zeros_like(out)
            new[..., :d] = z.reshape(trace.shape[:-1] + (d,))
            return new
        for i in idx:
            sec = slice(i * d, (i + 1) * d)
            real = out[..., sec]
            if mode == "blocked":
                out[..., sec] = 0.0
            elif mode == "sham":
                hsh = hashlib.blake2s(np.ascontiguousarray(trace).tobytes(), digest_size=8).hexdigest()
                g = np.random.default_rng(seed_int("kro_sham", self.root, rev.cid, rev.rev, i, hsh))
                rnd = g.normal(size=real.shape)
                rms = math.sqrt(float((real ** 2).sum(-1).mean()))
                out[..., sec] = rnd * rms / np.maximum(np.linalg.norm(rnd, axis=-1, keepdims=True), 1e-12)
            elif mode == "flat":
                fk = e["flat"][i]
                if fk is not None and fk in self.archive:
                    out[..., sec] = self.feat(self.archive[fk].forward_np(trace, None))
            else:
                raise ValueError(mode)
        return out

    # ------------------------------------------------------------------ forward
    def forward(self, obs, act, train_rev=False):
        B, T, _ = act.shape
        o = obs[:, :-1]
        a_prev = np.concatenate([np.zeros((B, 1, ACT)), act[:, :-1]], axis=1)
        h = ag.gru(np.concatenate([o, a_prev], -1), *self.gru)
        u = cat([h, const(o), const(act)], -1)
        zb = silu(lin(silu(lin(u, self.fc1)), self.fc2))
        d1 = lin(silu(lin(zb, self.h1[:2])), self.h1[2:])
        d2 = lin(silu(lin(zb, self.h2[:2])), self.h2[2:])
        ov = const(o)
        mu_base = ov + 0.5 * (d1 + d2)
        mu_aux = (ov + lin(zb, self.aux)) if self.aux is not None else mu_base
        lv = clamp(lin(zb, self.lv), -5.5, 2.5)
        res = softplus(lin(zb, self.res))
        trace = trace_of(obs, act)
        mu, mu1, mu2 = mu_base, ov + d1, ov + d2
        deltas, ctxs = {}, {}
        if self.cfg["enable_rev"]:
            cache = self.eval_archive(trace)
            for i, r in enumerate(self.revisions):
                if r.status == "CERTIFIED":
                    k = (r.cid, r.rev)
                    if k in cache:
                        c, _, F = cache[k]
                    else:
                        c, _, F = r.forward_np(trace, self.bus(trace, r, cache))
                    contrib = const(c * F); cv = c
                elif r.status == "PROVISIONAL":
                    bus = self.bus(trace, r, cache) if self.cfg["compose"] else None
                    c, _, F = r.forward(trace, bus)
                    contrib = c * F; cv = c.data
                else:
                    continue
                mu = mu + contrib; mu1 = mu1 + contrib; mu2 = mu2 + contrib
                deltas[i] = contrib; ctxs[i] = cv
        return {"mu": mu, "mu_base": mu_base, "mu_aux": mu_aux, "mu1": mu1, "mu2": mu2, "lv": lv, "res": res,
                "trace": trace, "deltas": deltas, "ctxs": ctxs, "zb": zb}

    def predict(self, obs, act):
        with ag.no_grad():
            out = self.forward(obs, act)
        return out

    # ------------------------------------------------------------------ replay
    def add_replay(self, obs, act):
        cap = self.cfg["replay_cap"]
        for b in range(obs.shape[0]):
            item = (obs[b:b + 1].copy(), act[b:b + 1].copy())
            if len(self.replay) < cap:
                self.replay.append(item)
            else:
                self.replay[int(self.replay_rng.integers(cap // 4, cap))] = item

    def sample_replay(self, n):
        if not self.replay:
            return None
        k = min(n, len(self.replay))
        idx = self.replay_rng.choice(len(self.replay), size=k, replace=False)
        return (np.concatenate([self.replay[i][0] for i in idx]), np.concatenate([self.replay[i][1] for i in idx]))

    # ------------------------------------------------------------------ one lifetime block
    def train_block(self, obs, act, obs_v, act_v):
        cfg = self.cfg
        B, T, _ = act.shape
        self.steps_train += B * T
        self.block += 1
        mutable = []
        if cfg["enable_rev"]:
            x = trace_of(obs, act)
            for r in self.revisions:
                if r.status == "PROVISIONAL":
                    c = r.forward_np(x)[0]
                    if float(c.mean()) >= cfg["ctx_active"]:
                        mutable += r.params()
        ropt = ag.Adam(mutable, cfg["lr_rev"] * 0.5) if mutable else None
        base = self.base_params()
        target = obs[:, 1:]
        for ep in range(cfg["epochs"]):
            for p in base + mutable:
                p.grad = None
            out = self.forward(obs, act)
            lvd = ag.detach(out["lv"])
            loss = mean(nll_step(out["mu"], out["lv"], target))
            if cfg["anti_off"] > 0:
                loss = loss + cfg["anti_off"] * mean(nll_step(out["mu_aux"], lvd, target))
            l1 = nll_step(out["mu1"], lvd, target)
            l2 = nll_step(out["mu2"], lvd, target)
            m = (((np.arange(B) + ep) % 2) == 0).astype(float).reshape(B, 1)
            loss = loss + 0.35 * mean(const(m) * l1 + const(1 - m) * l2)
            sq = ((target - out["mu"].data) ** 2).mean(-1, keepdims=True)
            pv = np.exp(out["lv"].data).mean(-1, keepdims=True)
            unexp = np.maximum(sq - pv, 0.0)
            loss = loss + 0.20 * mean(square(out["res"] - const(unexp)))
            rep = self.sample_replay(max(2, B // 2))
            if rep is not None:
                ro, ra = rep
                rout = self.forward(ro, ra)
                loss = loss + cfg["replay_w"] * mean(nll_step(rout["mu"], rout["lv"], ro[:, 1:]))
            ag.backward(loss)
            ag.clip_grad_norm(base, 3.0)
            self.opt.step()
            if ropt is not None:
                ag.clip_grad_norm(mutable, 3.0)
                ropt.step()
            self.flops += 6.0 * self.n_base() * B * T
        self.add_replay(obs, act)
        if cfg["enable_rev"]:
            self.lifecycle(obs, act, obs_v, act_v)

    # ------------------------------------------------------------------ parent selection
    def relevance_scores(self, trace, resid, cache=None):
        cache = self.eval_archive(trace) if cache is None else cache
        scores = []
        for key, rev in self.archive.items():
            if rev.depth >= self.cfg["max_depth"]:
                continue
            f = self.feat(cache[key])
            s = ridge_r2(f, resid)
            mask = cache[key][0][..., 0] >= 0.15
            frac = float(mask.mean())
            if 0.05 <= frac < 0.85 and int(mask.sum()) >= 20:
                s = max(s, ridge_r2(f[mask], resid[mask]) * math.sqrt(frac))
            scores.append((s, key, rev.depth))
        scores.sort(key=lambda t: t[0], reverse=True)
        return scores

    def select_parents(self, trace, resid):
        if not self.cfg["compose"] or not self.archive:
            return [], 0
        scores = self.relevance_scores(trace, resid)
        chosen = [s for s in scores if s[0] >= self.cfg["parent_r2"] and s[1] != self.hidden_parent][:MAX_PARENTS]
        self.selection_log.append({"block": self.block, "scores": [(round(s, 5), list(k), d) for s, k, d in scores],
                                   "chosen": [list(c[1]) for c in chosen]})
        return [c[1] for c in chosen], 1 + max((c[2] for c in chosen), default=-1)

    def free_slot(self):
        for i, r in enumerate(self.revisions):
            if r.status == "EMPTY":
                return i
        sup = sorted((r.cum_utility, i) for i, r in enumerate(self.revisions) if r.status == "SUPERSEDED_DORMANT")
        return sup[0][1] if sup else None

    def spawn(self, slot, cid, rev, parents, depth, reason):
        key = (cid, rev)
        if key in self.archive or any((r.cid, r.rev) == key and r.status != "EMPTY" for r in self.revisions):
            return
        if key in parents or len(set(parents)) != len(parents) or len(parents) > MAX_PARENTS:
            raise ValueError("invalid parents")
        expect = 1 + max((self.archive[p].depth for p in parents), default=-1)
        if expect != depth or depth > self.cfg["max_depth"]:
            raise ValueError("invalid depth")
        r = self.revisions[slot]
        r.reset(np.random.default_rng(seed_int("kro_revision", self.root, cid, rev)))
        r.status = "SHADOW_HOLD"; r.cid = cid; r.rev = rev; r.parents = list(parents); r.depth = depth
        r.reason = reason; r.born = self.block; r.hold_age = 0; r.active_blocks = 0; r.pos_active = 0
        r.inactive_blocks = 0; r.e_cert = 0.0; r.s_harm = 0.0; r.dormant_streak = 0; r.novelty = 1.0
        r.cum_utility = 0.0; r.witness = None; r.edge = None
        self.log("SPAWN_REVISION", slot=slot, cid=cid, rev=rev, depth=depth, parents=[list(p) for p in parents],
                 reason=reason)

    def reparent(self, key, parents):
        """Fork-only: replace a fresh candidate's parent set (same identity, same identity-seeded init)."""
        r = self.revision_at(key, archived=False)
        if r is None or r.status != "SHADOW_HOLD" or r.hold_age:
            raise ValueError("Re-parenting must precede the first update")
        slot = self.revisions.index(r)
        r.status = "EMPTY"
        depth = 1 + max((self.archive[p].depth for p in parents), default=-1)
        self.events = [e for e in self.events if not (e["action"] == "SPAWN_REVISION" and (e["cid"], e["rev"]) == key)]
        self.spawn(slot, key[0], key[1], list(parents), depth,
                   "FUNC_COMPOSITIONAL_CHILD" if parents else "ROOT_DISCOVERY")

    def revision_at(self, key, archived=True):
        if archived and key in self.archive:
            return self.archive[key]
        return next((r for r in self.revisions if (r.cid, r.rev) == key and r.status != "EMPTY"), None)

    def root_ancestors(self, key):
        ps = self.archive[key].parents
        return {key} if not ps else set().union(*(self.root_ancestors(p) for p in ps))

    # ------------------------------------------------------------------ lifecycle (lifecycle_v27, hold_slots=1)
    def lifecycle(self, obs, act, obs_v, act_v):
        cfg = self.cfg
        B, T, _ = act.shape
        tgt, tgt_v = obs[:, 1:], obs_v[:, 1:]
        out = self.predict(obs, act)
        x = out["trace"]; mu = out["mu"].data; lv = out["lv"].data
        resid = tgt - mu
        sq = (resid ** 2).mean(-1, keepdims=True)
        pv = np.exp(lv).mean(-1, keepdims=True)
        excess = np.maximum(sq - 0.85 * pv, 0.0)
        arch = self.eval_archive(x)

        holds = [i for i, r in enumerate(self.revisions) if r.status == "SHADOW_HOLD"]
        for i in holds:
            r = self.revisions[i]
            r.hold_age += 1
            bus = self.bus(x, r, arch) if cfg["compose"] else None
            opt = ag.Adam(r.params(), cfg["lr_rev"])
            qthr = float(np.quantile(excess.reshape(-1), 0.65))
            yctx = (excess >= max(qthr, 0.010)).astype(float)
            nh = cfg.get("hold_updates", 5)
            self.hold_updates += nh
            for _ in range(nh):
                opt.zero_grad()
                c, _, F = r.forward(x, bus)
                lp = mean(nll_step(const(mu) + c * F, const(lv), tgt))
                lc = ag.bce(clamp(c, 1e-5, 1 - 1e-5), yctx) * 0.25
                ag.backward(lp + lc)
                ag.clip_grad_norm(r.params(), 3.0)
                opt.step()
                self.flops += 6.0 * r.n_params() * B * T

        # residual gate: every component logged every block (v2.9 instrumentation, non-causal)
        mean_ex = float(excess.mean())
        rel = float((sq / np.maximum(pv, 1e-5)).mean())
        q75, q25 = float(np.quantile(sq, 0.75)), float(np.quantile(sq, 0.25))
        qr = q75 / max(1e-6, q25)
        slot_free = self.free_slot()
        g = {"block": self.block, "holds": len(holds), "mean_ex": mean_ex, "rel_ratio": rel, "q_ratio": qr,
             "pass_ex": mean_ex >= cfg["spawn_resid"], "pass_rel": rel >= cfg["spawn_rel"], "pass_q": qr >= 1.9,
             "slot_free": slot_free is not None, "mse": float(sq.mean()), "pvar": float(pv.mean()),
             "n_archive": len(self.archive)}
        if cfg["compose"] and self.archive:
            sc = self.relevance_scores(x, resid, arch)
            g["relevance"] = [(round(s, 5), list(k), d) for s, k, d in sc]
            g["pass_parent"] = any(s >= cfg["parent_r2"] for s, _, _ in sc)
        spawned = None
        if cfg.get("gate", "residual") == "residual":
            if len(holds) < 1 and self.block >= 2:
                if g["pass_ex"] and g["pass_rel"] and g["pass_q"]:
                    if slot_free is not None:
                        parents, depth = self.select_parents(x, resid)
                        cid = self.next_cid; self.next_cid += 1
                        self.spawn(slot_free, cid, 1, parents, depth,
                                   "FUNC_COMPOSITIONAL_CHILD" if parents else "ROOT_DISCOVERY")
                        spawned = (cid, 1)
        elif len(holds) < 1 and self.block >= 2 and self.block % 2 == 0 and slot_free is not None:
            # v2.9 FU2: utility-gated generation. A probe candidate must pass the inherited PROVISIONAL
            # criteria on independent validation data before a real candidate is spawned (cost counted).
            parents = []
            if cfg["compose"] and self.archive:
                sc = self.relevance_scores(x, resid, arch)
                parents = [k for s, k, d in sc if s >= cfg["parent_r2"] and k != self.hidden_parent][:MAX_PARENTS]
            pr = self.probe_candidate(x, mu, lv, tgt, excess, arch, obs_v, act_v, parents)
            g["probe"] = pr
            if pr["pass"]:
                depth = 1 + max((self.archive[p].depth for p in parents), default=-1)
                cid = self.next_cid; self.next_cid += 1
                self.spawn(slot_free, cid, 1, parents, depth, "FUNC_COMPOSITIONAL_CHILD" if parents else "ROOT_DISCOVERY")
                spawned = (cid, 1)
        g["spawned"] = list(spawned) if spawned else None
        self.gate_log.append(g)
        if self.audit is not None:
            self.audit_log.append(self.audit(self, {"trace": x, "mu": mu, "lv": lv, "tgt": tgt, "excess": excess,
                                                    "resid": resid, "arch": arch, "obs_v": obs_v, "act_v": act_v}))

        branched = []
        outv = self.predict(obs_v, act_v)
        xv = outv["trace"]; muv = outv["mu"].data; lvv = outv["lv"].data
        nll_full = nll_np(muv, lvv, tgt_v)
        archv = self.eval_archive(xv)
        for i, r in enumerate(self.revisions):
            if r.status == "EMPTY":
                continue
            busv = self.bus(xv, r, archv) if cfg["compose"] else None
            c, _, F = r.forward_np(xv, busv)
            cf = c[..., 0]
            cov = float(cf.mean()); r.last_ctx = cov
            if r.status == "SHADOW_HOLD":
                gain = nll_full - nll_np(muv + c * F, lvv, tgt_v)
                loc = float((cf * gain).sum() / max(1e-6, float(cf.sum())))
                r.last_gain = loc
                se = float(gain.std(ddof=1) / math.sqrt(max(1, gain.size)))
                pouts = [archv[k][0] * archv[k][2] for k in r.parents if k in archv]
                nov = novelty_np(pouts, c * F); r.novelty = nov
                if r.hold_age >= cfg["hold_min"]:
                    ok = (not r.parents) or nov >= cfg["novelty"]
                    if loc >= cfg["prov_gain"] and loc >= cfg["prov_se"] * se and cov >= 0.05 and ok:
                        r.status = "PROVISIONAL"; r.e_cert = 0.0; r.s_harm = 0.0; r.active_blocks = 0; r.pos_active = 0
                        self.log("PROMOTE_PROVISIONAL", slot=i, cid=r.cid, rev=r.rev, depth=r.depth, loc_gain=round(loc, 4),
                                 novelty=round(nov, 4))
                    elif r.hold_age >= 4:
                        r.status = "EMPTY"
                        self.log("RETIRE_SHADOW_HOLD", slot=i, cid=r.cid, rev=r.rev, depth=r.depth, novelty=round(nov, 4),
                                 loc_gain=round(loc, 4))
            elif r.status in ("PROVISIONAL", "CERTIFIED"):
                if cov < cfg["ctx_active"]:
                    r.inactive_blocks += 1; r.last_gain = 0.0
                    continue
                gain = nll_np(muv - c * F, lvv, tgt_v) - nll_full
                loc = float((cf * gain).sum() / max(1e-6, float(cf.sum())))
                r.last_gain = loc; r.active_blocks += 1; r.cum_utility += loc
                r.s_harm = max(0.0, r.s_harm + (-loc - cfg["harm_delta"]))
                if r.s_harm >= cfg["harm_cusum"]:
                    prev = r.status
                    r.status = "SUPERSEDED_DORMANT"; r.dormant_streak = 0
                    self.log("DEMOTE_SUPERSEDED", slot=i, cid=r.cid, rev=r.rev, depth=r.depth, from_status=prev,
                             loc_gain=round(loc, 4))
                    if prev == "CERTIFIED":
                        branched.append((r.cid, r.rev, list(r.parents), r.depth))
                    continue
                if r.status == "PROVISIONAL":
                    if loc > cfg["cert_null"]:
                        r.pos_active += 1
                    bet = max(-0.45, min(0.45, 2.8 * (loc - cfg["cert_null"])))
                    r.e_cert += math.log(1.0 + bet)
                    if r.e_cert >= cfg["cert_wealth"] and r.pos_active >= cfg["cert_min_active"]:
                        r.status = "CERTIFIED"
                        n = min(32, xv.shape[0] * xv.shape[1])
                        r.witness = (xv.reshape(-1, TRACE)[:n].copy(),
                                     None if busv is None else busv.reshape(-1, busv.shape[-1])[:n].copy(),
                                     F.reshape(-1, OBS)[:n].copy())
                        self.archive[(r.cid, r.rev)] = r.frozen_copy()
                        self.log("PROMOTE_CERTIFIED_IMMUTABLE", slot=i, cid=r.cid, rev=r.rev, depth=r.depth,
                                 novelty=round(r.novelty, 4), parents=[list(p) for p in r.parents])
            elif r.status == "SUPERSEDED_DORMANT":
                if cov >= cfg["ctx_active"]:
                    gain = nll_full - nll_np(muv + c * F, lvv, tgt_v)
                    loc = float((cf * gain).sum() / max(1e-6, float(cf.sum())))
                    if loc >= cfg["react_gain"]:
                        r.dormant_streak += 1
                        if r.dormant_streak >= 2:
                            r.status = "CERTIFIED" if (r.cid, r.rev) in self.archive else "PROVISIONAL"
                            r.s_harm = 0.0
                            self.log("REACTIVATE_REVISION", slot=i, cid=r.cid, rev=r.rev)
                    else:
                        r.dormant_streak = 0
        for cid, prev_r, pars, d in branched:
            slot = self.free_slot()
            if slot is not None:
                self.spawn(slot, cid, prev_r + 1, pars, d, "COUNTEREXAMPLE_REVISION")

    def probe_candidate(self, x, mu, lv, tgt, excess, arch, obs_v, act_v, parents, updates=10):
        cfg = self.cfg
        outv = self.predict(obs_v, act_v)
        xv, muv, lvv = outv["trace"], outv["mu"].data, outv["lv"].data
        tv = obs_v[:, 1:]
        archv = self.eval_archive(xv)
        r = Revision(cfg["rank"], cfg["ctx_hidden"])
        r.reset(np.random.default_rng(seed_int("kro_gate_probe", self.root, self.block)))
        r.parents, r.cid, r.rev = list(parents), -9, 1
        bus = self.bus(x, r, arch) if parents else None
        q = float(np.quantile(excess.reshape(-1), 0.65))
        y = (excess >= max(q, 0.010)).astype(float)
        opt = ag.Adam(r.params(), cfg["lr_rev"])
        for _ in range(updates):
            opt.zero_grad()
            c, _, F = r.forward(x, bus)
            ag.backward(mean(nll_step(const(mu) + c * F, const(lv), tgt)) + ag.bce(clamp(c, 1e-5, 1 - 1e-5), y) * 0.25)
            ag.clip_grad_norm(r.params(), 3.0)
            opt.step()
        self.probe_updates = getattr(self, "probe_updates", 0) + updates
        self.flops += 6.0 * r.n_params() * updates * x.shape[0] * x.shape[1]
        busv = self.bus(xv, r, archv) if parents else None
        c, _, F = r.forward_np(xv, busv)
        cf = c[..., 0]
        nll_full = nll_np(muv, lvv, tv)
        gain = nll_full - nll_np(muv + c * F, lvv, tv)
        loc = float((cf * gain).sum() / max(1e-6, float(cf.sum())))
        se = float(gain.std(ddof=1) / math.sqrt(gain.size))
        nov = novelty_np([archv[k][0] * archv[k][2] for k in parents if k in archv], c * F)
        ok = loc >= cfg["prov_gain"] and loc >= cfg["prov_se"] * se and float(cf.mean()) >= 0.05 and \
            (not parents or nov >= cfg["novelty"])
        return {"loc_gain": loc, "se": se, "cov": float(cf.mean()), "novelty": nov, "pass": bool(ok),
                "parents": [list(p) for p in parents]}

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, data, variance=0.20):
        out = self.predict(data["obs"], data["act"])
        return metrics(out["mu"].data, out["lv"].data, data["obs"][:, 1:], variance)

    def focal(self, key, data, mode=None):
        """Common real-edge evaluation of one candidate (v28 measure.focal), additive mixing."""
        r_act = self.revision_at(key, archived=False)
        arc = self.archive.get(key)
        saved = []
        if mode is not None:
            for r in (r_act, arc):
                if r is not None and r.edge is not None:
                    saved.append((r, r.edge)); r.edge = dict(r.edge, mode=mode)
        try:
            obs, act = data["obs"], data["act"]
            tgt = obs[:, 1:]
            out = self.predict(obs, act)
            others = [v.data for i, v in out["deltas"].items() if (self.revisions[i].cid, self.revisions[i].rev) != key]
            comp = sum(others, np.zeros_like(tgt))
            backg = out["mu_base"].data + comp
            if r_act is not None and r_act.status in ("SHADOW_HOLD", "PROVISIONAL", "CERTIFIED"):
                cache = self.eval_archive(out["trace"])
                if r_act.status == "CERTIFIED" and key in cache:
                    c, _, F = cache[key]
                else:
                    c, _, F = r_act.forward_np(out["trace"], self.bus(out["trace"], r_act, cache))
                comb = backg + c * F
            else:
                comb = backg
            lv = out["lv"].data
            return {"status": r_act.status if r_act is not None else None,
                    "focal": metrics(comb, lv, tgt), "background": metrics(backg, lv, tgt),
                    "native": metrics(out["mu"].data, lv, tgt)}
        finally:
            for r, e in saved:
                r.edge = e

    def intervention_mse(self, paired):
        x, a, b, eff = paired
        o = np.concatenate([x, x], 1)
        ma = self.predict(o, a)["mu"].data
        mb = self.predict(o, b)["mu"].data
        return float(((eff - (mb - ma)) ** 2).mean())


def metrics(mu, lv, tgt, variance=0.20):
    sq = (tgt - mu) ** 2
    mse = float(sq.mean())
    var = float(((tgt - tgt.mean((0, 1), keepdims=True)) ** 2).mean())
    std = (tgt - mu) * np.exp(-0.5 * lv)
    return {"nll": float(nll_np(mu, lv, tgt).mean()), "fixed_nll": 0.5 * (math.log(2 * math.pi * variance) + mse / variance),
            "mse": mse, "nmse": mse / max(var, 1e-10), "coverage90": float((np.abs(std) <= 1.644854).mean())}


def state_digest(m):
    """Fingerprint of all causal learning state (parameters, Adam, replay, RNG, revision lifecycle)."""
    h = hashlib.sha256()

    def feed(v):
        if isinstance(v, np.ndarray):
            h.update(str(v.shape).encode()); h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, V):
            feed(v.data)
        elif isinstance(v, dict):
            for k in sorted(v, key=repr):
                feed(k); feed(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b"["); [feed(x) for x in v]; h.update(b"]")
        else:
            h.update(repr(v).encode()); h.update(b"|")
    feed(m.base_params())
    feed([[s[0], s[1], s[2]] for s in m.opt.state])
    feed(m.replay)
    feed(repr(m.replay_rng.bit_generator.state))
    for r in list(m.revisions) + [m.archive[k] for k in sorted(m.archive)]:
        feed([getattr(r, f) for f in Revision.FIELDS]); feed(list(r.p.values())); feed(repr(r.edge))
    feed([m.block, m.next_cid, m.events])
    return h.hexdigest()
