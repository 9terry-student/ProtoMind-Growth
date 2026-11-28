"""Mechanical checks for the KRO NumPy port. Run: python verify_kro.py > reports/mechanical.json"""
import copy
import json
import sys

import numpy as np

import ag
from ag import mean
from core_kro import Learner, const, nll_step, state_digest
from world_kro import K1, experience, World

ROOT = 97201  # calibration DEV root (never used in main analyses)
results = []


def check(name, ok, **info):
    results.append({"check": name, "pass": bool(ok), **info})


def train_loss(m, obs, act, ep=0, unexp=None):
    """Training loss with stop-gradients removed (finite differences cannot respect detach)."""
    out = m.forward(obs, act)
    tgt = obs[:, 1:]
    lvd = out["lv"]
    B = act.shape[0]
    loss = mean(nll_step(out["mu"], out["lv"], tgt)) + 0.25 * mean(nll_step(out["mu_aux"], lvd, tgt))
    msk = (((np.arange(B) + ep) % 2) == 0).astype(float).reshape(B, 1)
    loss = loss + 0.35 * mean(const(msk) * nll_step(out["mu1"], lvd, tgt) + const(1 - msk) * nll_step(out["mu2"], lvd, tgt))
    unexp = np.full(out["res"].shape, 0.01) if unexp is None else unexp
    return loss + 0.2 * mean(ag.square(out["res"] - const(unexp)))


def gradcheck(f, params, n=6, eps=1e-6, rng=np.random.default_rng(0)):
    for p in params:
        p.grad = None
    ag.backward(f())
    worst = 0.0
    for p in params:
        g = p.grad
        for _ in range(n):
            i = tuple(rng.integers(0, s) for s in p.data.shape)
            old = p.data[i]
            p.data[i] = old + eps; up = float(f().data)
            p.data[i] = old - eps; dn = float(f().data)
            p.data[i] = old
            num = (up - dn) / (2 * eps)
            ana = 0.0 if g is None else float(g[i])
            worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
    return worst


def main():
    tr = experience(K1, ROOT, 101, 3)
    obs, act = tr["obs"][:2, :9], tr["act"][:2, :8]
    m = Learner(ROOT)
    check("gradcheck_backbone_full_loss", gradcheck(lambda: train_loss(m, obs, act), m.base_params()) < 1e-4,
          rel_err=gradcheck(lambda: train_loss(m, obs, act), m.base_params()))
    # revision with a parent bus, nonzero output layer
    r = m.revisions[0]
    r.reset(np.random.default_rng(1))
    r.p["FW"].data[:] = np.random.default_rng(2).normal(0, 0.3, size=r.p["FW"].data.shape)
    from core_kro import trace_of
    x = trace_of(obs, act)
    bus = np.random.default_rng(3).normal(size=x.shape[:-1] + (48,)); bus[..., 32:] = 0
    tgt = obs[:, 1:]

    def hold_loss():
        c, _, F = r.forward(x, bus)
        return mean(nll_step(const(tgt * 0.9) + c * F, const(np.full(tgt.shape, -1.0)), tgt)) + \
            ag.bce(ag.clamp(c, 1e-5, 1 - 1e-5), (x[..., :1] > 0).astype(float)) * 0.25
    err = gradcheck(hold_loss, r.params())
    check("gradcheck_revision_parent_bus", err < 1e-4, rel_err=err)

    # determinism of a 30-block lifetime and non-causality of audits / copies
    def life(n, audit=None):
        mm = Learner(ROOT)
        mm.audit = audit
        for b in range(n):
            t = experience(K1, ROOT, 101, b); v = experience(K1, ROOT, 151, b, episodes=3)
            mm.train_block(t["obs"], t["act"], v["obs"], v["act"])
        return mm
    a, b = life(30), life(30)
    check("deterministic_lifetime", state_digest(a) == state_digest(b), digest=state_digest(a))

    def noisy_audit(model, ctx):
        probe = copy.deepcopy(model)
        np.random.default_rng(9).normal()
        probe.revisions[0].p["FW"].data += 1.0
        return {"n": len(ctx)}
    c = life(30, noisy_audit)
    check("audit_is_non_causal", state_digest(c) == state_digest(a))
    d = copy.deepcopy(a)
    check("deepcopy_preserves_state", state_digest(d) == state_digest(a))
    # continue copy and original on same data -> identical
    for mm in (a, d):
        t = experience(K1, ROOT, 101, 30); v = experience(K1, ROOT, 151, 30, episodes=3)
        mm.train_block(t["obs"], t["act"], v["obs"], v["act"])
    check("fork_replicates_future", state_digest(a) == state_digest(d))
    # identity-seeded init: reparent gives identical revision weights
    m2 = copy.deepcopy(a)
    slot = m2.free_slot()
    if slot is not None and m2.archive:
        k0 = sorted(m2.archive)[0]
        m2.spawn(slot, 99, 1, [k0], m2.archive[k0].depth + 1, "FUNC_COMPOSITIONAL_CHILD")
        w0 = {k: v.data.copy() for k, v in m2.revisions[slot].p.items()}
        m2.reparent((99, 1), [])
        same = all(np.array_equal(w0[k], m2.revisions[slot].p[k].data) for k in w0)
        check("reparent_identity_init", same and m2.revisions[slot].parents == [])
    # sealed guards
    bad = 0
    for fam, root in ((K1, 62001), (K1, 94105), (K1, 96110), (K1, 98101), ("K1_chain_confirm", 97101)):
        try:
            World(fam, root)
        except ValueError:
            bad += 1
    check("sealed_guards", bad == 5)
    ok = all(r["pass"] for r in results)
    json.dump({"all_pass": ok, "checks": results}, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
