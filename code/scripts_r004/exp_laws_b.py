"""B-4b: per-action invariance test for discovered laws (new roots 945511+; designed after B-4 showed approximate
common invariants pass the R003 ratio threshold in a non-conserving control world).
A law conserved by EVERY action implies the one-step change dq has the same distribution under every action
(same observation noise, same process noise, same state distribution under the uniform policy). Competing
hypothesis: action-specific laws (each action conserves something different). Test: Levene (median-centred)
homogeneity of dq across actions on the prospective episodes; reject -> the candidate is not a common law.
Acceptance B = ratio < 0.05 (R003) AND Levene p >= 0.05.
Usage: exp_laws_b.py TAG ENVS ROOT0 N [steps] [workers]"""
import os, sys, time
import numpy as np
from scipy.stats import levene, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from concurrent.futures import ProcessPoolExecutor
from loom0.util import new_run_dir, jdump, utc

TAU = 0.05


def run_root(env, root, steps):
    from nous_h.life import ALL_WORLDS
    from nous_h.laws import sfa_law, law_ratio, deg2_lift, LawSeeker
    from loom0.envs import collect_episode
    from loom0.evaluate import rngs
    from loom0.core import LoomCore
    rw, rx, re_, cseed, rb = rngs(root)
    W = ALL_WORLDS[env](rw)
    eps = [collect_episode(W, rx) for _ in range(48)]
    tr, te = eps[:40], eps[40:]
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(cseed).spawn(8)]
    out = dict(env=env, root=root, laws={})

    def test(name, qf):
        vals = [qf(e["O"]) for e in te]
        ratio = law_ratio(vals)
        dq = {a: np.concatenate([np.diff(v)[e["A"] == a] for v, e in zip(vals, te)]) for a in range(W.m)}
        p = float(levene(*[dq[a] for a in range(W.m)], center="median").pvalue)
        scale = {a: float(np.mean(dq[a] ** 2) / (np.concatenate(vals).var() + 1e-12)) for a in range(W.m)}
        d = dict(ratio=ratio, levene_p=p, per_action_slowness=scale, supported_R003=bool(ratio < TAU), supported_B=bool(ratio < TAU and p >= 0.05))
        if getattr(W, "conserving", W.name == "conserve") and (hasattr(W, "invariant") or W.name == "conserve"):
            Oall = np.vstack([e["O"] for e in te]); ti = W.invariant(Oall) if hasattr(W, "invariant") else (Oall ** 2).sum(1)
            d["spearman_true_EVALUATOR_ONLY"] = float(abs(spearmanr(qf(Oall), ti).correlation))
        out["laws"][name] = d

    core = LoomCore(W.d_o, W.m, cseed)
    for e in tr:
        core.observe_episode(e)
    pred = core.checkpoint()
    LL = [L for L in core.extract_laws(pred) if L["source"] != "LIVE"][0]
    test("LAW_LIFT", lambda O, L=LL: L["lift"].eval_episode(O, np.zeros(len(O) - 1, int))[:, 1:] @ L["w"])
    w, lam, mu = sfa_law([deg2_lift(e["O"]) for e in tr])
    test("SFA_deg2", lambda O: deg2_lift(O) @ w)
    S = LawSeeker(W.d_o, seeds[3], hid=32); S.train(tr, steps=steps)
    test("SEEKER", S.q_np)
    return out


def _job(a):
    env, root, steps = a; t = time.time()
    try:
        o = run_root(env, root, steps); o["status"] = "OK"
    except Exception as ex:
        import traceback
        o = dict(env=env, root=root, status="ERROR", error=repr(ex), tb=traceback.format_exc())
    o["wall_s"] = time.time() - t
    return o


if __name__ == "__main__":
    tag, envs, r0, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4])
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    rid, path = new_run_dir(tag)
    jdump(dict(run_id=rid, utc_start=utc(), envs=envs, roots=[r0, r0 + n - 1], steps=steps, argv=sys.argv), os.path.join(path, "RUN_META.json"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for o in ex.map(_job, [(e, r0 + i, steps) for e in envs for i in range(n)]):
            jdump(o, os.path.join(path, f"raw_{o['env']}__{o['root']}.json"))
            if o["status"] == "OK":
                print(o["env"], o["root"], {k: (round(v["ratio"], 4), round(v["levene_p"], 3), v["supported_R003"], v["supported_B"]) for k, v in o["laws"].items()}, flush=True)
            else:
                print(o["env"], o["root"], "ERROR", o["error"], o["tb"][-500:], flush=True)
    print(rid)
