"""Evaluator (EVALUATOR_ONLY). Builds worlds, streams experience to learners, scores held-out predictions.
Nothing computed here is passed back into a learner's fitting or structure decisions."""
import numpy as np
from .envs import WORLDS, collect_episode, make_eval_set
from .core import LoomCore, Library
from .baselines import WindowRidge, RFF, ESN
from .util import CPU

CHECKPOINTS = (10, 20, 40, 80)   # episodes of 50 steps -> 500, 1000, 2000, 4000 transitions
LAW_TEST_EPS = 8


def rngs(root):
    """Independent streams per root: world params / experience / evaluator / core / baselines."""
    ss = np.random.SeedSequence(int(root))
    w, x, e, c, b = ss.spawn(5)
    return (np.random.default_rng(w), np.random.default_rng(x), np.random.default_rng(e),
            int(c.generate_state(1)[0]), np.random.default_rng(b))


def nmse_h(pred, ev):
    sd = ev["futO"].reshape(-1, ev["futO"].shape[-1]).std(0) + 1e-9
    err = ((pred - ev["futO"]) / sd) ** 2
    err = np.minimum(err, 1e6)
    return err.mean(axis=(0, 2))   # per horizon step


def summarize(curve):
    c = np.asarray(curve)
    return dict(k1=float(c[0]), k5=float(c[4]), k10=float(c[-1]), mean=float(c.mean()))


LOOM_VARIANTS = {
    "LOOM_full": dict(),
    "LOOM_raw": dict(families=()),
    "LOOM_noMem": dict(families=("prod", "tanh", "gate")),
    "LOOM_HPSproxy": dict(families=("mem", "gate")),
}


def run_root(env, root, variants=None, baselines=("WindowRidge", "RFF", "ESN_S", "ESN_L"), policy="uniform",
             eval_seqs=("uniform",), world_kwargs=None, checkpoints=CHECKPOINTS, do_laws=True):
    variants = LOOM_VARIANTS if variants is None else variants
    rw, rx, re_, cseed, rb = rngs(root)
    world = WORLDS[env](rw, **(world_kwargs or {}))
    n_total = max(checkpoints) + LAW_TEST_EPS
    eps = [collect_episode(world, rx, policy=policy) for _ in range(n_total)]
    evs = {s: make_eval_set(world, re_, seq=s) for s in eval_seqs}
    out = dict(env=env, root=int(root), policy=policy, results={}, loom_trace={}, laws={})
    for vname, vcfg in variants.items():
        core = LoomCore(world.d_o, world.m, cseed, cfg=vcfg)
        res = {}
        for i, ep in enumerate(eps[: max(checkpoints)]):
            core.observe_episode(ep)
            n = i + 1
            if n in checkpoints:
                pred = core.checkpoint()
                r = dict(mode=pred.mode, d=core.lift.d, coords=[c.sig for c in core.lift.coords],
                         cpu=core.cpu.t, n_full=core.n_full, n_screen=core.n_screen, floats=core.model_floats())
                for s, ev in evs.items():
                    r[f"auto_{s}"] = summarize(nmse_h(core.predict(pred, ev), ev))
                    if vname == "LOOM_full":
                        for md in ("linear", "relift"):
                            r[f"{md}_{s}"] = summarize(nmse_h(core.predict(pred, ev, md), ev))
                res[n] = r
                if do_laws and vname == "LOOM_full" and n in (20, 40, 80):
                    laws = core.extract_laws(pred)
                    test_eps = eps[n:n + LAW_TEST_EPS]
                    out["laws"][n] = [dict(source=L["source"], sv_min=L["sv_min"], sv_next=L["sv_next"],
                                           ratio=core.test_law(L, test_eps), w=L["w"], sigs=L["sigs"]) for L in laws]
        out["results"][vname] = res
        out["loom_trace"][vname] = core.log
    for bname in baselines:
        res = {}
        for n in checkpoints:
            cpu = CPU()
            with cpu:
                if bname == "WindowRidge":
                    mdl = WindowRidge(world.d_o, world.m, rb)
                elif bname == "RFF":
                    mdl = RFF(world.d_o, world.m, rb)
                elif bname == "ESN_S":
                    mdl = ESN(world.d_o, world.m, rb, N=100)
                elif bname == "ESN_L":
                    mdl = ESN(world.d_o, world.m, rb, N=400)
                mdl.fit(eps[:n])
            r = dict(cpu=cpu.t, floats=mdl.floats(), cfg={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in mdl.cfg.items()})
            for s, ev in evs.items():
                r[f"auto_{s}"] = summarize(nmse_h(mdl.predict(ev), ev))
            res[n] = r
        out["results"][bname] = res
    return out
