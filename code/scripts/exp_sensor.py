"""H-L3: anchor-free transfer to a new sensor chart (ALIGN + equivalence test) vs relearning.
Usage: python exp_sensor.py TAG ENV ROOT_START N_ROOTS"""
import os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import new_run_dir, jdump, utc, CPU
from loom0.envs import WORLDS, SensorWrap, collect_episode, make_eval_set
from loom0.core import LoomCore
from loom0.align import align, AlignedPredictor, heldout_compare
from loom0.baselines import WindowRidge, RFF, ESN
from loom0.evaluate import rngs, nmse_h, summarize

TAU_EQ = 5.0          # frozen at end of P1 (calibration showed equivalent 0.8-3 at small n, non-equivalent >1e3)
NT_EPS = (1, 2, 5, 10)  # target episodes of 20 steps -> 20, 40, 100, 200 transitions
T_TGT = 20


def one(args):
    env, root = args
    rw, rx, re_, cseed, rb = rngs(root)
    base = WORLDS[env](rw)
    src_eps = [collect_episode(base, rx) for _ in range(40)]
    core = LoomCore(base.d_o, base.m, cseed)
    for e in src_eps:
        core.observe_episode(e)
    pred = core.checkpoint()
    core.end_life()
    lib = core.library
    out = dict(env=env, root=int(root), source_coords=[c.sig for c in core.lift.coords], source_mode=pred.mode, cases={})
    for case in ("equivalent", "nonequivalent"):
        rr = np.random.default_rng([int(root), 7 if case == "equivalent" else 8])
        tw = SensorWrap(base, rr, law_change_rng=(np.random.default_rng([int(root), 9]) if case == "nonequivalent" else None))
        tgt_eps = [collect_episode(tw, rx, T=T_TGT) for _ in range(max(NT_EPS))]
        ev = make_eval_set(tw, re_)
        res = {}
        for nt in NT_EPS:
            new = tgt_eps[:nt]
            r = {}
            cpu = CPU()
            with cpu:
                al = align(pred, src_eps, new, np.random.default_rng([int(root), 11, nt]))
            accept = al["ratio"] < TAU_EQ
            r["align_ratio"] = al["ratio"]; r["align_accept"] = bool(accept); r["align_cpu"] = cpu.t
            r["ALIGN_forced"] = summarize(nmse_h(AlignedPredictor(pred, pred.lift, al["A"], al["q"]).predict(ev), ev))
            # Core relearning (fresh life on new data), with and without the source library
            for nm, mode in (("LOOM_relearn", "none"), ("LOOM_relearn_lib", "template")):
                c2 = LoomCore(base.d_o, base.m, cseed + 1, cfg=dict(lib_mode=mode), library=(lib if mode != "none" else None))
                for e in new:
                    c2.observe_episode(e)
                p2 = c2.checkpoint()
                r[nm] = summarize(nmse_h(c2.predict(p2, ev), ev))
            r["ALIGN_gated"] = r["ALIGN_forced"] if accept else r["LOOM_relearn_lib"]
            # ALIGN v2 gate (designed after P2; pre-registered for P3 before any P3 sensor run)
            try:
                v2 = heldout_compare(pred, al, lambda: LoomCore(base.d_o, base.m, cseed + 2, cfg=dict(lib_mode="template"), library=lib))
            except Exception as ex:
                v2 = dict(accept=False, error=repr(ex))
            r["align_v2"] = {k: v for k, v in v2.items()}
            r["ALIGN_gated_v2"] = r["ALIGN_forced"] if v2.get("accept") else r["LOOM_relearn_lib"]
            for bn, mk in (("WindowRidge", lambda: WindowRidge(base.d_o, base.m, rb)), ("RFF", lambda: RFF(base.d_o, base.m, rb)),
                           ("ESN_S", lambda: ESN(base.d_o, base.m, rb, N=100))):
                try:
                    mdl = mk().fit(new)
                    r[bn] = summarize(nmse_h(mdl.predict(ev), ev))
                except Exception as ex:
                    r[bn] = dict(error=repr(ex))
            # EVALUATOR_ONLY reference: the true sensor map (not available to any learner)
            if case == "equivalent":
                Qi = np.linalg.inv(tw.Q)
                r["ORACLE_map"] = summarize(nmse_h(AlignedPredictor(pred, pred.lift, Qi, -Qi @ tw.q).predict(ev), ev))
            res[nt] = r
        out["cases"][case] = res
    return out


if __name__ == "__main__":
    tag, env, r0, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    rid, path = new_run_dir(tag)
    jdump(dict(run_id=rid, utc=utc(), env=env, roots=[r0, r0 + n - 1], tau_eq=TAU_EQ, nt_eps=NT_EPS, T_tgt=T_TGT), os.path.join(path, "RUN_META.json"))
    with ProcessPoolExecutor(2) as ex:
        for o in ex.map(one, [(env, r0 + i) for i in range(n)]):
            jdump(o, os.path.join(path, f"raw_{o['env']}__{o['root']}.json"))
            print(o["env"], o["root"], {c: {nt: (round(v["align_ratio"], 2), round(v["ALIGN_gated"]["mean"], 4), round(v["LOOM_relearn"]["mean"], 4), round(v["ESN_S"].get("mean", np.nan), 4)) for nt, v in d.items()} for c, d in o["cases"].items()}, flush=True)
    print(rid)
