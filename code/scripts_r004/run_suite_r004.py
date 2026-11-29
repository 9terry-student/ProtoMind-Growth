"""R004 integrated suite runner. Each invocation writes a NEW run directory (never overwritten), one raw JSON per root.
Usage: run_suite_r004.py TAG ENVS ROOT0 N VSET [policy] [eval_seqs] [checkpoints] [cycles] [spc] [workers]"""
import os, sys, time, json
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from loom0.util import new_run_dir, jdump, utc

R_FAMS = ("prod", "tanh", "mem", "gate", "res")
VSETS = {
    "main": {
        "LOOM_full": dict(kind="loom"), "LOOM_R": dict(kind="loom", loom=dict(families=R_FAMS)), "ESN_L": dict(kind="esn"),
        "GRU": dict(kind="gru", kh=32), "J": dict(kind="nous"),
        "H0": dict(kind="loomh"),                                         # one-way JEPA -> LOOM
        "H1": dict(kind="loomh", cond=True, struct=True),                 # + LOOM -> JEPA (F1 knowledge cond., F5 structure)
    },
    "smoke": {"LOOM_full": dict(kind="loom"), "GRU": dict(kind="gru", kh=16), "J": dict(kind="nous"),
              "H0": dict(kind="loomh"), "H1": dict(kind="loomh", cond=True, struct=True), "H2": dict(kind="loomh", cond=True, struct=True, defect=True)},
    "b2x": {  # added paths, paired by root with the main suite (same worlds/experience/evaluator; H0, H1, J come from main)
        "H0x2": dict(kind="loomh", spc_mult=2),                           # one-way with 2x optimizer steps (budget control)
        "H5": dict(kind="loomh", struct=True),                            # structure feedback only (F5)
        "H2": dict(kind="loomh", cond=True, struct=True, defect=True),    # F1 + F5 + F2 defect weights
    },
    "guard": {  # knowledge validity domain (follow-up, paired by root with main)
        "LOOM_guard": dict(kind="loom", guard=True),
        "H1g": dict(kind="loomh", cond=True, struct=True, guard=True),
    },
    "b2": {   # mutual-learning paths at equal budget (+ a 2x-steps control for one-way)
        "LOOM_full": dict(kind="loom"),
        "H0": dict(kind="loomh"), "H0x2": dict(kind="loomh", spc_mult=2),
        "H5": dict(kind="loomh", struct=True), "H1": dict(kind="loomh", cond=True, struct=True),
        "H2": dict(kind="loomh", cond=True, struct=True, defect=True), "H1cold": dict(kind="loomh", cond=True, struct=True, warm=False),
        "J": dict(kind="nous"),
    },
}


def _job(args):
    env, root, vset, policy, seqs, ckpts, cycles, spc = args
    from nous_h.life import run_life
    t = time.time()
    try:
        vs = {}
        for k, v in VSETS[vset].items():
            v = dict(v)
            if v.pop("spc_mult", None):
                v["spc"] = spc * 2
            vs[k] = v
        out = run_life(env, root, vs, checkpoints=ckpts, cycles=cycles, spc=spc, policy=policy, eval_seqs=seqs)
        out["status"] = "OK"
    except Exception as ex:
        import traceback
        out = dict(env=env, root=root, status="ERROR", error=repr(ex), tb=traceback.format_exc())
    out["wall_s"] = time.time() - t
    return out


if __name__ == "__main__":
    a = sys.argv
    tag, envs, r0, n, vset = a[1], a[2].split(","), int(a[3]), int(a[4]), a[5]
    policy = a[6] if len(a) > 6 else "uniform"
    seqs = tuple(a[7].split(",")) if len(a) > 7 else ("uniform",)
    ckpts = tuple(int(x) for x in a[8].split(",")) if len(a) > 8 else (20, 40, 80)
    cycles = tuple(int(x) for x in a[9].split(",")) if len(a) > 9 else (16, 32, 64)
    spc = int(a[10]) if len(a) > 10 else 1500
    workers = int(a[11]) if len(a) > 11 else 2
    rid, path = new_run_dir(tag)
    jobs = [(e, r0 + i, vset, policy, seqs, ckpts, cycles, spc) for i in range(n) for e in envs]
    meta = dict(run_id=rid, utc_start=utc(), envs=envs, roots=[r0, r0 + n - 1], vset=vset, variants=VSETS[vset], policy=policy,
                eval_seqs=seqs, checkpoints=ckpts, cycles=cycles, steps_per_cycle=spc, argv=a)
    jdump(meta, os.path.join(path, "RUN_META.json"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for out in ex.map(_job, jobs):
            jdump(out, os.path.join(path, f"raw_{out['env']}__{out['root']}.json"))
            msg = ""
            if out["status"] == "OK":
                last = max(out["checkpoints"]); s0 = seqs[0]
                msg = " ".join(f"{v}={r[last][f'auto_{s0}']['mean']:.4f}" + (f"/m{r[last][f'model_{s0}']['mean']:.4f}/s{r[last][f'sel_{s0}']['mean']:.4f}" if f"model_{s0}" in r[last] else "")
                               for v, r in out["results"].items() if last in r)
            else:
                msg = out["error"]
            print(out["env"], out["root"], out["status"], round(out["wall_s"], 1), msg, flush=True)
    meta["utc_end"] = utc(); jdump(meta, os.path.join(path, "RUN_META.json"))
    print(rid)
