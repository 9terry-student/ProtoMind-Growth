"""Run the H-L1 suite (LOOM variants vs direct/recurrent learners) for a set of envs and roots.
Usage: python run_suite.py TAG ENV1,ENV2 ROOT_START N_ROOTS [policy] [eval_seqs]
Each invocation writes a NEW run directory; per-root raw results are kept as separate files."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import new_run_dir, jdump, utc
from loom0.evaluate import run_root


VARIANT_SETS = {
    "default": None,
    "P3": {"LOOM_full": {}, "LOOM_raw": dict(families=()), "LOOM_noMem": dict(families=("prod", "tanh", "gate")),
           "LOOM_HPSproxy": dict(families=("mem", "gate")), "LOOM_R": dict(families=("prod", "tanh", "mem", "gate", "res"))},
    "R": {"LOOM_full": {}, "LOOM_R": dict(families=("prod", "tanh", "mem", "gate", "res")),
          "LOOM_RB": dict(families=("prod", "tanh", "mem", "gate", "res", "basis"))},
}


def _job(args):
    env, root, policy, seqs, vset = args
    t = time.time()
    try:
        out = run_root(env, root, policy=policy, eval_seqs=seqs, variants=VARIANT_SETS[vset])
        out["wall_s"] = time.time() - t
        out["status"] = "OK"
    except Exception as ex:  # failures are preserved, not hidden
        import traceback
        out = dict(env=env, root=root, status="ERROR", error=repr(ex), tb=traceback.format_exc())
    return out


def strip(out):
    o = dict(out)
    o.pop("loom_trace", None)
    return o


if __name__ == "__main__":
    tag, envs, r0, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4])
    policy = sys.argv[5] if len(sys.argv) > 5 else "uniform"
    seqs = tuple(sys.argv[6].split(",")) if len(sys.argv) > 6 else ("uniform",)
    vset = sys.argv[7] if len(sys.argv) > 7 else "default"
    rid, path = new_run_dir(tag)
    jobs = [(e, r0 + i, policy, seqs, vset) for e in envs for i in range(n)]
    meta = dict(run_id=rid, utc_start=utc(), envs=envs, roots=[r0, r0 + n - 1], policy=policy, eval_seqs=seqs, variant_set=vset, argv=sys.argv)
    jdump(meta, os.path.join(path, "RUN_META.json"))
    with ProcessPoolExecutor(max_workers=2) as ex:
        for out in ex.map(_job, jobs):
            fn = f"{out['env']}__{out['root']}.json"
            jdump(out, os.path.join(path, "raw_" + fn))
            print(out["env"], out["root"], out["status"], round(out.get("wall_s", 0), 1), flush=True)
    meta["utc_end"] = utc()
    jdump(meta, os.path.join(path, "RUN_META.json"))
    print(rid)
