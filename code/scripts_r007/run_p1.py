"""P1 (exploration / cost measurement, roots 957101-957499, never used for verdicts): run p1_jobs() of an experiment.
usage: python scripts_r007/run_p1.py EXP [SUBSTR]   -> runs_r007/P1/<job_id>.json"""
import importlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [CODE, HERE]
from kcd.common7 import RUNS_ROOT, jdump, run_meta
mod = importlib.import_module("exp_" + sys.argv[1])
for j in mod.p1_jobs():
    if len(sys.argv) > 2 and sys.argv[2] not in j["id"]:
        continue
    t0 = time.time(); res = mod.run(j)
    jdump(dict(meta=run_meta(dict(exp="P1_" + sys.argv[1], wall=time.time() - t0)), job=j, result=res), os.path.join(RUNS_ROOT, "P1", j["id"] + ".json"))
    print(j["id"], "done", round(time.time() - t0, 1), flush=True)
