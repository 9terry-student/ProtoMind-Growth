"""Registered pre-run check on the recovery platform: R003 LOOM_full regression (root 942001, poly/pend/mode)
against the archived R003 P2 raw results, after nous_h.loom_bridge.install().
Closed-form only (no optimizer step). Does not touch any R004 root.
Usage: r003_loom_regression.py CODE_DIR R003_RUNS_DIR OUT_JSON"""
import sys, os, json, glob, math, platform, datetime

code, ref_root, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, code)
import numpy as np
import nous_h.loom_bridge as LB
from loom0.evaluate import run_root
from loom0.util import jdump

LB.install()
SKIP = {"cpu", "wall_s"}


def walk(a, b, path, st):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            st["structure"].append(path + f" keys {sorted(set(a) ^ set(b))}")
        for k in sorted(set(a) & set(b)):
            if k not in SKIP:
                walk(a[k], b[k], f"{path}/{k}", st)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            st["structure"].append(path + f" len {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}/{i}", st)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        st["n_numeric"] += 1
        if a != b and not (math.isnan(a) and math.isnan(b)):
            rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
            st["n_numeric_diff"] += 1
            if rel > st["max_rel_diff"]:
                st["max_rel_diff"], st["max_rel_diff_at"] = rel, path
            if "auto_" in path and rel > st["max_rel_diff_primary"]:
                st["max_rel_diff_primary"] = rel
    else:
        st["n_other"] += 1
        if a != b:
            st["structure"].append(f"{path}: {str(a)[:80]} != {str(b)[:80]}")


res = {}
for env in ("poly", "pend", "mode"):
    ref = json.load(open(glob.glob(os.path.join(ref_root, "P2_HL1__*", f"raw_{env}__942001.json"))[0], encoding="utf-8"))
    new = run_root(env, 942001, variants={"LOOM_full": {}}, baselines=())
    new = json.loads(json.dumps(new, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o.item()))
    st = dict(n_numeric=0, n_numeric_diff=0, n_other=0, max_rel_diff=0.0, max_rel_diff_at=None,
              max_rel_diff_primary=0.0, structure=[])
    for sec in ("results", "loom_trace"):
        walk(ref[sec]["LOOM_full"], new[sec]["LOOM_full"], f"{sec}/LOOM_full", st)
    walk(ref["laws"], new["laws"], "laws", st)
    st["n_structure_diff"] = len(st["structure"])
    st["structure"] = st["structure"][:20]
    res[env] = st
    print(env, {k: v for k, v in st.items() if k != "structure"})

jdump(dict(utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           check="R003 LOOM_full regression, root 942001, recovery platform", python=sys.version, numpy=np.__version__,
           platform=platform.platform(), optimizer_steps_executed=0, results=res), out_json)
