"""F014 Track O evaluator-side worlds and audits. EVALUATOR_ONLY (code/lcn0 never imports this file).

S1 re-uses the R013 worlds unchanged (worlds13 / worlds12: same universes, lives, tasks, episodes for the same roots; DEV
data replay). This module adds the CELL AUDIT for LCN-0 libraries with the R013 tolerances (worlds13.TOL):
  * values: every non-retired cell branch value (= the analogue of R013 'live revisions': R013 counted every non-retired
    revision, including historical ones)
  * current: the values the Core USED in the audited context (what it claims holds now)
  * live: values of cells with status 'live' (independently verified)
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "scripts_r013")); sys.path.insert(0, os.path.join(CODE, "scripts_r012"))
from worlds13 import Universe13, Life, hidden_tree, task_set, canon, TOL  # noqa: F401,E402


def match(t, v, tf):
    for k, g in tf.items():
        if g[0] != t:
            continue
        if t == "delay":
            if int(round(v[0])) == int(g[1]):
                return k
        elif all(abs(a - b) < tt for a, b, tt in zip(v, g[1:], TOL[t])):
            return k
    return None


def lcn_audit(core, uni, used=None):
    """EVALUATOR_ONLY audit of an LCN-0 library against the true factors of uni."""
    tf = uni.true_factors(); lib = core.lib
    rec = dict(n_cells=0, n_values=0, false_values=0, true_found={k: False for k in tf}, live_true={k: False for k in tf},
               n_live_values=0, false_live_values=0, current_true=0, current_false=0, detail=[])
    for c in lib.cells.values():
        if c["status"] == "retired":
            continue
        rec["n_cells"] += 1
        vals = [[b["d"]] if c["type"] == "delay" else list(b["mu"]) for b in c["branches"]]
        if not vals:
            vals = [list(c["borrowed"]["mu"])] if c["borrowed"] is not None else [list(c["fresh_value"])]
        for v in vals:
            hit = match(c["type"], v, tf); rec["n_values"] += 1
            if hit:
                rec["true_found"][hit] = True
            else:
                rec["false_values"] += 1
            if c["status"] == "live":
                rec["n_live_values"] += 1; rec["false_live_values"] += int(hit is None)
                if hit:
                    rec["live_true"][hit] = True
            rec["detail"].append(dict(cid=c["cid"], type=c["type"], v=[round(float(x), 4) for x in v], status=c["status"], scope=c["scope"],
                                      prov=c["provenance"], n_ctx=len(c["ledger"]), match=hit))
    if used is not None:
        for cid in used:
            c = lib.cells.get(cid)
            if c is None:
                continue
            v = [core.vals[cid]] if c["type"] == "delay" else list(np.atleast_1d(core.vals[cid]))
            if match(c["type"], v, tf):
                rec["current_true"] += 1
            else:
                rec["current_false"] += 1
    rec["precision_values"] = 1 - rec["false_values"] / rec["n_values"] if rec["n_values"] else None
    rec["precision_live"] = 1 - rec["false_live_values"] / rec["n_live_values"] if rec["n_live_values"] else None
    n_cur = rec["current_true"] + rec["current_false"]
    rec["precision_current"] = rec["current_true"] / n_cur if n_cur else None
    return rec
