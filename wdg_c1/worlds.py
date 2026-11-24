"""Evaluator-only native fixture builder and physics qualification."""
from itertools import product
import numpy as np


def find_tasks(root, config):
    from tools.v1010_world import CrossAxisDynamicsSpec, CrossAxisDynamicsWorld
    from track_b_v101.ghost_benchmark import _rollout_all_sequences
    spec = CrossAxisDynamicsSpec(root, "E2")
    relation = spec.relations[config["preregistered_relation"]]
    axis = int(relation["d"])
    tol, gap = config["tolerance"], config["required_gap"]
    tasks, audit = {}, []
    for index in range(config["reset_trials"]):
        seed = root + 8000 + index * 131
        full = CrossAxisDynamicsWorld("old", seed, spec)
        no_rel = CrossAxisDynamicsWorld("old", seed, spec, null_world=True)
        union = CrossAxisDynamicsWorld("ABC", seed, spec)
        start = full.reset()
        seq, physical = _rollout_all_sequences(full,start,config["horizon"])
        _, null = _rollout_all_sequences(no_rel,start,config["horizon"])
        _, wrong = _rollout_all_sequences(union,start,config["horizon"])
        on, off, misleading = physical[:,axis],null[:,axis],wrong[:,axis]
        d = np.min(np.abs(on[:,None]-off[None,:]),axis=1)
        i = int(np.argmax(d))
        def task(label, goal, **fields):
            return {"label":label,"seed":seed,"axis":axis,"goal":float(goal),
                    "horizon":config["horizon"],"start_obs":start.tolist(),**fields}
        audit.append({"seed":seed,"relation_separation":float(d[i])})
        if d[i] >= gap and "relation_required" not in tasks:
            tasks["relation_required"] = task("relation_required",on[i], without_best=float(d[i]),
                                              required_slot=int(relation["slot"]))
        matching = np.flatnonzero(d <= tol/2)
        if len(matching) and "base_sufficient" not in tasks:
            j = int(matching[len(matching)//3])
            tasks["base_sufficient"] = task("base_sufficient",on[j],without_best=float(d[j]))
        lookup = np.argmin(np.abs(misleading[:,None]-on[None,:]),axis=0)
        wrong_error = np.abs(on[lookup]-on)
        admitted = np.flatnonzero((wrong_error>=config["wrong_gap"]) &
                                  (np.abs(misleading[lookup]-on)<=tol))
        audit[-1]["worst_incorrect_context_error"] = float(wrong_error.max())
        if len(admitted) and "wrong_relation" not in tasks:
            j = int(admitted[0])
            tasks["wrong_relation"] = task("wrong_relation",on[j],invalid_sequence=seq[lookup[j]].tolist(),
                                            invalid_actual_error=float(wrong_error[j]))
        if config.get("false_context_control") and "false_context" not in tasks:
            index_guess=np.argmin(np.abs(on[:,None]-off[None,:]),axis=0)
            error=np.abs(off[index_guess]-off)
            safe=np.flatnonzero((error>=config["wrong_gap"]) &
                                (np.abs(on[index_guess]-off)<=tol))
            if len(safe):
                j=int(safe[0])
                tasks["false_context"]=task("false_context",off[j],invalid_sequence=seq[index_guess[j]].tolist(),
                                            invalid_actual_error=float(error[j]))
        if "null" not in tasks:
            tasks["null"] = task("null",off[len(off)//4],without_best=0.0)
        if len(tasks)==4:
            break
    return spec, list(tasks.values()), {"root":root,"kind":"old","trials":audit,
          "qualified":list(tasks),"missing":sorted(set(("relation_required","base_sufficient",
                                                      "wrong_relation","null"))-set(tasks))}
