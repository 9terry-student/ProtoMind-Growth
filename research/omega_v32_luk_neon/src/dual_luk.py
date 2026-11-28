"""Phase A1/A4: prediction value V_P vs future learning value V_L of frozen v3.1 Revisions.

For each certified Revision K (exact frozen weights + exact recursive parent execution) and each
registered evaluator task Q, a fresh learner child is trained for 8 blocks x 9 Adam updates on new
Q batches.  Arms (paired: same learner init, data, update count):
  anchored setting (background = K's birth anchor; the RSL residual-learning situation)
    A_base  bg=anchor            bus=0
    A_P     bg=anchor + d_K      bus=0          (prediction path only)
    A_S     bg=anchor            bus=s_K        (state path only)
    A_PS    bg=anchor + d_K      bus=s_K
    A_rand  bg=anchor            bus=s of an untrained same-kind child (reservoir control)
    A_shuf  bg=anchor            bus=s_K with episodes permuted (marginal-preserving control)
    A_anc   bg=anchor            bus=s_parent(K) (depth>=1 only)
  scratch setting (background = 0)
    Z_base, Z_S, Z_rand, Z_shuf
Recorded per arm: prequential weighted MSE on each new train batch before its update, heldout fixed
NLL (query steps) at ages 0..8, validation anchor gains (v3.1 certification rule), counterfactual
action-effect MSE at age 8, process CPU (including K execution).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ptload
from core_luk import BatchGraph, load_core_from_checkpoint
from nn_np import Adam, Child, F32, gain, loss, predict, scores, seed, train
from world_luk import PHASE, PHASES, READ, counterfactual, make

V31 = "/home/claude/v31data/runs"
TASK_SID = {"Q1_birth": 3101, "Q2_related_new": 3102, "Q3_unrelated": 3103, "Q4_changed": 3104, "Q5_novel": 3105}
AGES = 8
UPDATES = 9


def task_phase(task, rev):
    birth_phase = PHASES[rev.birth // PHASE]
    cert_phase_idx = rev.certified // PHASE
    if task == "Q1_birth":
        return birth_phase
    if task == "Q2_related_new":
        seen = set(PHASES[: cert_phase_idx + 1])
        for p in ("related1", "related2", "related3"):
            if p not in seen:
                return p
        return "related3_new"
    if task == "Q3_unrelated":
        return "unrelated"
    if task == "Q4_changed":
        return "changed"
    return "novel"


def task_make(fam, root, task, rev, stream_off, idx, count):
    """Evaluator task batches; Q5 'novel' = target domain with a registered channel remix (0.6 rad on 1,2)."""
    ph = task_phase(task, rev)
    sid = TASK_SID[task] * 10 + stream_off
    if ph == "related3_new":           # all related phases already seen: unseen angle on channels (0,1)
        it = make(fam, root, "train", idx, count, phase="related1", sid=sid)
        return _remix(it, 0.55, (0, 1))
    if ph == "novel":
        it = make(fam, root, "train", idx, count, phase="target_plain", sid=sid)
        return _remix(it, 0.60, (1, 2))
    return make(fam, root, "train", idx, count, phase=ph, sid=sid)


def _remix(item, angle, pair):
    from nn_np import trace_of
    obs = item[0].copy()
    a, b = F32(np.cos(angle)), F32(np.sin(angle))
    x, y = pair
    for rows in (list(READ), [t + 1 for t in READ]):
        v, w = obs[:, rows, x].copy(), obs[:, rows, y].copy()
        obs[:, rows, x], obs[:, rows, y] = a * v - b * w, b * v + a * w
    return obs, item[1], trace_of(obs, item[1])


def task_cf(fam, root, task, rev):
    ph = task_phase(task, rev)
    sid = TASK_SID[task] * 10 + 7
    if ph in ("novel", "related3_new"):
        lo, hi, _ = counterfactual(fam, root, 0, phase="target_plain" if ph == "novel" else "related1", sid=sid)
        angle, pair = (0.60, (1, 2)) if ph == "novel" else (0.55, (0, 1))
        lo, hi = _remix(lo, angle, pair), _remix(hi, angle, pair)
        return lo, hi, hi[0][:, READ[0] + 1] - lo[0][:, READ[0] + 1]
    return counterfactual(fam, root, 0, phase=ph, sid=sid)


def permute(state, k):
    rng = np.random.default_rng(seed("luk-shuffle", k))
    return state[rng.permutation(state.shape[0])]


def run_assay(job):
    run, fam, root, arm_name, key, task, lseed = job
    pt = ptload.load(f"{V31}/{run}/{fam}__{root}.pt")
    core = load_core_from_checkpoint(pt["arms"][arm_name], root)
    rev = core.bank[key]
    rand_child = Child(rev.model.kind, seed("luk-random-reservoir", root, key))
    anchor = rev.anchor
    data = [task_make(fam, root, task, rev, 0, b, 8) for b in range(AGES)]
    val = [task_make(fam, root, task, rev, 1, b, 12) for b in range(AGES)]
    held = task_make(fam, root, task, rev, 2, 0, 24)
    lo, hi, actual = task_cf(fam, root, task, rev)

    def k_out(item):
        g = BatchGraph(core.bank, item)
        out, st = g.run(key)
        anc = g.bus(rev.parent) if rev.parent is not None else None
        return out, st, anc

    pre = {}
    t0 = time.process_time()
    for name, it in [("held", held), ("lo", lo), ("hi", hi)] + [(f"d{b}", x) for b, x in enumerate(data)] + \
            [(f"v{b}", x) for b, x in enumerate(val)]:
        pre[name] = (it, ) + k_out(it) + (predict(anchor, it), rand_child.forward(it)[1])
    k_cpu = (time.process_time() - t0) / len(pre)

    arms = ["A_base", "A_P", "A_S", "A_PS", "A_rand", "A_shuf", "Z_base", "Z_S", "Z_rand", "Z_shuf"]
    if rev.parent is not None:
        arms.append("A_anc")
    res = {}
    for arm in arms:
        def inputs(name):
            it, out, st, anc, anc_pred, rst = pre[name]
            bg = F32(0) if arm.startswith("Z") else anc_pred
            if arm in ("A_P", "A_PS"):
                bg = anc_pred + out
            bus = None
            if arm.endswith("_S") or arm == "A_PS":
                bus = st
            elif arm.endswith("rand"):
                bus = rst
            elif arm.endswith("shuf"):
                bus = permute(st, (root, key, name))
            elif arm == "A_anc":
                bus = anc
            return it, bg, bus
        m = Child("state", seed("luk-learner", root, key, task, lseed))
        opt = Adam(m, 0.009)
        t = time.process_time()
        held_nll, preq, vg, streak, first_cert = [], [], [], 0, None
        it, bg, bus = inputs("held")
        held_nll.append(scores(bg + predict(m, it, bus), it[0])["nll"])
        for b in range(AGES):
            it, bg, bus = inputs(f"d{b}")
            preq.append(loss(bg + predict(m, it, bus), it))
            train(m, opt, it, bg, bus, UPDATES)
            it, bg, bus = inputs(f"v{b}")
            # certification-style evidence against the setting's own background
            g = gain(bg, predict(m, it, bus), it)
            vg.append(g)
            streak = streak + 1 if g >= 0.012 else 0
            if streak >= 3 and first_cert is None:
                first_cert = b + 1
            it, bg, bus = inputs("held")
            held_nll.append(scores(bg + predict(m, it, bus), it[0])["nll"])
        cpu = time.process_time() - t
        # counterfactual action generalization (age 8)
        itl, bgl, busl = inputs("lo")
        ith, bgh, bush = inputs("hi")
        delta = ((bgh + predict(m, ith, bush)) - (bgl + predict(m, itl, busl)))[:, READ[0]]
        res[arm] = {"held_nll": held_nll, "preq": preq, "val_gain": vg, "first_cert_age": first_cert,
                    "action_mse": float(np.square(delta - actual, dtype=np.float64).mean()),
                    "cpu": cpu + (k_cpu * 18 if arm not in ("A_base", "Z_base") else 0.)}
    # direct prediction value of K on the task heldout
    it, out, st, anc, anc_pred, _ = pre["held"]
    vp = {"anchor_gain": gain(anc_pred, out, it), "final_backbone_gain": gain(predict(core.base, it), out, it)}
    return {"run": run, "family": fam, "root": root, "arm": arm_name, "key": key, "task": task,
            "task_phase": task_phase(task, rev), "learner_seed": lseed, "depth": rev.depth, "birth": rev.birth,
            "certified": rev.certified, "kind": rev.model.kind, "vp_task": vp, "arms": res}


def population():
    import glob
    pop = []
    for run, arm in (("rslRank004", "LateRank"), ("rslRep001", "RSL"), ("rslExplore001", "RSL")):
        for f in sorted(glob.glob(f"{V31}/{run}/*__*.json")):
            d = json.load(open(f))
            for r in d["arms"][arm]["revisions"]:
                pop.append({"run": run, "family": d["family"], "root": d["root"], "arm": arm, "key": r["key"],
                            "depth": r["depth"], "birth": r["birth"], "certified": r["certified"],
                            "kind": r["kind"], "parent": r["parent"],
                            "independent_anchor_gain": r["independent_anchor_gain"],
                            "crossed_context_gain": r["crossed_context_gain"]})
    return pop


def main(out, seeds=3, workers=2):
    pop = population()
    jobs = [(p["run"], p["family"], p["root"], p["arm"], p["key"], t, s)
            for p in pop for t in TASK_SID for s in range(seeds)]
    print(len(pop), "revisions", len(jobs), "assays", flush=True)
    results = []
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(run_assay, jobs, chunksize=4)):
            results.append(r)
            if k % 50 == 0:
                print(k, flush=True)
    json.dump({"population": pop, "results": results}, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
