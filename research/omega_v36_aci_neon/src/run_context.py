"""Paired CPU counterfactuals on common streams and no-overwrite artifacts."""
from concurrent.futures import ProcessPoolExecutor
import sys
import time

from common_aci import SPEC, dump, np, roots, run_dir, sha
from core_aci import ContextCore
from resource_csi import Reinvestment
from world_aci import ACTIONS, dictionary, world


def stream(env):
    raw, y, ids = [], [], []
    pa = py = 0.
    for t in range(len(env.labels)):
        values = [0,4] if 40 <= t % 112 < 80 else [1,2,3,0,4]
        i = values[min(int(len(values)*env.uniform[t,0]), len(values)-1)]
        a = float(ACTIONS[i])
        x = env.raw(t, a, pa, py)
        py = env.outcome(t, a, x)
        pa = a
        raw.append(x)
        y.append(py)
        ids.append(i)
    return np.asarray(raw), np.asarray(y), np.asarray(ids)


def matching_label(item, labels):
    label, counts = np.unique(labels[item.first:item.stop], return_counts=True)
    return int(label[np.argmax(counts)])


def operational(arm, raw, x, y, a, env, panels):
    c = ContextCore(arm)
    n = len(y)
    op_cpu = 0.
    beta, weights, selections, doses = [], [], [], []
    loss, likelihood, held, reference, used, snapshots = [], [], [], [], [], []
    oracle_b = arm in {"BothOracle", "HardBoundaryOracle"}
    oracle_i = arm in {"BothOracle", "HardIdentityOracle"}
    for i in range(0, n, 8):
        end = min(i+8,n)
        q, z = panels[i//8]
        identity = None
        boundary = None
        if oracle_b and i:
            eligible = env.changes[(env.changes > max(i-8,c.cut)) & (env.changes <= i)]
            if len(eligible):
                boundary = int(eligible[-1])
        tick = time.process_time()
        if i:
            c.refresh(boundary, suppress_detector=oracle_b)
        op_cpu += time.process_time()-tick
        if oracle_i:
            eligible = [item for item in c.library if item.identity in c.expert_scores
                        and matching_label(item, env.labels) == env.labels[i]]
            if eligible:
                identity = eligible[-1].identity
        tick = time.process_time()
        c.prepare(x[i], identity)
        pred = c.predict(x[i:end])
        ln = c.nll(x[i:end], y[i:end])
        c.observe(x[i:end], y[i:end], a[i:end])
        op_cpu += time.process_time()-tick
        loss.extend(((y[i:end]-pred)**2).tolist())
        likelihood.extend(ln.tolist())
        held.append(float(np.mean((z-c.predict(q))**2)))
        beta.append(c.beta.copy())
        weights.append(c.weights.tolist())
        item = next((item for item in c.library if item.identity == c.selected),None)
        selections.append(c.selected if c.selected is not None else -1)
        reference.append(matching_label(item,env.labels) if item is not None else -1)
        if item is None:
            used.append(None)
        else:
            frozen_loss = float(np.mean((z-np.clip(q@item.beta,-1,1))**2))
            direct_loss = float(np.mean((z-np.clip(q@c.beta,-1,1))**2))
            used.append([frozen_loss,direct_loss])
        doses.append(op_cpu)
        snapshots.append(len(c.library))
    manifest = [{"identity":m.identity,"first":m.first,"stop":m.stop,
                 "evaluator_label":matching_label(m,env.labels),
                 "witness_anchor_mse":float(np.mean((panels[m.first//8][1]-
                     np.clip(panels[m.first//8][0]@m.beta,-1,1))**2))}
                for m in c.archive]
    arrays = {"beta":np.asarray(beta), "loss":np.asarray(loss), "nll":np.asarray(likelihood),
              "held":np.asarray(held), "assignment":np.asarray(selections), "cpu":np.asarray(doses),
              "memory_beta":np.asarray([m.beta for m in c.archive]),"memory_var":np.asarray([m.variance for m in c.archive])}
    accounting = {"training_rows":n,"refit_packets":len(beta),"decision_opportunities":c.opportunities,
                  "stored_weights_bytes":max(snapshots)* (x.shape[1]+5)*8 + len(c.beta)*8,
                  "stream_payload_bytes":int(x.nbytes+y.nbytes+a.nbytes), "operational_cpu":op_cpu}
    return {"accounting":accounting,"archive":manifest,"events":c.events,"weights":weights,
            "evaluator_used_label":reference,"assigned_and_direct_intervention_mse":used}, arrays


def reinvest(raw, y, panels_raw, caps):
    c = Reinvestment()
    loss, held, cpu, picks = [], [], [], []
    for p, i in enumerate(range(0,len(y),8)):
        end = min(i+8,len(y))
        q, z = panels_raw[p]
        tick = time.process_time()
        pred = np.clip(c.predict(raw[i:end]),-1,1)
        c.observe(raw[i:end],y[i:end])
        if p+1 < len(caps):
            c.invest(.90*float(caps[p]))
        spent = time.process_time()-tick
        loss.extend(((y[i:end]-pred)**2).tolist())
        # Use a pre-update predictor on the fixed panel, reconstructed outside operation.
        picks.append(list(c.pick) if c.pick else None)
        cpu.append(spent + (cpu[-1] if cpu else 0.))
    replay = Reinvestment()
    for p, i in enumerate(range(0,len(y),8)):
        q, z = panels_raw[p]
        held.append(float(np.mean((z-np.clip(replay.predict(q),-1,1))**2)))
        replay.observe(raw[i:i+8],y[i:i+8])
        replay.pick = tuple(picks[p]) if picks[p] else None
    return {"accounting":{"operational_cpu":cpu[-1],"training_rows":len(y),"candidates":c.evaluated,
                           "cpu_target":float(caps[-1]),"stored_weights_bytes":int(c.peak_bytes)},
            "configurations":picks,"events":[],"archive":[]},{
                "loss":np.asarray(loss),"held":np.asarray(held),"cpu":np.asarray(cpu)}


def job(payload):
    family, root, folder = payload
    env = world(family, root)
    raw,y,a=stream(env)
    x=dictionary(raw)
    panel_raw=[env.panel(i) for i in range(0,len(y),8)]
    panels=[(dictionary(q),v) for q,v in panel_raw]
    record={"root":root,"family":family,"changes":env.changes.tolist(),
            "ranges":env.ranges.tolist(),"n":len(y),"arms":{}}
    arrays={"raw":raw,"y":y,"action":a,"label_evaluator_only":env.labels,
            "intervention_x":np.array([p[0] for p in panel_raw]), "intervention_y":np.array([p[1] for p in panel_raw])}
    for arm in (*[a for a in SPEC["context"]["arms"] if a != "Reinvest"],"Reinvest"):
        if arm=="Reinvest":
            row, vals = reinvest(raw,y,panel_raw,arrays["SoftMemory/cpu"])
        else:
            row, vals = operational(arm,raw,x,y,a,env,panels)
        record["arms"][arm]=row
        arrays.update({f"{arm}/{key}":value for key,value in vals.items()})
    name=f"{family}__{root}"
    checkpoint=folder/f"{name}.npz"
    np.savez_compressed(checkpoint, **arrays)
    record["checkpoint_sha256"]=sha(checkpoint)
    dump(folder/f"{name}.json",record)
    return name


def main():
    stage, run = sys.argv[1:]
    out = run_dir(run,stage,[])
    family_stage = "exploration" if stage == "calibration" else stage
    families = SPEC["context"][f"{family_stage}_families"]
    if stage == "calibration":
        families=families[:2]
    jobs=[(f,r,out) for r in roots(stage) for f in families]
    errors=[]
    done=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for payload, future in zip(jobs,[pool.submit(job,p) for p in jobs]):
            try:
                done.append(future.result())
            except Exception as exc:
                errors.append({"family":payload[0],"root":payload[1],"error":repr(exc)})
    dump(out/"completion.json",{"done":done,"errors":errors})
    if errors:
        raise RuntimeError(errors[:3])
    print(run,len(done),flush=True)


if __name__=="__main__":
    main()
