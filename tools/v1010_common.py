"""Read-only boundaries and fit/plan telemetry for independent E-A2 studies."""
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from tools.v107_experiment import _peak_rss_mb_64
from tools.v109_dev_study import _OracleDynamicsLearner, eval_discovery_generalized
from tools.v1010_models import CrossAxisLearner
from tools.v1010_world import CrossAxisDynamicsWorld
from track_b_origin.persistence import write_json
from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.context_validity import RelationValidityTracker
from track_b_v101.contextual_gate import BlindContextualGate
from track_b_v101.experiment import ROOT, make
from track_b_v101.general_dynamics_learner import FlexibleDynamicsLearner, GeneralNeuralLearner
from track_b_v101.no_aux_sgd import NoAuxSGDLearner

NAMES = ("B0", "B1", "B2", "B3", "B4", "B5")
LENGTH = 16
MAIN_SCHEDULE = (("old",16),("A",32),("B",32),("C",32),("ABC",16),("old",16))
START_COMMIT = "22badeb440d9a3430ab310ff671a2b32ad19a4d4"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def plain(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value))


def atomic_record(path, payload):
    # Use the frozen atomic JSON writer with recursive numpy conversion.
    write_json(path,payload)


def read(path):
    return json.loads(Path(path).read_bytes())


def make_model(name, seed, body, spec):
    """Only the explicit B5 branch receives the true physics."""
    if name == "B4":
        return GeneralNeuralLearner(seed=seed+7,hidden=128,steps_per_ep=24,batch_size=64)
    ref = make("growth",body,seed+7)
    args = (ref.base.model,ref.cells,ref.base.edges,seed+7)
    if name == "B5":
        oracle = _OracleDynamicsLearner(*args,true_spec=spec)
        oracle._oracle_world = CrossAxisDynamicsWorld("ABC",seed,spec,null_world=True)
        oracle.cross_matrix = spec.offdiag.copy()
        return oracle
    if name == "B0":
        return NoAuxSGDLearner(*args)
    if name == "B1":
        return FlexibleDynamicsLearner(*args,enable_relations=True)
    return CrossAxisLearner(*args,mode={"B2":"sparse","B3":"dense","B2_no_cross":"removed"}[name])


def shared_stream(seed, spec, schedule, tag, null_world=False):
    """A fixed non-self action schedule paired across strengths and learners."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed),*tag.encode()]))
    out = []
    index = 0
    for kind,count in schedule:
        for _ in range(count):
            reset_seed = int(rng.integers(0,2**63,dtype=np.int64))
            world = CrossAxisDynamicsWorld(kind,reset_seed,spec,null_world=null_world)
            start = world.reset()
            candidates = rng.integers(0,4,size=LENGTH)
            actions = np.empty(LENGTH,dtype=np.int64)
            actions[0] = rng.integers(5)
            for step in range(1,LENGTH):
                actions[step] = candidates[step]+int(candidates[step]>=actions[step-1])
            outcomes = np.stack([world.step(int(a)) for a in actions])
            out.append((kind,reset_seed,Episode(f"{tag}/{index:04d}",initial(start),actions,outcomes)))
            index += 1
    return out


def stream_record(stream):
    return [
        dict(kind=kind,reset_seed=reset,identity=ep.identity,start=ep.histories()[0,:6],
             actions=ep.actions,outcomes=ep.outcomes)
        for kind,reset,ep in stream
    ]


def restore_stream(rows):
    return [
        (r["kind"],r["reset_seed"],Episode(r["identity"],initial(np.asarray(r["start"],dtype=np.float32)),
          np.asarray(r["actions"],dtype=np.int64),np.asarray(r["outcomes"],dtype=np.float32)))
        for r in rows
    ]


def fit_state(seed, model):
    tracker = None if isinstance(model,GeneralNeuralLearner) else RelationValidityTracker()
    gate = None if tracker is None else BlindContextualGate(
        mode="blind_recent_fit",recent_n=4,decay=.40,act_thresh=.05,min_energy=.003,cadence=1,seed=seed)
    return tracker,gate


def base_prediction(model, x, actions):
    if isinstance(model,GeneralNeuralLearner):
        return model.predict_batch(x[:,:6],actions,np.full(len(actions),-1,dtype=np.int64))
    if model.use_outcome_node:
        return model.gamma[None,:]*x[:,:6]+model._lut_lookup(x[:,:6],actions)
    base,_,_ = model.prepare(x,actions,np.full(len(actions),-1,dtype=np.int64))
    return base


def prediction(model, ep):
    x,a = ep.histories(),ep.actions
    if isinstance(model,GeneralNeuralLearner):
        prev = np.r_[-1,a[:-1]]
        return model.predict_batch(x[:,:6],a,prev)
    _,_,target = model.base.nodes(x,a)
    return model.predict(x,a,np.r_[-1,target[:-1]],planning=False)[0]


def assessment(model, evaluation, spec):
    clean, abc = evaluation
    base_gaps = np.vstack([base_prediction(model,ep.histories(),ep.actions)-ep.outcomes for _,_,ep in clean])
    abc_gaps = np.vstack([prediction(model,ep)-ep.outcomes for _,_,ep in abc])
    ret = dict(base_mse=float(np.mean(base_gaps**2)),abc_mse=float(np.mean(abc_gaps**2)),
               base_mse_by_axis=np.mean(base_gaps**2,axis=0),abc_mse_by_axis=np.mean(abc_gaps**2,axis=0))
    if hasattr(model,"cross_matrix"):
        estimated = model.cross_matrix
        truth = spec.offdiag
        mask = ~np.eye(6,dtype=bool)
        true_support, fitted_support = np.abs(truth)>.02,np.abs(estimated)>.035
        ret.update(offdiag=estimated.copy(),offdiag_rmse=float(np.sqrt(np.mean((estimated[mask]-truth[mask])**2))),
                   true_edges=int(true_support.sum()),detected_true_edges=int((true_support&fitted_support).sum()),
                   detected_false_edges=int((~true_support&fitted_support).sum()))
    return ret


def evaluate_pair(seed,spec):
    # Equal evaluation action/reset distributions across regimes. Neither
    # stream is fed into observe(), CV, validation, or context-tracker updates.
    return (
      shared_stream(seed,spec,(("ABC",6),),"eval-base",null_world=True),
      shared_stream(seed,spec,(("ABC",6),),"eval-abc"),
    )


def event_split(model, tracker, gate):
    def get_ids(items):
        return {entry[-1] for entry in items}
    fit,hold = get_ids(model.fit),get_ids(model.hold)
    tracker_ids = set(tracker.audit_fit_only_ids) if tracker else set()
    gate_ids = {key for batch in gate.audit_fit_only_ids for key in batch} if gate else set()
    assert fit.isdisjoint(hold) and (tracker_ids|gate_ids) <= fit
    if hasattr(model,"events"):
        for item in model.events:
            if "fit_ids" not in item:
                continue
            assert set(item["fit_ids"]) <= fit and set(item["hold_ids"]) <= hold
            assert set(item["fit_ids"]).isdisjoint(item["hold_ids"])
    return dict(fit_ids=sorted(fit),hold_ids=sorted(hold),tracker_fit_only_ids=sorted(tracker_ids),
                gate_fit_only_ids=sorted(gate_ids))


def observe(model, tracker, gate, stream, spec, null=False, hook=None):
    """Log online base errors, actual candidate validation, and durable memory changes."""
    allowed = set() if null else {int(x["slot"]) for x in spec.relations.values()}
    timeline = []
    first = {}
    seen = set()
    for _,_,ep in stream:
        before = {int(s) for s in model.discovered}
        event_count = len(getattr(model,"events",[]))
        residual = ep.outcomes-base_prediction(model,ep.histories(),ep.actions)
        model.observe(ep)
        index = len(model.curves)
        if tracker:
            gate.update(model,ep_num=index)
            tracker.update(model,ep_num=index)
        after = {int(s) for s in model.discovered}
        events = []
        for raw in getattr(model,"events",[])[event_count:]:
            row = dict(raw)
            site = int(row["slot"])
            row["physically_false_slot"] = site not in allowed
            events.append(row)
            if row.get("approved") and site not in allowed:
                first.setdefault(site,index*LENGTH)
                seen.add(site)
        for site in after-allowed:
            first.setdefault(site,index*LENGTH)
            seen.add(site)
        frame = dict(episode=index,identity=ep.identity,observations=index*LENGTH,
                     online_base_mse=float(np.mean(residual**2)),online_base_mse_by_axis=np.mean(residual**2,axis=0),
                     candidate_events=events,added=sorted(after-before),removed=sorted(before-after),
                     false_in_memory=sorted(after-allowed))
        if events or before!=after:
            frame["validity"] = tracker.summary(model) if tracker else {}
        timeline.append(frame)
        if hook:
            hook(index,model,tracker)
    split = event_split(model,tracker,gate)
    final_false = sorted({int(s) for s in model.discovered}-allowed)
    return dict(timeline=timeline,fit_hold=split,any_false_approval=bool(seen),
                ever_approved_false_slots=sorted(seen),false_at_end=final_false,
                first_false_approval_observations=first,end_slot_fpr=len(final_false)/(20-len(allowed)),
                ever_slot_fpr=len(seen)/(20-len(allowed)))


def retention(before, after):
    kept = set(before)&set(after)
    changed = [s for s in sorted(kept) if any(
        (abs(float(before[s][k])-float(after[s][k]))>1e-4)
        for k in ("k","d","s_dir","th","c"))]
    return dict(exact_set_retention=len(kept)/len(before) if before else None,
                initial_slots=sorted(before),retained_slots=sorted(kept),
                added_slots=sorted(set(after)-set(before)),deleted_slots=sorted(set(before)-set(after)),
                changed_slots=changed,changed_fraction=len(changed)/len(kept) if kept else None)


def model_resources(model):
    data = model.budget()
    pairs = [(x[0],x[1]) for x in model.fit+model.hold] if isinstance(model,GeneralNeuralLearner) else [
        (x[0],x[1],x[2],x[3]) for x in model.fit+model.hold]
    data.update(fit_buffer_rows=sum(len(x[0]) for x in model.fit),hold_buffer_rows=sum(len(x[0]) for x in model.hold),
                experience_array_bytes=sum(y.nbytes for x in pairs for y in x)
                +sum(x.nbytes for x in getattr(model,"ep_base",{}).values()))
    # B4's Adam updates are its primary optimization, not auxiliary SGD.
    data["aux_sgd_updates"] = 0 if isinstance(model,GeneralNeuralLearner) else model.updates
    return data


def validate_stream(stream):
    assert len({ep.identity for _,_,ep in stream})==len(stream)
    assert all(len(ep.actions)==LENGTH and np.all(ep.actions[1:]!=ep.actions[:-1]) for _,_,ep in stream)

