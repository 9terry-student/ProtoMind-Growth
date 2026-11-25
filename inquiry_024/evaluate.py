"""Audit actual observations, prospective decisions, and sensor-blind predictions."""
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from inquiry_010.run import source_bytes
from inquiry_023.evaluate import CORE, ML, NULL, SH, SSM, Independent, Replay, close, loss, metrics, must, read, weighted_move
from inquiry_023.world import DynamicalWorld23
from world_discovery_b.record import digest, verified_records
from world_discovery_b.run import write_new

from .run import FROZEN_CORE, PINS, ROOT


BASE, WINDOW, ROBUST = "BASELINE-023","SPLIT-WINDOW","SPLIT-ROBUST"


def blind(saved,actions,q):
    model = Independent(saved)
    if model.kind == "null":
        return [model.counts[0]/sum(model.counts)]*len(actions)
    if model.kind == "window":
        dist = {tuple((x["o"],x["a"],x["y"]) for x in model.history):1.}
        outputs = []
        for a in actions:
            posterior = defaultdict(float)
            values = []
            for history,mass in dist.items():
                for observation in range(4):
                    model.history = [{"o":o,"a":act,"y":y} for o,act,y in history]
                    prob = model.step(observation,a)
                    weight = mass*q[observation]
                    values.append(weight*prob)
                    posterior[tuple((x["o"],x["a"],x["y"]) for x in model.history)] += weight
            outputs.append(math.fsum(values))
            dist = posterior
        return outputs

    output = []
    for a in actions:
        averaged = [[0.]*len(b) for b in model.belief]
        expect = []
        for observation in range(4):
            for i,(belief,p,transition) in enumerate(model.states(observation,a,False)):
                expect.append(sum(x*z for x,z in zip(belief,p))*q[observation]*model.weights[i])
                for j,mass in enumerate(weighted_move(belief,transition)):
                    averaged[i][j] += mass*q[observation]
        output.append(min(1.-1e-6,max(1e-6,math.fsum(expect))))
        model.belief = averaged
    return output


def audit(folder,ident,family,c,resource):
    path = folder/f"{ident}.jsonl"
    must(sha256(path.read_bytes()).hexdigest()==resource["sha256"] and path.stat().st_size==resource["bytes"],"raw evidence seal")
    world = DynamicalWorld23.generate(ident,family)
    train, tape = Replay(world,"train"), Replay(world,"prospective")
    calibration, scoring = c["warmup"]+c["verify_steps"],c["filter_steps"]
    predictions, rows, scopes = [],[],[]
    actions = None
    pending, promise = None,None
    for line in verified_records(path):
        tag,d,h = line["kind"],line["payload"],line["sha256"]
        if tag == "init":
            must(d=={"id":ident,"family":family,"state_slots":0},"cold start")
        elif tag == "train_settings_lock":
            train_lock, training_path = h,d["path"]
            must(all(set(r)=={"o","a"} for r in training_path) and len(training_path)==c["train_steps"],"training settings")
        elif tag == "training_observed":
            must(train_lock==d["lock"] and len(d["observations"])==c["train_steps"],"training observation custody")
            for target,step in zip(training_path,d["observations"]):
                must(step["a"]==world.sample_action(train.random["a"]) and target=={"o":step["o"],"a":step["a"]},"common training schedule")
                train.check(step)
        elif tag == "learned":
            learned = d
            train_o = Counter(x["o"] for x in train.rows)
            q = [(train_o[o]+1)/(len(train.rows)+4) for o in range(4)]
            must(q==d["sensor_distribution"] and d["training_lock"]==train_lock,"learned marginal uses training sensors only")
            w = d["static_validation"]
            wf = SH if w[SH]["val_obj"]+c["window_selection_margin"] < w[ML]["val_obj"] else ML
            must(wf==d["window_fallback"],"frozen 023 fallback")
        elif tag == "prediction_lock":
            n = len(rows)
            label = "warmup" if n < c["warmup"] else "verify" if n < calibration else "score"
            must(not pending and promise is None and n<calibration+scoring and d["t"]==n and d["split"]==label and
                 d["scope"]=="prospective" and set(d["predictions"])==set(c["policies"]),"prospective prediction")
            if label == "score":
                must(actions is not None and d["choice_lock"]==blind_hash,"scoring after commitments")
            else:
                must(actions is None and d["choice_lock"] is None,"no future action-only evaluation during validation")
            pending = (h,d)
            predictions.append(d["predictions"])
            scopes.append(label)
        elif tag == "observed":
            step, (lock,p) = d["row"],pending
            must(d["lock"]==lock and d["returned_to_core"] and d["split"]==p["split"] and
                 {k:step[k] for k in ("t","o","a")}=={k:p[k] for k in ("t","o","a")},"outcome follows its numerical prediction")
            i = len(rows)-calibration
            if 0 <= i < c["action_only_steps"]:
                a = actions[i]
            else:
                a = world.sample_action(tape.random["a"])
            must(a==step["a"],"actual preset action")
            tape.check(step)
            rows.append(step)
            pending,promise = None,h
        elif tag == "revealed":
            must(promise==d["observed"],"no duplicate or early reveal")
            promise = None
        elif tag == "guard_lock":
            must(len(rows)==calibration and not pending and promise is None,"gate before evaluation")
            guard_hash,guard = h,d
        elif tag == "checkpoint":
            must(len(rows)==calibration and digest(d["checkpoint"])==d["sha256"],"guard checkpoint")
            cp_hash,cp = h,d["checkpoint"]
            must(cp["visible_history"]==[{k:r[k] for k in ("o","a","y")} for r in rows] and cp["runtime_rng"]=="DETERMINISTIC",
                 "all checkpoint inputs are historical")
        elif tag == "action_only_lock":
            must(d["routes"]==guard_hash and d["checkpoint"]==cp_hash and len(rows)==calibration and
                 set(d)=={"actions","routes","checkpoint","predictions"},"blind lock contains no sensor or outcome")
            actions = d["actions"]
            must(actions==[world.sample_action(tape.random["a"],"unseen_path",i) for i in range(c["action_only_steps"])],
                 "predetermined independent action-only path")
            blind_hash, forecasts = h,d["predictions"]
        elif tag == "cost":
            must(h==resource["tip"] and not pending and promise is None and
                 d["physical"]==resource["physical_interactions"]=={"train":len(train.rows),"prospective":len(rows)} and
                 d["cost"]==resource["cpu_counts"],"sealed resource totals")
    must(len(rows)==calibration+scoring and len(train.rows)==c["train_steps"],"complete distinct observation budgets")
    for key,m in cp["arms"].items():
        player = Independent(m,cold=True)
        probs = []
        for i,r in enumerate(rows):
            probs.append(player.step(r["o"],r["a"],r["y"]))
            if i==calibration-1:
                must(player.verify_serialization(m),"normal filter agrees with full checkpoint")
        must(close(probs,[s[key] for s in predictions]),"independently verified predictions")
    xs = rows[c["warmup"]:calibration]
    start = c["warmup"]
    comparator = (CORE,wf,NULL,SSM)
    ll = {a:mean(loss(p[a],r["y"]) for p,r in zip(predictions[start:calibration],xs)) for a in comparator}
    lr = c["verify_steps"]*(math.log(2)-ll[CORE])
    check_gain = learned["state_needed"] and ll[wf]>=ll[CORE]+c["min_guard_mean_gain"]
    robust = check_gain and ll[NULL]>=ll[CORE]+c["min_guard_mean_gain"] and lr>=c["log_iid_evidence_min"]
    fallback = NULL if ll[wf]-ll[NULL]>=c["null_fallback_margin"] else wf
    routes = {BASE:CORE,WINDOW:CORE if check_gain else wf,ROBUST:CORE if robust else fallback}
    must(routes==guard["routes"] and close([ll[k] for k in comparator],[guard["candidates"][k] for k in comparator]) and
         close([lr],[guard["log_iid_ratio"]]) and guard["verification_steps"]==c["verify_steps"],"independent verification choice")
    routes |= {NULL:NULL,SSM:SSM,"WINDOW-FALLBACK":wf}
    must(set(routes)==set(forecasts),"blind audit forecast coverage")
    open_scores,filter_scores = {},{}
    for view,model in routes.items():
        expected = blind(cp["arms"][model],actions,q)
        must(close(expected,forecasts[view]),"sensor-free and outcome-free multi-step forecast")
        open_scores[view] = metrics(expected,rows[calibration:calibration+len(actions)])
        filter_scores[view] = metrics([p[model] for p in predictions[calibration:]],rows[calibration:])
    retained = {k:learned["state_needed"] and v==CORE for k,v in routes.items()}
    return {"routes":routes,"recurrent":retained,"original_K":learned["K"],"filter":filter_scores,
            "action_only":open_scores,"validation_ll":ll,"log_iid_ratio":lr,"resource":resource}


def summarize(ids,worlds):
    views = worlds[ids[0]]["filter"]
    return {k:{mode:{metric:mean(worlds[w][mode][k][metric] for w in ids) for metric in ("ll","brier")}
               for mode in ("filter","action_only")} |
              {"adoptions":sum(worlds[w]["recurrent"][k] for w in ids)} for k in views}


def evaluate(folder):
    start = time.process_time()
    m,col,cpu = [read(folder/f) for f in ("manifest.json","collection.json","CPU_RELEASE.json")]
    must(m["lease"]==cpu["lease"] and cpu["status"]=="RELEASED" and
         col["manifest_sha256"]==sha256((folder/"manifest.json").read_bytes()).hexdigest(),"collection custody")
    pins = m["pinned_lf"]
    must(set(pins)==set(PINS) and pins["world_discovery_b/core.py"]==FROZEN_CORE,"protected baseline")
    for n,h in pins.items():
        blob = subprocess.check_output(["git","show",f"{m['code_commit']}:{n}"],cwd=ROOT)
        must(sha256(blob).hexdigest()==sha256(source_bytes(ROOT/n)).hexdigest()==h,"frozen source")
    c = m["contract"]
    worlds,families,pos,neg = {},{},{},{}
    for family,ids in c["families"].items():
        for ident in ids:
            res = read(folder/f"{ident}.resource.json")
            must(res==col["roster"][ident],"resource receipt")
            worlds[ident] = audit(folder,ident,family,c,res)
        families[family] = summarize(ids,worlds)
        (pos if family in c["positive"] else neg).update(dict.fromkeys(ids))
    must(len(worlds)==12 and set(worlds)==set(col["roster"]),"complete development roster")
    p,n = summarize(list(pos),worlds),summarize(list(neg),worlds)
    k = c["criteria"]
    reference,guard = p[BASE],p[ROBUST]
    checks = {
        "negative_adoption_cap":n[ROBUST]["adoptions"]<=k["max_negative_recurrent"],
        "iid_adoption_cap":families["iid_null"][ROBUST]["adoptions"]<=k["max_iid_recurrent"],
        "positive_use_survives":guard["adoptions"]>=k["min_positive_recurrent"] and
                        guard["adoptions"]>=reference["adoptions"]*k["min_positive_retention_fraction"],
        "positive_ll_bound":guard["filter"]["ll"]-reference["filter"]["ll"]<=k["max_positive_ll_regret"],
        "positive_brier_bound":guard["filter"]["brier"]-reference["filter"]["brier"]<=k["max_positive_brier_regret"],
        "negative_ll_improvement":n[BASE]["filter"]["ll"]-n[ROBUST]["filter"]["ll"]>=k["min_negative_ll_improvement"],
    }
    write_new(folder/"evaluation.json",{"status":"INDEPENDENTLY_VERIFIED","worlds":worlds,"families":families,
              "positive":p,"negative":n,"checks":checks,"contract_condition_met":all(checks.values()),
              "sealed_leaks":0,"evaluator_cpu_seconds":time.process_time()-start})


if __name__=="__main__":
    evaluate(Path(sys.argv[1]).resolve())
