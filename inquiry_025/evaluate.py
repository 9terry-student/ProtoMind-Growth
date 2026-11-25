"""Independent audit of matched action exposure and checked routes."""
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from inquiry_010.run import source_bytes
from inquiry_023.evaluate import CORE, ML, NULL, SH, SSM, Independent, Replay, close, loss, metrics, must, read
from inquiry_023.world import DynamicalWorld23
from world_discovery_b.record import digest, verified_records
from world_discovery_b.run import write_new
from .run import FROZEN_CORE, PINS, ROOT

SCHEDULES = ("STANDARD","MATCHED")
DEPLOY = "deployment"
BASE = "FROZEN-023"


def decide(calibration,base,c,initial):
    scores = {a:mean(loss(p[a],y) for p,y in calibration) for a in (CORE,base,NULL,SSM)}
    n = c["verify_steps"]
    margin = c["min_guard_mean_gain"]
    lr = n*(math.log(2)-scores[CORE])
    w = scores[base]-scores[CORE] >= margin
    sufficient = initial and w and scores[NULL]-scores[CORE] >= margin and lr >= c["log_iid_evidence_min"]
    chosen = CORE if sufficient else NULL if scores[base]-scores[NULL]>=c["null_fallback_margin"] else base
    options = [base,NULL,*([CORE] if initial else [])]
    ref = min(scores[k] for k in options)
    masses = [math.exp(n*(ref-scores[k])) for k in options]
    return {"hard":chosen,"soft":dict(zip(options,[v/sum(masses) for v in masses])),
            "candidates":scores,"log_iid_ratio":lr}


def audit(folder,ident,family,c,resource):
    path = folder/f"{ident}.jsonl"
    must(sha256(path.read_bytes()).hexdigest()==resource["sha256"] and path.stat().st_size==resource["bytes"],"raw journal seal")
    world = DynamicalWorld23.generate(ident,family)
    model, tape, judged, references, staged = None, {}, {}, {}, False
    applied = None
    predictions, pending, reveal = [], None, None
    physical = Counter()
    for row in verified_records(path):
        tag,d,h = row["kind"],row["payload"],row["sha256"]
        if tag == "init":
            must(d=={"id":ident,"family":family,"state_slots":0},"no supplied hidden state")
        elif tag == "train_settings_lock":
            training = d["path"]
            fit = h
        elif tag == "training_observed":
            t = Replay(world,"train")
            must(d["lock"]==fit and len(training)==len(d["observations"])==c["train_steps"],"training tape")
            for point,x in zip(training,d["observations"]):
                must(point=={"o":x["o"],"a":x["a"]} and x["a"]==world.sample_action(t.random["a"]),"same training settings")
                t.check(x)
            physical["train"] += len(t.rows)
        elif tag == "learned":
            formed = d["state_needed"]
            s = d["static_validation"]
            base = SH if s[SH]["val_obj"]+c["window_selection_margin"]<s[ML]["val_obj"] else ML
            must(d["window_fallback"]==base,"fixed comparison")
        elif tag == "training_checkpoint":
            cp = d["checkpoint"]
            must(digest(cp)==d["sha256"] and not cp["visible_history"],"initial state reproducible")
            model = cp["arms"]
            must(set(model)==set(c["policies"]) and formed==(model[CORE]["model"]["kind"]=="latent"),"learner structure")
        elif tag == "episode":
            scope = d["scope"]
            expected = [*SCHEDULES,DEPLOY][len(tape)]
            must(model is not None and scope==expected and set(d["models"])==set(model),"exact episode roster")
            tag_name = "holdout" if scope==DEPLOY else "verify-same-start"
            must(d["tag"]==tag_name,"new evaluation stream")
            tape[scope] = Replay(world,tag_name)
            models = {k:Independent(z,cold=True) for k,z in model.items()}
            cal = []
        elif tag == "prediction_lock":
            scope = d["scope"]
            x = tape[scope]
            i = len(x.rows)
            expected_label = "warmup" if i<c["warmup"] else "score" if scope==DEPLOY else "verify"
            mode = "unseen_path" if scope!="STANDARD" and i>=c["warmup"] else "train"
            must(pending is None and reveal is None and d["t"]==i and d["split"]==expected_label and
                 d["a"]==world.sample_action(x.random["a"],mode,i-c["warmup"]),"locked executed action")
            warm = d["split"]=="warmup"
            if scope==DEPLOY and not warm:
                must(applied and d["choice_lock"]==applied and "applied_predictions" in d,"deployment after both decisions")
            else:
                must(d["choice_lock"] is None and "applied_predictions" not in d,"no deployment during verification")
            pending = h,d
        elif tag == "observed":
            lid,p = pending
            step,scope = d["row"],d["scope"]
            must(d["lock"]==lid and d["returned_to_core"] and scope==p["scope"] and
                 (step["o"],step["a"],step["t"])==(p["o"],p["a"],p["t"]),"outcome custody")
            tape[scope].check(step)
            raw = {k:arm.step(step["o"],step["a"],step["y"]) for k,arm in models.items()}
            must(set(raw)==set(p["predictions"]) and close(list(raw.values()),[p["predictions"][k] for k in raw]),
                 "checkpoint-derived base forecasts")
            if d["split"]=="verify":
                cal.append((raw,step["y"]))
            elif d["split"]=="score":
                forecasts = {BASE:raw[CORE],NULL:raw[NULL],SSM:raw[SSM]}
                for mode,v in judged.items():
                    forecasts[mode+"/HARD"] = raw[v["hard"]]
                    forecasts[mode+"/SOFT"] = math.fsum(raw[k]*w for k,w in v["soft"].items())
                got = p["applied_predictions"]
                must(set(got)==set(forecasts) and close(list(forecasts.values()),[got[k] for k in forecasts]),"locked route prediction")
                predictions.append(forecasts)
            physical[scope] += 1
            pending,reveal = None,h
        elif tag == "revealed":
            must(reveal==d["observed"],"teacher timestamp")
            reveal = None
        elif tag == "verification":
            mode = d["scope"]
            must(mode in SCHEDULES and mode not in judged and pending is None and reveal is None and len(cal)==c["verify_steps"],
                 "predeclared verification length")
            v = decide(cal,base,c,formed)
            must(d["hard"]==v["hard"] and set(d["soft"])==set(v["soft"]) and
                 close([d["soft"][k] for k in v["soft"]],list(v["soft"].values())) and
                 close([d["log_iid_ratio"]],[v["log_iid_ratio"]]) and
                 close([d["candidates"][k] for k in v["candidates"]],list(v["candidates"].values())), "independent guarded choices")
            judged[mode],references[mode] = v,h
        elif tag == "deployment_lock":
            must(set(judged)==set(SCHEDULES) and references==d["verifications"] and len(tape[DEPLOY].rows)==c["warmup"],
                 "cross-application has no inherited hidden state")
            for k,fit in d["conditions"].items():
                must(fit["hard"]==judged[k]["hard"] and close([fit["soft"][x] for x in judged[k]["soft"]],
                     list(judged[k]["soft"].values())),"deployed route frozen")
            applied = h
        elif tag == "cost":
            must(d["physical"]==dict(physical)==resource["physical_interactions"] and d["cost"]==resource["cpu_counts"] and
                 h==resource["tip"] and pending is None and reveal is None,"final resource custody")
            staged = True
        else:
            raise ValueError(tag)
    W = c["warmup"]
    must(staged and len(tape[DEPLOY].rows)==W+c["deployment_steps"] and len(predictions)==c["deployment_steps"] and
         all(len(tape[k].rows)==W+c["verify_steps"] for k in SCHEDULES),"full physical action budgets")
    must(tape["STANDARD"].rows[:W]==tape["MATCHED"].rows[:W],"same pre-intervention experience")
    actions = {k:[x["a"] for x in t.rows[W:]] for k,t in tape.items()}
    must(actions["MATCHED"]==actions[DEPLOY],"matched experimental intervention")
    result = {arm:metrics([p[arm] for p in predictions],tape[DEPLOY].rows[W:]) for arm in predictions[0]}
    return {"scores":result,"judgments":judged,"actions":actions,"formed":formed,"resource":resource}


def aggregate(ids,worlds):
    return {k:{m:mean(worlds[w]["scores"][k][m] for w in ids) for m in ("ll","brier")}
            for k in worlds[ids[0]]["scores"]} | {
              "adoptions":{s:sum(worlds[w]["judgments"][s]["hard"]==CORE for w in ids) for s in SCHEDULES},
              "mean_recurrent_weight":{s:mean(worlds[w]["judgments"][s]["soft"].get(CORE,0.) for w in ids) for s in SCHEDULES}}


def evaluate(folder):
    start = time.process_time()
    m,col,release = [read(folder/p) for p in ("manifest.json","collection.json","CPU_RELEASE.json")]
    must(m["lease"]==release["lease"] and release["status"]=="RELEASED" and
         col["manifest_sha256"]==sha256((folder/"manifest.json").read_bytes()).hexdigest(),"sealed custody")
    pins = m["pinned_lf"]
    must(set(pins)==set(PINS) and pins["world_discovery_b/core.py"]==FROZEN_CORE,"protected Core")
    for n,h in pins.items():
        blob = subprocess.check_output(["git","show",f"{m['code_commit']}:{n}"],cwd=ROOT)
        must(sha256(blob).hexdigest()==sha256(source_bytes(ROOT/n)).hexdigest()==h,"frozen sources")
    c = m["contract"]
    groups = {"positive":[],"negative":[]}
    worlds,families = {},{}
    for family,ids in c["families"].items():
        for w in ids:
            r = read(folder/f"{w}.resource.json")
            must(r==col["roster"][w],"resource receipt")
            worlds[w] = audit(folder,w,family,c,r)
        groups["positive" if family in c["positive"] else "negative"] += ids
        families[family] = aggregate(ids,worlds)
    must(len(worlds)==12 and set(worlds)==set(col["roster"]),"exact study roster")
    p,n = (aggregate(groups[k],worlds) for k in ("positive","negative"))
    k = c["criteria"]
    checks = {"positive_improvement":p["STANDARD/HARD"]["ll"]-p["MATCHED/HARD"]["ll"]>=k["min_positive_ll_gain"],
              "negative_regret":n["MATCHED/HARD"]["ll"]-n["STANDARD/HARD"]["ll"]<=k["max_negative_ll_regret"],
              "false_route_increase":n["adoptions"]["MATCHED"]-n["adoptions"]["STANDARD"]<=k["max_negative_adoption_increase"]}
    write_new(folder/"evaluation.json",{"status":"INDEPENDENTLY_VERIFIED","worlds":worlds,"families":families,
              "positive":p,"negative":n,"checks":checks,"contract_condition_met":all(checks.values()),
              "sealed_leaks":0,"evaluator_cpu_seconds":time.process_time()-start})


if __name__=="__main__":
    evaluate(Path(sys.argv[1]).resolve())
