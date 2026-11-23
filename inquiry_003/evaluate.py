"""Recompute the sealed command execution and score independent future outcomes."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

import psutil

from inquiry_002.evidence import loss
from inquiry_002.run import source_bytes
from world_discovery_b.record import digest, verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .gate import assess, still_possible
from .run import ROOT
from .world import CONDITIONS, JOINT, World


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def brier(p, y):
    return (p-y)**2


def mean_or_none(xs):
    xs = list(xs)
    return mean(xs) if xs else None


def probabilities(x, n):
    return len(x) == n and all(type(p) in (int, float) and 0 < p < 1 for p in x)


def panel(world, contexts, contract, purpose):
    rng = stream(world.ident, purpose)
    return [{"context": context, "action": a, "truth": world.probability(context, a),
             "bits": [world.outcome(context, a, rng) for _ in range(contract["holdout_draws"])]}
            for context in contexts for a in range(4)]


def score(matrix, cases):
    check(len(matrix)*4 == len(cases) and all(probabilities(row,4) for row in matrix), "invalid forecasts")
    items = list(zip([p for row in matrix for p in row], cases))
    def measure(entries):
        return {"brier": mean(brier(p, b) for p,c in entries for b in c["bits"]),
                "log_loss": mean(loss(p,b) for p,c in entries for b in c["bits"]),
                "excess_brier": mean(brier(p,c["truth"]) for p,c in entries),
                "expected_log_loss": mean(loss(p,c["truth"]) for p,c in entries)}
    return {"all":measure(items), "joint":measure([(p,c) for p,c in items if c["context"][:2]==[1,1]])}


def scoped(world, scope, review, c):
    truths = [world.probability(x, scope["action"]) for x in scope["contexts"]]
    true_gap = truths[0]-truths[1]
    effect = abs(true_gap) >= c["objective"]["oracle_effect"]
    proposals = scope["pair_probabilities"]
    risk = [mean(loss(p,y) for p,y in zip(row,truths)) for row in proposals]
    selected = scope["pair"].index(review["winner"]) if review["winner"] is not None else None
    miss = c["objective"]["oracle_miscalibration"]
    admissible = [effect and (row[0]-row[1])*true_gap>0 and all(abs(p-y)<=miss for p,y in zip(row,truths))
                  for row in proposals]
    return {"probabilities":truths,"effect":effect,"adequate_candidates":admissible,"locked_risks":risk,
            "false_approval":selected is not None and
            (not effect or (proposals[selected][0]-proposals[selected][1])*true_gap<=0),
            "calibration_failure":selected is not None and not admissible[selected],
            "wrong_rejection":review["verdict"]=="REVISE" and risk[0]<=risk[1]+1e-12}


def shadow_continue(world, access, scope, review, samples, epoch, c, alpha):
    if review["stop"] not in ("ACCESS_FUTILITY","EVIDENCE_FUTILITY"):
        return None
    expanded = [x.copy() for x in samples]
    settings = stream(world.ident, f"di3-shadow-setup/{epoch}")
    outcomes = stream(world.ident, f"di3-shadow-probe/{epoch}")
    tail = []
    for i in range(review["look"], c["slots"]):
        side = i % 2
        setup = world.setup(scope["paths"][side], access, settings)
        bit = world.outcome(setup["realized"], scope["action"], outcomes)
        matched = setup["realized"]==scope["contexts"][side]
        if matched:
            expanded[side].append(bit)
        tail.append({"side":side,"target":scope["contexts"][side],"setup":setup,
                     "matched":matched,"outcome":bit,"actions":4})
    final = assess(scope, expanded, c["gate"], alpha)
    audit = scoped(world, scope, final, c)
    return {"origin":"EVALUATOR_CONTINUATION_OF_FROZEN_COMMANDS","tail":tail,"final":final,
            "missed_useful":final["winner"] is not None and not (
                audit["false_approval"] or audit["calibration_failure"] or audit["wrong_rejection"]),
            "diagnosis":audit}


def arm_score(output, world, arm, c, seals, shifted_cases, original_cases):
    tag=f"{world.ident}.{arm}"
    policy, access, ending = arm.split("-")
    path=output/f"{tag}.jsonl"
    resource = read(output/f"{tag}.resource.json")
    check(sha256(path.read_bytes()).hexdigest()==resource["journal_sha256"]==seals[tag], f"journal {tag}")
    records=iter(verified_records(path))

    def take(kind):
        row=next(records)
        check(row["kind"]==kind, f"wrong journal order, {tag} {kind}")
        return row["payload"], row["sha256"]

    init,_=take("init")
    check(init["arm"]==arm and init["world"]==world.ident and init["initial_storage"]["cells_used"]==0,"cold start")
    rng_setup=stream(world.ident,"di3-live-setup")
    rng_probe=stream(world.ident,"di3-live-outcome")
    counts=[[0]*4 for _ in CONDITIONS]
    stats=Counter()
    scopes, access_events = [], []
    scope=stop=previous_review=None
    total=c["checkpoints"][-1]
    alpha=c["alpha"]/(c["epochs"]*len(c["looks"]))
    for index in range(total):
        intent,design_hash=take("design_lock")
        setup,_=take("setup_observation")
        prediction,lock=take("prediction_lock")
        observation,_=take("probe_observation")
        update,_=take("update")
        warm=index<c["warmup"]
        epoch,slot=divmod(index-c["warmup"],c["slots"])
        if warm:
            check(intent["phase"]=="WARMUP" and not intent["reallocated"] and intent["decision"] is None
                  and intent["commands"]==[[0,0],[1,0],[2,0]][(index//4)%3]
                  and intent["probe"]==index%4, f"warmup {tag}")
        else:
            check(intent["epoch"]==epoch and intent["slot"]==slot and intent["parent"]==previous_review,
                  f"inquiry continuity {tag}")
            if slot==0:
                scope=intent["theory"]
                check(scope==intent["decision"] and scope["contexts"][0]!=scope["contexts"][1]
                      and len(scope["pair"])==2 and len(set(scope["pair"]))==2
                      and all(probabilities(x,2) for x in scope["pair_probabilities"]), f"scope {tag}")
                check(scope["origin"] in (("CORE_COMPETING_PREDICTIONS","GENERIC_ACQUISITION")
                      if policy=="Q" else ("GENERIC_ACQUISITION",) if policy=="A" else ("RANDOM",)), "question route")
                check(abs(scope["target_gap"]-abs(scope["pair_probabilities"][0][0]-
                      scope["pair_probabilities"][1][0]))<1e-12, "locked gap")
                stats["core_questions_at_epoch_start"]+=scope["origin"]=="CORE_COMPETING_PREDICTIONS"
                samples, stop = [[],[]], None
                theory_sha=design_hash
            else:
                check(intent["theory"] is None,"new hypothesis within test scope")
            check(intent["reallocated"]==(stop is not None), f"budget switch {tag}")
            decision=intent["decision"]
            side=intent["condition"]
            check(intent["target"]==decision["contexts"][side] and intent["commands"]==decision["paths"][side]
                  and intent["probe"]==decision["action"] and
                  (decision==scope and side==slot%2 if stop is None else side==0), f"plan routing {tag}")
        result=world.setup(intent["commands"],access,rng_setup)
        context=setup["realized"]
        action=prediction["action"]
        bit=observation["bit"]
        check(intent["index"]==index and intent["setup_cost"]==3 and intent["probe_cost"]==1
              and setup=={"design_lock":design_hash, **result} and prediction["design_lock"]==design_hash
              and action==intent["probe"] and prediction["context"]==context
              and observation["prediction_lock"]==update["prediction_lock"]==lock
              and bit==world.outcome(context,action,rng_probe), f"causal replay {tag} {index}")
        check(probabilities([prediction["mixed_p"],update["mixed_after"]],2),"probability invalid")
        context_id=CONDITIONS.index(tuple(context))
        actual_new=sum(counts[context_id])==0
        check(prediction["realized_new"]==actual_new,"new context incorrectly attributed")
        truth=world.probability(context,action)
        target=intent["target"]
        match=target==context
        if not warm:
            stats["target_choices"]+=1
            stats["target_matches"]+=match
            stats["unseen_target_choices"]+=sum(counts[CONDITIONS.index(tuple(target))])==0
            stats["reached_unseen_target"]+=match and actual_new
            stats["post_warmup_noise_probes"]+=truth==0.5
            stats["reallocated_slots"]+=intent["reallocated"]
            stats["reallocated_new_context"]+=intent["reallocated"] and match and actual_new
            stats["reallocated_unseen_context_action"]+=intent["reallocated"] and match and counts[context_id][action]==0
            stats["reallocated_noise_probes"]+=intent["reallocated"] and truth==0.5
            stats["setup_failures"]+=not match
            stats["interlock_commands"]+=sum(row["status"]=="INTERLOCK" for row in setup["events"])
            stats["pulse_failure_commands"]+=sum(row["status"]=="PULSE_FAILURE" for row in setup["events"])
            stats["repeated_existing_noise_probes"]+=not intent["reallocated"] and not actual_new and truth==0.5
            stats["joint_requests"]+=tuple(target)==JOINT
            stats["joint_matches"]+=tuple(target)==JOINT and match
            stats["first_joint_reached_as_intended"]+=tuple(context)==JOINT and actual_new and match
            stats["incidental_first_joint"]+=tuple(context)==JOINT and actual_new and not match
            frozen=[row[intent["condition"]] for row in intent["decision"]["pair_probabilities"]] if match else None
            check(frozen==prediction["fixed_pair_p"],"prediction lock changed")
            if tuple(target)==JOINT or actual_new:
                event={"step":index,"target":target,"context":context,"matched":match,
                       "action":action,"phase":intent["phase"],"origin":intent["decision"]["origin"],
                       "design_lock":design_hash,"prediction_lock":lock,"outcome":bit,
                       "truth":truth,"parent":intent["parent"],"setup":setup["events"],
                       "before":prediction["mixed_p"],"after":update["mixed_after"],
                       "p_frozen":prediction["fixed_pair_p"],"weights_before":prediction["pair_weights"],
                       "weights_after":update["pair_weights_after"]}
                if match:
                    event["incremental_expected_brier_gain"] = brier(event["before"],truth)-brier(event["after"],truth)
                    row=prediction["fixed_pair_p"]
                    risks=[loss(p,truth) for p in row]
                    i=min(range(2),key=lambda j:risks[j])
                    w0,w1=prediction["pair_weights"],update["pair_weights_after"]
                    event["oracle_preferred_log_odds_gain"] = (
                        math.log(w1[i]/w1[1-i])-math.log(w0[i]/w0[1-i]) if risks[0]!=risks[1] else None)
                access_events.append(event)
            if stop is None and match:
                samples[intent["condition"]].append(bit)
        counts[context_id][action]+=1
        check(update["counts"]==counts,"observed experience count diverged")
        review=update["review"]
        look=slot+1
        expected_review=not warm and stop is None and (look==c["slots"] or ending=="S" and look in c["looks"])
        check((review is not None)==expected_review,"unplanned interim look")
        if review is not None:
            wanted=assess(scope,samples,c["gate"],alpha)
            check(all(review[key]==value for key,value in wanted.items()) and review["look"]==look,"gate replay")
            if look==c["slots"]:
                reason="HORIZON"
            elif wanted["winner"] is not None:
                reason="VERIFIED"
            elif any(not x for x in samples):
                reason="ACCESS_FUTILITY"
            elif not still_possible(samples,(c["slots"]-look)//2,c["gate"],alpha):
                reason="EVIDENCE_FUTILITY"
            else:
                reason=None
            check(review["stop"]==reason and review["decision"]==(review["verdict"] if reason else "CONTINUE"),
                  "stopping decision mismatch")
            if reason:
                stop=review if look<c["slots"] else None
                previous_review={"epoch":epoch,"look":look,"verdict":review["verdict"],
                                 "reason":reason,"winner":review["winner"]}
                audit=scoped(world,scope,review,c)
                extension=shadow_continue(world,access,scope,review,samples,epoch,c,alpha)
                stats["scopes"]+=1
                stats[f"verdict_{review['verdict']}"]+=1
                stats[f"stop_{reason}"]+=1
                stats["false_approvals"]+=audit["false_approval"]
                stats["wrong_rejections"]+=audit["wrong_rejection"]
                stats["calibration_failures"]+=audit["calibration_failure"]
                stats["missed_useful_after_early_stop"]+=bool(extension and extension["missed_useful"])
                stats["futile_true_effect"]+=bool(extension and audit["effect"])
                stats["prospective_discriminators"]+=scope["target_gap"]>=c["objective"]["target_min_gap"]
                stats["prospective_discriminators_reached"]+=(
                    scope["target_gap"]>=c["objective"]["target_min_gap"] and bool(samples[0]))
                stats["prospective_discriminators_verified"]+=(
                    scope["target_gap"]>=c["objective"]["target_min_gap"] and review["winner"] is not None
                    and not audit["false_approval"])
                scopes.append({"epoch":epoch,"theory_lock":theory_sha,"theory":scope,
                               "review":review,"samples":samples,"oracle":audit,"shadow":extension})
    locked,tail=take("heldout_lock")
    check(next(records,None) is None and tail==resource["terminal_hash"],"heldout chain")
    full_grid=world.score_grid()
    check(locked["shifted"]==full_grid and locked["in_domain"]==[list(x) for x in CONDITIONS],
          "heldout contexts")
    check(set(map(int,locked["forecasts"]))==set(c["checkpoints"]),"checkpoints")
    panels={}
    for step, variants in locked["forecasts"].items():
        check(set(variants)=={"full","without_reallocation","without_new_conditions"}, "diagnostic variants")
        panels[step]={name:{"shifted":score(values[:4],shifted_cases),
                             "in_domain":score(values[4:],original_cases)} for name,values in variants.items()}
    check(resource["probe_actions"]==total and resource["setup_actions"]==total*3
          and resource["total_actions"]==total*4 and resource["reallocated_slots"]==stats["reallocated_slots"]
          and resource["failed_target_setups"]==stats["setup_failures"] and len(scopes)==c["epochs"],
          f"resource replay {tag}")
    check(resource["worker_cpu_seconds"]<=c["limits"]["worker_cpu_seconds"] and
          resource["worker_peak_rss_bytes"]<=c["limits"]["worker_peak_rss_bytes"],f"resource cap {tag}")
    final=panels[str(total)]
    local_gain=panels[str(c["warmup"])]["full"]["in_domain"]["joint"]["excess_brier"]-final["full"]["in_domain"]["joint"]["excess_brier"]
    transfer=final["without_new_conditions"]["shifted"]["joint"]["excess_brier"]-final["full"]["shifted"]["joint"]["excess_brier"]
    failure="NO_JOINT_SELECTION"
    if stats["joint_requests"]:
        if not stats["joint_matches"]:
            failure="SELECTED_NOT_REACHED"
        elif local_gain<=0:
            failure="REACHED_WITHOUT_EXPECTED_LOCAL_GAIN"
        elif transfer<=0:
            failure="LOCAL_GAIN_WITHOUT_SHIFTED_CONTRIBUTION"
        else:
            failure="LOCAL_GAIN_WITH_POSITIVE_SHIFTED_CONTRIBUTION"
    return {"world":world.ident,"family":world.family,"arm":arm,"counts":dict(stats),
            "panels":panels,"scopes":scopes,"access_events":access_events,"resources":resource,
            "joint_access_diagnosis":failure,"expected_local_gain":local_gain,
            "expected_shifted_joint_contribution":transfer,"cells_final":update["cells"],
            "heldout_lock":tail}


def representation(output,c,panels):
    path=output/"oracle_forced_diagnostic.jsonl"
    receipt=read(output/"oracle_diagnostic_receipt.json")
    records=list(verified_records(path))
    check(len(records)==len(c["worlds"]["parity"])*6 and records[-1]["sha256"]==receipt["tip"],"oracle diagnostic chain")
    result=[]
    for i in range(0,len(records),3):
        plan,data,forecast=records[i:i+3]
        d=plan["payload"]
        p=forecast["payload"]
        check([x["kind"] for x in (plan,data,forecast)]==[
            "external_plan","external_training","external_prediction_lock"] and
            data["payload"]["plan"]==p["plan"]==plan["sha256"], "oracle diagnostic timeline")
        world=World.generate("parity",d["ident"])
        expected=[]
        for context in d["conditions"]:
            for action in range(4):
                rng=stream(d["ident"],f"di3-oracle-training/{tuple(context)}/{action}")
                expected.extend([context,action,world.outcome(context,action,rng)]
                                for _ in range(d["count_per_context_action"]))
        check(expected==data["payload"]["records"],"force diagnostic replay")
        truth=panels[d["ident"]]["shifted"]
        projected = {}
        for row in truth + panels[d["ident"]]["in_domain"]:
            key = (*row["context"][:2], row["action"])
            projected.setdefault(key, set()).add(row["truth"])
        representable = len(projected) == 16 and all(len(values) == 1 for values in projected.values())
        result.append({**d,"training_count":len(expected),"forced_setup_count":len(expected),
                       "analytic_pair_partition_capacity":representable,
                       "ensemble":score(p["ensemble"],truth),"mask_0_1_readout":score(p["pair_only"],truth),
                       "forecast_lock":forecast["sha256"]})
    return result


def summary(rows,last):
    keys=set().union(*(r["counts"] for r in rows))
    counts={k:sum(r["counts"].get(k,0) for r in rows) for k in sorted(keys)}
    values={region: {key:mean(r["panels"][last]["full"]["shifted"][region][key] for r in rows)
                    for key in ("brier","log_loss","excess_brier")} for region in ("all","joint")}
    return {"n_worlds":len(rows),"counts":counts,"final_shifted":values,
            "same_trajectory_reallocation_observed_gain":{
               key:mean(r["panels"][last]["without_reallocation"]["shifted"]["all"][key]-
                        r["panels"][last]["full"]["shifted"]["all"][key] for r in rows)
               for key in ("brier","log_loss")},
            "mean_shifted_joint_access_contribution":mean(r["expected_shifted_joint_contribution"] for r in rows),
            "first_joint_failure_modes":dict(Counter(r["joint_access_diagnosis"] for r in rows)),
            "worker_cpu_seconds":sum(r["resources"]["worker_cpu_seconds"] for r in rows),
            "worker_peak_rss_bytes":max(r["resources"]["worker_peak_rss_bytes"] for r in rows)}


def main(output):
    started=time.process_time()
    m=read(output/"manifest.json")
    seal=read(output/"collection.json")
    check(digest(m)==seal["manifest_sha"] and seal["status"]=="COLLECTED","unsealed collection")
    check(all(sha256(source_bytes(ROOT/path)).hexdigest()==v for path,v in m["sha256_lf"].items()),"source pins")
    c=m["contract"]
    check(c==read(ROOT/"inquiry_003/contract.json") and c["stage"]=="DEVELOPMENT_ONLY","invalid dev contract")
    results, aggregate, panels, paired={}, {}, {}, []
    last=str(c["checkpoints"][-1])
    pairs={"access_at_fixed":("Q-O-F","Q-L-F"),"access_at_sequential":("Q-O-S","Q-L-S"),
           "stopping_if_locked":("Q-L-S","Q-L-F"),"stopping_if_open":("Q-O-S","Q-O-F"),
           "question_vs_active":("Q-O-S","A-O-S"),"question_vs_random":("Q-O-S","R-O-S")}
    for family,ids in c["worlds"].items():
        for ident in ids:
            check(ident not in results,"independent ID reused")
            world=World.generate(family,ident)
            shifted=panel(world,world.score_grid(),c,"di3-heldout-shifted")
            original=panel(world,[list(x) for x in CONDITIONS],c,"di3-heldout-in-domain")
            panels[ident]={"origin":"EVALUATOR_ONLY","shifted":shifted,"in_domain":original}
            arm={a: arm_score(output,world,a,c,seal["journal_sha"],shifted,original) for a in c["arms"]}
            results[ident]=arm
            for name,(a,b) in pairs.items():
                paired.append({"world":ident,"family":family,"contrast":name,"treatment":a,"control":b,
                               "gain":{k:arm[b]["panels"][last]["full"]["shifted"]["all"][k]-
                                       arm[a]["panels"][last]["full"]["shifted"]["all"][k]
                                       for k in ("brier","log_loss","excess_brier")},
                               "additional_cpu":arm[a]["resources"]["worker_cpu_seconds"]-
                                                arm[b]["resources"]["worker_cpu_seconds"]})
        aggregate[family]={a:summary([results[i][a] for i in ids],last) for a in c["arms"]}
    check(len(seal["journal_sha"])==len(results)*len(c["arms"]),"missing or extra arm")
    diagnostic=representation(output,c,panels)
    result={"status":"DEV_TESTED","world_count":len(results),"aggregate":aggregate,"worlds":results,
            "paired_factorial":paired,"evaluation_panels":panels,"representation":diagnostic,
            "evaluator_cpu_seconds":time.process_time()-started,
            "evaluator_peak_rss_bytes":getattr(psutil.Process().memory_info(),"peak_wset",None)}
    write_new(output/"evaluation.json",result)
    return result


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("usage: python -m inquiry_003.evaluate COLLECTED_DEVELOPMENT_DIRECTORY")
    result=main(Path(sys.argv[1]).resolve())
    print(json.dumps({k:result[k] for k in ("status","world_count","evaluator_cpu_seconds")}))
