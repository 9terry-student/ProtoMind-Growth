"""Read back all locks and compute world-root paired development contrasts."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from p18_open_concept_h004.wire import digest, file_hash, lock
from .world import World


def read(path):
    return json.loads(path.read_bytes())


def indexed(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def query_history(path, stage, count):
    history=[]
    for t in range(count):
        qpath=path/"queries"/f"{stage}_{t:03d}.json"
        action=read(qpath)
        res=read(path/"queries"/f"{stage}_{t:03d}.response.json")
        assert file_hash(qpath)==res["query_sha256"]
        assert action["phase"]==stage and action["step"]==t
        assert action.get("history_sha256")==digest(history)
        i,a=action["selected"]
        assert res["row"][:2]==[action["menu"][i],a]
        history.append(res["row"])
    return history


def goals_summary(path, view, goals):
    summary={}
    for channel in (None,0,1):
        used=[g for g in goals if channel is None or g["channel"]==channel]
        label="goal" if channel is None else f"goal_ch{channel}"
        summary.update({f"{label}_success":mean(g["success"] for g in used),
                        f"{label}_actions":mean(g["actions"] for g in used),
                        f"{label}_regret":mean(g["oracle_return"]-g["gain"] for g in used),
                        f"{label}_wrong_rate":sum(s["wrong_action"] for g in used for s in g["steps"])/sum(g["actions"] for g in used)})
    for idx,g in enumerate(goals):
        assert bool(g["gain"]>=.82)==g["success"]
        assert abs(sum(a["gain"] for a in g["steps"])-g["gain"])<1e-12
        assert g["oracle_return"]+1e-12>=g["gain"]
        for t,info in enumerate(g["steps"]):
            p=path/"goals"/f"{view}_{idx:02d}_{t:02d}.json"
            q=read(p)
            obs=read(path/"goals"/f"{view}_{idx:02d}_{t:02d}.response.json")
            assert file_hash(p)==info["commit_sha256"]==obs["action_receipt"]
            assert q["action"]==info["action"] and obs["gain"]==info["gain"]
            if t+1 < len(g["steps"]):
                next_=read(path/"goals"/f"{view}_{idx:02d}_{t+1:02d}.json")
                assert next_["x"]==obs["x"] and obs["done"] is False
            else:
                assert obs["done"] is True
    return summary


def verify_source(run,path,budget,hashes):
    src=read(path/"SOURCE_RUN.json")
    all_states={}
    prior=None
    for s in src["trace"]:
        p=run/s["file"]
        assert file_hash(p)==s["sha256"] and s["parent_sha256"]==prior
        all_states[s["phase"]]=read(p)
        prior=s["sha256"]
    assert len({v["runtime_token"] for v in src["trace"]})==1
    assert all_states["cold"]["models"]=={} and all_states["cold"]["source_capsule"] is None
    for stage in ("A","B"):
        n=budget[stage]
        rows=query_history(path,stage,n)
        h=read(path/"PREDICTION_LOCKS"/f"{stage}_{n:03d}.json")
        assert h["local_evidence_sha256"]==digest(rows)==all_states[stage]["experience_sha256"][stage]
        assert h["source_code_sha256"]==hashes
        assert h["model_sha256"]==next(v["sha256"] for v in src["trace"] if v["phase"]==stage)
    return src,all_states["B"]


def verify_target(run,path,proto,hashes,by_source):
    res=read(path/"result.json")
    row={k:res[k] for k in ("family","arm","seed")}
    nC=proto["budget"]["C"]
    history=query_history(path,"C",nC)
    assert digest(history)==res["C_history_sha256"]
    trace=res["lineage"]
    is_source=res["source_receipt"] is not None
    main=res["arm"] in {"TRANSFER_FULL","RANDOM_SOURCE"}
    src,archive=by_source["unrelated" if res["arm"]=="RANDOM_SOURCE" else "related"]
    if is_source:
        assert res["source_receipt"]==src
    prior=trace[0]["parent_sha256"]
    if is_source and not main:
        assert prior==src["trace"][-1]["sha256"]
        assert trace[0]["runtime_token"]!=src["trace"][-1]["runtime_token"]
    lineage_hashes={}
    for s in trace:
        p=run/s["file"]
        assert s["parent_sha256"]==prior and s["sha256"]==file_hash(p)
        saved=read(p)
        assert saved["runtime_token"]==s["runtime_token"] and saved["id"]==s["logical_instance"]
        lineage_hashes[s["phase"]]=s["sha256"]
        prior=s["sha256"]
    if main:
        assert [x["phase"] for x in trace[:3]]==["cold","A","B"]
    assert len({x["runtime_token"] for x in trace})==1
    target_filter={"arm":res["arm"],"root":res["seed"],"family":res["family"]}
    locked={}
    for t in proto["C_stages"]:
        p=path/"PREDICTION_LOCKS"/f"C_{t:03d}.json"
        h=file_hash(p)
        record=read(p)
        assert record["n"]==t and record["local_evidence_sha256"]==digest(history[:t])
        assert record["source_code_sha256"]==hashes
        state=read(path/f"model_C{t:02d}.json")
        assert record["model_sha256"]==file_hash(path/f"model_C{t:02d}.json")==lineage_hashes[f"C{t:02d}"]
        if is_source:
            assert state["source_capsule"]==archive["source_capsule"]
            assert state["models"]["A"]==archive["models"]["A"] and state["models"]["B"]==archive["models"]["B"]
        locked[t]=record
        assert h==res["final_PREDICTION_LOCKS"][str(t)]
        truth=np.asarray(res["evaluation"]["truth"][str(t)])
        for view,pred in record["predictions"].items():
            score=float(np.mean((np.asarray(pred)-truth)**2))
            assert abs(score-res["evaluation"]["scores"][str(t)][view]["mse"])<1e-12
    e=res["evaluation"]
    row.update({f"mse_C{t:02d}":e["scores"][str(t)]["selected"]["mse"] for t in proto["C_stages"]})
    for stage in ("A","B"):
        prefix="source_unrelated" if row["arm"]=="RANDOM_SOURCE" else "source_related"
        prior=read(path.parent/prefix/"PREDICTION_LOCKS"/f"{stage}_{proto['budget'][stage]:03d}.json") if is_source else None
        if is_source:
            retained=read(path/"PREDICTION_LOCKS"/"retention.json")
            assert prior["predictions"]["local"]==retained["predictions"][stage]
        row[f"retention_{stage}_mse"]=e["retention"].get(stage,{}).get("mse")
    final=locked[nC]
    m=final["views"]["mapping"]
    truth=e["mapping_to_A"] if not m or m["source_index"]==0 else e["mapping_to_B"]
    row["sensor_exact"]=None if not m else m["sensor"]==truth["sensor"]
    row["action_exact"]=None if not m else m["actions"]==truth["actions"]
    row["mapping_exact"]=None if not m else bool(row["sensor_exact"] and row["action_exact"])
    row["mapping_confidence"]=None if not m else m["confidence"]
    row["C00_top_map_prior"]=None if locked[0]["views"]["mapping"] is None else locked[0]["views"]["mapping"]["confidence"]
    row["passive_equivalence_rmse"]=e["passive_equivalence_rmse"]
    row["active_distinguishing"]=sum(e["active_distinguishing"]) if e["active_distinguishing"] else None
    row["held_channel_0"]=0 in res["quarantined"]
    row["held_channel_1"]=1 in res["quarantined"]
    row["active_channel_0"],row["active_channel_1"]=res["final_routing"]
    row["law0_mse"]=e["scores"]["18"]["selected"]["channels"][0]
    row["law1_mse"]=e["scores"]["18"]["selected"]["channels"][1]
    shifted=e["scores"].get("9_against_changed_law",{}).get("selected",{})
    row["stale_shift_ch0_mse"]=shifted.get("channels",[None,None])[0]
    row["stale_shift_ch1_mse"]=shifted.get("channels",[None,None])[1]
    row.update(goals_summary(path,"selected",e["goals"]["selected"]))
    row.update({k:v for k,v in res["resource"].items() if isinstance(v,(int,float))})
    row["total_action_including_source"]=row["source_samples"]+row["query_actions"]+sum(g["actions"] for g in e["goals"]["selected"])
    row["ablation_goal_replays"]=sum(v for k,v in res["resource"]["goal_actions"].items() if k!="selected")
    ablations={}
    if row["arm"]=="TRANSFER_FULL":
        base=e["scores"]["18"]["selected"]
        for view,keep in (("block_channel_0",1),("block_channel_1",0),("block_both",None),("restore_channel_0",None)):
            metric=e["scores"]["18"][view]
            goals=goals_summary(path,view,e["goals"][view])
            if keep is not None:
                assert metric["channels"][keep]==base["channels"][keep]
                assert goals[f"goal_ch{keep}_success"]==row[f"goal_ch{keep}_success"]
            ablations[view]={"mse_delta":metric["mse"]-base["mse"],
                             "channel_delta":[float(a-b) for a,b in zip(metric["channels"],base["channels"],strict=True)],
                             "goal_success_delta":goals["goal_success"]-row["goal_success"],
                             "goal_ch0_success_delta":goals["goal_ch0_success"]-row["goal_ch0_success"],
                             "goal_ch1_success_delta":goals["goal_ch1_success"]-row["goal_ch1_success"]}
        assert all(v==0 for v in [ablations["restore_channel_0"]["mse_delta"],ablations["restore_channel_0"]["goal_success_delta"]])
    dep=[{**target_filter,**event} for event in res["dependency_events"]]
    return row,trace,ablations,dep,res


def stats(x):
    return {"n_roots":len(x),"mean":mean(x),"sd":stdev(x) if len(x)>1 else None,
            "positive_roots":sum(v>0 for v in x),"negative_roots":sum(v<0 for v in x),
            "equal_roots":sum(v==0 for v in x),"min":min(x),"max":max(x)}


def aggregate(rows,metrics):
    return {k:stats([r[k] for r in rows if r.get(k) is not None])
            for k in metrics if any(r.get(k) is not None for r in rows)}


def w2_structure(seed,cfg):
    m=World(seed,"W2","A",cfg)
    n=World(seed,"W2","C",cfg)
    x=n.holdout
    a,b=m.response(x),n.response(x)
    return {"seed":seed,"source_action_channel_std":a.std(axis=0).tolist(),
            "target_action_channel_std":b.std(axis=0).tolist(),
            "same_physical_response_mse":float(((a-b)**2).mean()),"origin":"EVALUATOR_ONLY"}


def jsonl(path,rows):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False,sort_keys=True)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir()
    (a.out/"PREDICTION_LOCKS").mkdir()
    run=read(a.run/"RUN.json"); protocol=run["protocol"]
    assert read(a.run/"PROCESS.json")["evaluator"]!=run["learner_pid"]
    done=read(a.run/"COMPLETED.json")
    n=sum(len(x) for x in protocol["roots"].values())*len(protocol["arms"])+len(protocol["roots"]["W2"])
    assert len(done["arms"])==len(set(done["arms"]))==n
    rows,trace,all_ablations,dep,locks=[],[],[],[],{}
    pairs=defaultdict(dict)
    raw_pairs=defaultdict(dict)
    source_hashes={}
    for name in done["arms"]:
        path=a.run/name
        if path.parent not in source_hashes:
            source_hashes[path.parent]={kind:verify_source(a.run,path.parent/f"source_{kind}",protocol["budget"],run["source_hashes"])
                                        for kind in ("related","unrelated")}
        row,t,av,k,res=verify_target(a.run,path,protocol,run["source_hashes"],source_hashes[path.parent])
        key=(row["family"],row["seed"])
        arm=row["arm"]
        pairs[key][arm]=row
        raw_pairs[key][arm]=res
        rows.append(row)
        trace.extend({"case":name,**v} for v in t)
        dep.extend(k)
        locks[name]=res["final_PREDICTION_LOCKS"]
        if av:
            all_ablations.append({"family":row["family"],"seed":row["seed"],"interventions":av})
    for _, rr in raw_pairs.items():
        full=rr["TRANSFER_FULL"]
        for name in ("TRANSFER_BLOCK","FORCE_INTEGRATE"):
            if name in rr:
                assert full["C_history_sha256"]==rr[name]["C_history_sha256"]
                assert full["C_choices"]==rr[name]["C_choices"]
                assert full["source_receipt"]==rr[name]["source_receipt"]
    with (a.out/"WORLD_METRICS.csv").open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    jsonl(a.out/"CORE_CONTINUITY_TRACE.jsonl",trace)
    jsonl(a.out/"KNOWLEDGE_DEPENDENCY_TRACE.jsonl",dep)
    lock(a.out/"PREDICTION_LOCKS/INDEX.json",{"paths_in_zip":"raw/dev-v1/<case>/PREDICTION_LOCKS/C_<number>.json",
                                  "cases":locks,"digest":"SHA-256","verified_cases":n})
    metrics=("mse_C00","mse_C09","mse_C18","goal_success","goal_regret","goal_actions","goal_wrong_rate",
             "active_distinguishing","law0_mse","law1_mse","held_channel_0","held_channel_1","mapping_exact",
             "active_channel_0","active_channel_1","stale_shift_ch0_mse","stale_shift_ch1_mse",
             "learner_cpu_seconds","inherited_learner_cpu_seconds","evaluator_cpu_seconds","total_action_including_source",
             "source_samples","candidate_reads","learner_peak_sampled_rss","evaluator_peak_sampled_rss")
    group={}
    contrasts={}
    for family,seeds in protocol["roots"].items():
        group[family]={}
        contrasts[family]={}
        for arm in pairs[family,seeds[0]]:
            group[family][arm]=aggregate([pairs[family,s][arm] for s in seeds],metrics)
            if arm=="TRANSFER_FULL":
                continue
            contrasts[family][arm]={k:stats([pairs[family,s]["TRANSFER_FULL"][k]-pairs[family,s][arm][k] for s in seeds])
                           for k in metrics if all(pairs[family,s][arm].get(k) is not None and pairs[family,s]["TRANSFER_FULL"].get(k) is not None for s in seeds)}
    lock(a.out/"TRANSFER_ABLATIONS.json",{"scope":"DEVELOPMENT_ONLY","fixed_target_data":True,
           "paired_root_effect_full_minus_other":contrasts,"fixed_state_mask_interventions":all_ablations})
    lock(a.out/"ANALYSIS.json",{"state":"DEVELOPMENT_ONLY / SCIENTIFIC_HOLD","verified_cases":n,
           "independent_roots":sum(map(len,protocol["roots"].values())),"conditions":group,
           "w2_structure_audit":[w2_structure(s,protocol["budget"]) for s in protocol["roots"]["W2"]],
           "same_history_verified":True,"independent_confirmation":0})


if __name__=="__main__":
    main()
