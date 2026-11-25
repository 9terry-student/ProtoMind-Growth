"""Check sealed rolls and state receipts, then summarize the frozen comparisons."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c3.analyze import normalize_journal
from wdg_c11.learner import ARMS
from wdg_c11.world import FAMILIES,ROOTS,KINDS

E=Path(__file__).resolve().parent/"evidence"
STATE=Path.home()/".local/state"


def load(p):
    return json.loads(p.read_bytes())


def write(p,b):
    with p.open("xb") as f:
        f.write(b)


def compress(p,b):
    write(p,gzip.compress(b,mtime=0))


def read_snapshot(path,expected):
    raw=path.read_bytes()
    check(len(raw)==expected["bytes"] and sha256(raw).hexdigest()==expected["sha256"],"state bytes")
    return raw


def preserve(family,retries):
    files=E/(family+"_states")
    files.mkdir()
    rows,signals,failures,cost={},{},{},{}
    for side in ("primary","replay"):
        rows[side]=[]
        signals[side]=[]
        failures[side]=[]
        for idx,root in enumerate(ROOTS):
            if FAMILIES[idx%2]!=family:
                continue
            path=STATE/f"wdg-c11-{family}-{side}-v1"/str(root)
            r=load(path/"result.json")
            check(r["root"]==root,"root identity")
            for retry in retries:
                alt=STATE/f"wdg-c11-{family}-{side}-{retry}"/str(root)
                if r["status"]=="COMPLETED" or not (alt/"result.json").exists():
                    continue
                failures[side].append(r)
                for n in ("journal.sqlite","C_checkpoint.json","state.json"):
                    p=path/n
                    if p.exists():
                        compress(files/f"failed_{side}_{root}_{retry}_{n}.gz",p.read_bytes())
                path=alt
                r=load(path/"result.json")
            rows[side].append(r)
            if r["status"]!="COMPLETED":
                signals[side].append(None)
                continue
            check(r["boundary"]["no_world"] and r["boundary"]["secrets_rejected"] and r["bad_receipt_rejected"],"isolation")
            raw=read_snapshot(path/"state.json",r["state"])
            state=json.loads(raw)
            check(state["revision"]==len(state["history"])==len(r["edges"])==4,"state revision")
            for i,node in enumerate(state["bank"]):
                check(node["node_sha"]==digest({k:v for k,v in node.items() if k!="node_sha"})
                      and all(p<i for p in node["parents"]),"genealogy")
                check(r["edges"][i]["trace"]["current"]==node,"substituted result")
            compress(files/f"{side}_{root}.json.gz",raw)
            if r["restore"]:
                obj=r["restore"]
                check(all(obj[k] for k in ("bad_hash_rejected","same_next_state_rng","predictions_actions_equal",
                                           "same_update_and_candidate_order")),"restore receipt")
                raw=read_snapshot(path/"C_checkpoint.json",obj["checkpoint"])
                check(json.loads(raw)["revision"]==3,"mid-study state")
                compress(files/f"{side}_{root}_checkpoint.json.gz",raw)
            signature=[{k:v for k,v in r.items() if k not in ("journal","cost","edges","boundary")},
                       [{k:v for k,v in e.items() if k!="evaluator_wait_cpu"} for e in r["edges"]],
                       normalize_journal(r["journal"])]
            signals[side].append(digest(signature))
        good=[r for r in rows[side] if r["status"]=="COMPLETED"]
        telemetry={"learner_cpu":sum(r["cost"]["cpu"] for r in good),
                   "evaluator_cpu":sum(r["cost"]["evaluator_cpu"] for r in good),
                   "state_bytes":sum(r["state"]["bytes"] for r in good),
                   "max_rss_kib":max((r["cost"]["rss"] for r in good),default=0)}
        cost[side]=telemetry
        compress(E/f"{family}_{side}.json.gz",encode(rows[side]))
    same=sum(p is not None and p==q for p,q in zip(signals["primary"],signals["replay"],strict=True))
    summary={"family":family,"registered":len(rows["primary"]),"valid":sum(r["status"]=="COMPLETED" for r in rows["primary"]),
             "parity":same,"parity_hashes":signals,"failures_preserved":failures,"cost":cost}
    write(E/f"{family}_receipt.json",encode(summary)+b"\n")
    print(family,summary["valid"],summary["parity"])


def raw_group(rows,phase=None):
    return [(r["root"],r["world"]["kind"],r["world"]["family"],e) for r in rows for e in r["edges"]
            if e["stage"]>=2 and (phase is None or e["stage"]==phase)]


def values(runs,metric="cost"):
    return {name:mean(t["metrics"][name][metric] for _,_,_,e in runs for t in e["closed_loop"])
            for name in ARMS}


def evaluate():
    receipts={family:load(E/f"{family}_receipt.json") for family in FAMILIES}
    rows=[row for family in FAMILIES for row in json.loads(gzip.decompress((E/f"{family}_primary.json.gz").read_bytes()))
          if row["status"]=="COMPLETED"]
    if any(r["parity"]!=r["registered"] for r in receipts.values()):
        write(E/"summary.json",encode({"status":"INCONCLUSIVE","receipts":receipts})+b"\n")
        return
    stages=raw_group(rows)
    positive=[a for a in stages if a[1] in ("shared","revision")]
    scores=values(positive)
    all_cost={k:values([a for a in stages if a[1]==k]) for k in KINDS}
    family={f:values([a for a in positive if a[2]==f]) for f in FAMILIES}
    gates={"advantage_over_rff":scores["replay_rff"]-scores["bank"]>=.025,
           "advantage_over_mlp":scores["replay_mlp"]-scores["bank"]>=.025,
           "no_negative_family":all(v["bank"]<=min(v["replay_rff"],v["replay_mlp"]) for v in family.values()),
           "negative_safety":all(all_cost[k]["bank"]-all_cost[k]["fresh"]<=.03 for k in ("independent","null"))}
    changed=[(root,k,f,e) for root,k,f,e in positive if any(t["common_input_non_equivalent"] for t in e["closed_loop"])]
    changed_net=values(changed) if changed else None
    change_roots=len({a[0] for a in changed})
    content_gain=changed_net["content_replaced"]-changed_net["bank"] if changed_net else None
    d=[[r["root"],r["world"]["kind"],r["edges"][3],bool(r["edges"][2]["trace"]["current"]["parents"])]
        for r in rows if r["world"]["kind"] in ("shared","revision") and 2 in r["edges"][3]["trace"]["current"]["parents"]]
    built=[(root,k,"",e) for root,k,e,was_composed in d]
    building=values(built) if built else None
    building_gain=building["building_blocked"]-building["bank"] if building else None
    by_phase={i:values([a for a in positive if a[3]["stage"]==i]) for i in (2,3)}
    rng=np.random.default_rng(3011139)
    confidence={}
    roots=sorted({a[0] for a in positive})
    for alt in ("replay_rff","replay_mlp","fresh"):
        diffs=[]
        for r in roots:
            b=values([v for v in positive if v[0]==r])
            diffs.append(b[alt]-b["bank"])
        samples=np.asarray(diffs)[rng.integers(len(diffs),size=(4000,len(diffs)))].mean(1)
        confidence[alt]=np.quantile(samples,[.025,.975]).tolist()
    h={f:{k:sum(r["counterfactual_history_witness"]["outcome_gap"]>1e-9 for r in rows
               if r["world"]["family"]==f and r["world"]["kind"]==k) for k in KINDS} for f in FAMILIES}
    result={"status":"SUPPORTED_DEV" if all(gates.values()) else "FALSIFIED_DEV","roots":len(rows),
            "positive_roots":len(roots),"gates":gates,"scores":scores,"by_kind":all_cost,"by_family":family,
            "by_phase":by_phase,"local_oracle_regret":values(positive,"regret"),"holdout_mse":values(positive,"mse"),
            "paired_root_descriptive_intervals":confidence,
            "content":{"non_equivalent_roots":change_roots,"root_stage_cases":len(changed),
                       "replacement_cost_excess":content_gain,
                       "use_block_cost_excess":changed_net["use_blocked"]-changed_net["bank"] if changed_net else None,
                       "status":"SUPPORTED_DEV" if change_roots>=8 and content_gain>=.018 else "FALSIFIED_DEV"},
            "formation":{"C_used_by_D_roots":[r for r,_,_,_ in d],"composed_C_used_by_D_roots":[r for r,_,_,c in d if c],
                         "C_cut_cost_excess":building_gain,
                         "status":"SUPPORTED_DEV" if len(d)>=6 and building_gain>=.018 else "FALSIFIED_DEV"},
            "retention_probe_identity_roots":sum(r["retention"]["identical"] for r in rows),
            "history_witness_counts":h,"cost_by_family":{k:v["cost"] for k,v in receipts.items()},
            "candidate_counts":{label:sum(len(e["trace"][label]) for r in rows for e in r["edges"])
                                for label in ("compared","blocked_candidates")},
            "model_parameters_D":{k:sorted({r["edges"][3]["trace"]["model_parameters"][k] for r in rows}) for k in ("bank","rff","mlp")},
            "charged_common_learning_observations_per_root":384,"actual_evaluation_choices_per_arm_root":56,
            "isolated_restore_roots":sum(r["restore"] is not None for r in rows)}
    write(E/"summary.json",encode(result)+b"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=(*FAMILIES,"summary"))
    p.add_argument("retries",nargs="*")
    a=p.parse_args()
    if a.mode=="summary":
        evaluate()
    else:
        preserve(a.mode,a.retries)
