"""Preserve each panel before aggregating the preregistered scientific gates."""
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
from wdg_c12.learner import POLICIES,LAGS
from wdg_c12.world import FAMILIES,ROOTS,spec

E=Path(__file__).resolve().parent/"evidence"
RUNTIME=Path.home()/".local/state"


def read(p):
    return json.loads(p.read_bytes())


def write(p,b):
    with p.open("xb") as f:
        f.write(b)


def archive(p,b):
    write(p,gzip.compress(b,mtime=0))


def state(path,receipt):
    b=path.read_bytes()
    check(len(b)==receipt["bytes"] and sha256(b).hexdigest()==receipt["sha256"],"snapshot bytes")
    return b


def avg(values):
    v=list(values)
    return mean(v) if v else None


def preserve(family,retries):
    dir=E/f"{family}_states"
    dir.mkdir()
    roles={}
    meta={}
    tracks={}
    failures={}
    for side in ("primary","replay"):
        rows=[]
        tags=[]
        recovered=[]
        for idx,root in enumerate(ROOTS):
            if spec(root,idx).family!=family:
                continue
            flow=RUNTIME/f"wdg-c12-{family}-{side}-v1"/str(root)
            x=read(flow/"result.json")
            check(x["root"]==root,"registered root")
            for retry in retries:
                alt=RUNTIME/f"wdg-c12-{family}-{side}-{retry}"/str(root)
                if x["status"]=="COMPLETED" or not (alt/"result.json").exists():
                    continue
                recovered.append(x)
                for f in ("journal.sqlite","checkpoint.json","state.json"):
                    if (flow/f).is_file():
                        archive(dir/f"failed_{side}_{root}_{retry}_{f}.gz",(flow/f).read_bytes())
                flow=alt
                x=read(flow/"result.json")
            rows.append(x)
            if x["status"]!="COMPLETED":
                tags.append(None)
                for f in ("journal.sqlite","checkpoint.json","state.json"):
                    if (flow/f).is_file():
                        archive(dir/f"failed_unrecovered_{side}_{root}_{f}.gz",(flow/f).read_bytes())
                continue
            check(x["bad_receipt_rejected"] and all(x["boundary"][q] for q in ("no_world","no_network","private_input_rejected")),
                  "isolation provenance")
            raw=state(flow/"state.json",x["state"])
            a=json.loads(raw)
            check(len(a["warm"])==36 and a["rounds"]==6 and all(len(v)==24 for v in a["data"].values()),"history budget")
            check(set(a["data"])==set(POLICIES) and len(a["update_trace"])==15,"history order")
            archive(dir/f"{side}_{root}.json.gz",raw)
            if x["restore"]:
                r=x["restore"]
                check(all(r[k] for k in ("corrupt_hash_rejected","rng_and_proposals_equal",
                           "terminal_predictions_actions_equal","next_state_equal")),"restore")
                before=state(flow/"checkpoint.json",r["receipt"])
                ck=json.loads(before)
                check(ck["rounds"]==3 and all(len(v)==12 for v in ck["data"].values()),"checkpoint position")
                archive(dir/f"{side}_{root}_checkpoint.json.gz",before)
            j=normalize_journal(x["journal"])
            check(len(j)==58,"missing evaluation locks")
            tags.append(digest([{k:v for k,v in x.items() if k not in ("resources","journal","boundary")},j]))
        good=[r for r in rows if r["status"]=="COMPLETED"]
        archive(E/f"{family}_{side}.json.gz",encode(rows))
        roles[side]=good
        tracks[side]=tags
        failures[side]=recovered
        meta[side]={"learner_cpu":sum(r["resources"]["cpu"] for r in good),
                    "evaluator_cpu":sum(r["resources"]["evaluator_cpu"] for r in good),
                    "rss_peak_kib":max((r["resources"]["rss"] for r in good),default=0),
                    "state_total_bytes":sum(r["state"]["bytes"] for r in good)}
    parity=sum(a is not None and a==b for a,b in zip(tracks["primary"],tracks["replay"],strict=True))
    receipt={"family":family,"registered":len(tracks["primary"]),"valid_primary":len(roles["primary"]),
             "parity":parity,"parity_hashes":tracks,"resources":meta,"recovered_failures":failures}
    write(E/f"{family}_receipt.json",encode(receipt)+b"\n")
    print(family,receipt["valid_primary"],parity)


def performance(rows):
    return {p:{"exchange_common_brier":avg(avg(q["brier"]["common"] for q in r["exchange"][p]) for r in rows),
               "exchange_temporal_brier":avg(avg(q["brier"]["p"] for q in r["exchange"][p]) for r in rows),
               "deployment_cost":avg(avg(q["cost"] for q in r["deployment"][p]) for r in rows),
               "acquisition_probe_roles":dict(Counter(r["design"]["roles"][a] for r in rows for b in r["history"]
                                                        for a in b["choices"][p])),
               "deployment_probe_roles":dict(Counter(q["role"] for r in rows for q in r["deployment"][p]))}
            for p in POLICIES}


def lag_analysis(rows):
    values={}
    minimum={}
    for role in range(4):
        data=[q for r in rows for q in r["exchange"]["greedy_info"] if q["role"]==role]
        values[role]={k:avg(q["lags"][str(k)] for q in data) for k in LAGS}
        thresh=min(.20,values[role][11]+.015)
        minimum[role]=next((k for k in LAGS if values[role][k]<=thresh),None)
    return values,minimum


def evidence_formation(rows):
    # These learned time weights are captured before revealing each heldout outcome.
    stored=[]
    for r in rows:
        seen={}
        for f,out in normalize_journal(r["journal"]):
            d=f["predictions"]
            if d["operation"]!="sealed_terminal_exchange":
                continue
            z=d["inputs"]
            for row,pred in zip(z["sequences"]["greedy_info"],z["forecast"]["greedy_info"],strict=True):
                a=row["probe"]
                fit=pred["state_weights"]
                prev=seen.setdefault(a,fit)
                check(prev==fit,"evaluation changed a trained weight")
        check(len(seen)==4,"omitted action")
        for a,weights in seen.items():
            slot=r["design"]["roles"][a]
            sensor_abs=np.abs(np.asarray(weights[1:]).reshape(11,2)).sum(axis=1)
            prev_peak=int(sensor_abs[6:].argmax())
            phys=r["witness"]["actions"][str(a)]["visible_response_ticks"]
            stored.append({"root":r["root"],"family":r["design"]["family"],"probe":a,"role":slot,
                           "fit_state_sha":digest(weights),"peak_index_post_probe":prev_peak,
                           "physical_witness_ticks":phys,"peak_aligned":prev_peak in phys})
    return stored


def summary():
    meta={f:read(E/f"{f}_receipt.json") for f in FAMILIES}
    rs={f:json.loads(gzip.decompress((E/f"{f}_primary.json.gz").read_bytes())) for f in FAMILIES}
    if any(x["parity"]!=x["registered"] for x in meta.values()):
        x={"status":"INCONCLUSIVE","panel_receipts":meta}
        write(E/"summary.json",encode(x)+b"\n")
        return
    yes=rs["echo"]+rs["accumulating"]
    nots=rs["null"]
    all_rows={p:performance(r) for p,r in rs.items()}
    pos,negative=performance(yes),performance(nots)
    paired={c:sum(len(r["witness"]["suffix_options"])>=2 for r in vals) for c,vals in rs.items()}
    null_blind=sum(r["witness"]["distinguishing_probes"]==0 for r in nots)
    physical=sum(paired[k] for k in ("echo","accumulating"))>=20 and null_blind==8
    lags,first=lag_analysis(yes)
    lag_ok=first[0] is not None and first[1] is not None and first[0]>first[1] and first[1]<=2
    chooser="greedy_info"
    opponents=("random","variance_ucb","reward_ucb")
    rivals={p:{m:pos[p][m]-pos[chooser][m] for m in ("exchange_common_brier","deployment_cost")} for p in opponents}
    evidence=all(v["exchange_common_brier"]>=.015 for v in rivals.values())
    action=all(v["deployment_cost"]>=.025 for v in rivals.values())
    null_safe=negative[chooser]["deployment_cost"]-negative["random"]["deployment_cost"]<=.05
    sample=[q for r in yes for q in r["exchange"][chooser]]
    non_equiv=sum(any(q["non_equivalent"] for q in r["exchange"][chooser]) for r in yes)
    caus={k:avg(q["brier"][k]-q["brier"]["p"] for q in sample) for k in ("content_replaced","blocked","restored")}
    use=non_equiv>=16 and caus["content_replaced"]>=.02 and caus["blocked"]>=.02 and caus["restored"]==0
    fit=evidence_formation(yes+nots)
    x={"roots":32,"positive_roots":24,"replayed":sum(v["parity"] for v in meta.values()),"physical":physical,
       "physical_multiple_suffix_roots":paired,"null_blind_roots":null_blind,
       "physical_witness_examples":{f:rs[f][0]["witness"]["actions"] for f in FAMILIES},
       "lag_brier_by_role":lags,"minimum_sufficient_candidate_lag":first,"lag_supported":lag_ok,
       "greedy_info_joint_status":"SUPPORTED_DEV" if evidence and action and null_safe else "FALSIFIED_DEV",
       "greedy_info_evidence_gate":evidence,"greedy_info_deploy_gate":action,"null_cost_gate":null_safe,
       "paired_effects":rivals,"positive":pos,"negative":negative,"families":all_rows,
       "temporal_state_effect":{"status":"SUPPORTED_DEV" if use else "FALSIFIED_DEV","non_equivalent_roots":non_equiv,
                                 "brier_excess":caus,"learned_time_weight_diagnostics":fit},
       "cost_by_family":{k:x["resources"] for k,x in meta.items()},
       "total_closed_loop_actions_per_policy_root":1392,"paid_observations_per_policy_root":1276,
       "common_start_rollouts_once":36,"explicit_wait_steps_per_episode":10,
       "params_per_action_state":23,"params_per_action_receiver":105,
       "gate_restored_roots":sum(r["restore"] is not None for r in yes+nots)}
    write(E/"summary.json",encode(x)+b"\n")
    print(json.dumps({k:v for k,v in x.items() if k not in ("families","physical_witness_examples","temporal_state_effect")},indent=2))
    print("state effect",use,non_equiv,caus)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=(*FAMILIES,"summary"))
    p.add_argument("retries",nargs="*")
    a=p.parse_args()
    if a.panel=="summary":
        summary()
    else:
        preserve(a.panel,a.retries)
