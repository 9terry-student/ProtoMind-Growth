"""Keep the complete root denominator and bind every claim to sealed raw evidence."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c3.analyze import normalize_journal
from wdg_c9.run import HERE,read

ROOT=Path.home()/".local/state"
DST=HERE/"evidence"
ARMS=("adaptive","fixed_selector","reuse","repair","fresh","full_replay","content_ablation","reuse_blocked")


def avg(data):
    return float(np.mean(data))


def write_json(path,data):
    with path.open("xb") as f:
        f.write(encode(data)+b"\n")


def compress(path,blob):
    with path.open("xb") as f:
        f.write(gzip.compress(blob,compresslevel=7,mtime=0))


def checked_blob(src,d,folder,name):
    blob=src.read_bytes()
    check(len(blob)==d["bytes"] and sha256(blob).hexdigest()==d["sha256"],"snapshot wire mismatch")
    compress(folder/name,blob)
    return blob


def known_journal(row):
    return normalize_journal(row["journal"])


def f4_signature(row):
    return digest({"origin":row["origin"],"stages":row["stages"],"state":row["state"],
        "restore":row["restore"],"journal":known_journal(row)})


def f4():
    plan=read(HERE/"design.json")
    folders=DST/"f4_states"
    folders.mkdir()
    correction=plan["restore_root"]
    rows={}
    failures={}
    signatures={}
    for role in ("primary","replay"):
        reports=[]
        signatures[role]=[]
        for spec in plan["roots"]:
            root=spec["root"]
            p=ROOT/f"wdg-c9-{role}-v1"/str(root)
            load=read(p/"result.json")
            if root==correction:
                failures[role]=load
                checked_blob(p/"phase4_before_feedback.json",
                             {"bytes":(p/"phase4_before_feedback.json").stat().st_size,
                              "sha256":sha256((p/"phase4_before_feedback.json").read_bytes()).hexdigest()},
                             folders,f"failed_{role}_{root}_phase4.json.gz")
                compress(folders/f"failed_{role}_{root}_journal.sqlite.gz",(p/"journal.sqlite").read_bytes())
                p=ROOT/f"wdg-c9-{role}-recovery"/str(root)
                load=read(p/"result.json")
            reports.append(load)
            if load["status"]!="COMPLETED":
                signatures[role].append(None)
                continue
            state=json.loads(checked_blob(p/"state.json",load["state"],folders,f"{role}_{root}.json.gz"))
            check(len(state["history"])==312 and len(state["bank"])==7 and len(state["meta"])==18,"state lineage")
            check(state["bank"][0]==load["origin"],"original replaced")
            for version in state["bank"]:
                check(digest({k:v for k,v in version.items() if k!="content_sha"})==version["content_sha"],"modified old content")
            for e in load["stages"]:
                d=e["decision"]
                check(d["old_content_sha"]==state["bank"][d["old_version"]]["content_sha"],"invalid ancestor")
            if root==correction:
                r=load["restore"]
                check(all(r[k] for k in ("full_state_exact","bad_hash_rejected","same_action_and_forecast","next_update_exact")),"restore failed")
                checked_blob(p/"phase4_before_feedback.json",r["checkpoint"],folders,f"{role}_{root}_phase4.json.gz")
            seal=known_journal(load)
            check(len(seal)==25 and len(load["stages"])==6,"sealed counts")
            xs=[e[0]["predictions"]["observations"] for e in seal]
            hashed=[digest(x) for block in xs for x in block]
            check(len(set(hashed))==len(hashed),"feedback exposed previous targets")
            signatures[role].append(f4_signature(load))
        rows[role]=reports
        compress(DST/f"f4_{role}.json.gz",encode(reports))
    ok=[r for r in rows["primary"] if r["status"]=="COMPLETED"]
    n=len(plan["roots"])
    match=sum(a is not None and a==b for a,b in zip(signatures["primary"],signatures["replay"],strict=True))
    metrics={arm:avg([e["score"][arm]["regret"] for r in ok for e in r["stages"]]) for arm in ARMS}
    by_phase={i:{arm:avg([r["stages"][i-1]["score"][arm]["regret"] for r in ok]) for arm in ARMS} for i in range(1,7)}
    by_case={k:{arm:avg([e["score"][arm]["regret"] for r in ok if r["kind"]==k for e in r["stages"]])
                 for arm in ARMS} for k in sorted(set(r["kind"] for r in ok))}
    diffs={a:metrics[a]-metrics["adaptive"] for a in ARMS if a!="adaptive"}
    rng=np.random.default_rng(192231)
    raw=np.array([[avg([e["score"][a]["regret"]-e["score"]["adaptive"]["regret"] for e in r["stages"]])
                   for a in diffs] for r in ok])
    bands=np.quantile(raw[rng.integers(len(ok),size=(10000,len(ok)))].mean(axis=1),(0.025,0.975),axis=0)
    ci={a:[float(v[0]),float(v[1])] for a,v in zip(diffs,bands.T,strict=True)}
    swing=avg([by_phase[i]["fixed_selector"]-by_phase[i]["adaptive"] for i in (5,6)])-avg(
        [by_phase[i]["fixed_selector"]-by_phase[i]["adaptive"] for i in (1,2)])
    gates={"always_reuse_gain":diffs["reuse"]>=.015,"always_fresh_gain":diffs["fresh"]>=.015,
        "fixed_selector_gain":diffs["fixed_selector"]>=.005,"replay_noninferiority":-diffs["full_replay"]<=.025,
        "late_improvement":swing>=.004}
    reused={}
    for r in ok:
        recall=[e for e in r["stages"] if e["phase"] in (4,6) and e["decision"]["adaptive"]=="reuse" and e["decision"]["old_version"]==0]
        if recall:
            reused[r["root"]]=[{"phase":e["phase"],"benefit":e["score"]["fresh"]["regret"]-e["score"]["adaptive"]["regret"],
                "old_sha":e["decision"]["old_content_sha"],"content_ablation_cost":e["score"]["content_ablation"]["regret"]-e["score"]["adaptive"]["regret"]}
                for e in recall]
    hits=[j for j,e in reused.items() if avg([s["benefit"] for s in e])>=.025]
    choices=Counter(e["decision"]["adaptive"] for r in ok for e in r["stages"])
    costs={}
    for role,reports in rows.items():
        sc=[r for r in reports if r["status"]=="COMPLETED"]
        costs[role]={"training_cpu_total":sum(r["cost"]["cpu"] for r in sc),
               "evaluator_cpu_total":sum(r["cost"]["evaluator_cpu"] for r in sc),
               "wall_total":sum(r["cost"]["wall"] for r in sc),"max_learner_rss_kib":max(r["cost"]["rss"] for r in sc),
               "state_bytes":sum(r["state"]["bytes"] for r in sc),"max_state_bytes":max(r["state"]["bytes"] for r in sc),
               "components":{k:sum(r["cost"]["components"][k] for r in sc) for k in sc[0]["cost"]["components"]}}
    return {"status":("SUPPORTED_DEV" if all(gates.values()) else "FALSIFIED_DEV") if len(ok)==match==n else "INCONCLUSIVE",
        "root_count":n,"valid_roots":len(ok),"parity":match,"signatures":signatures,"gates":gates,"means":metrics,
        "mean_cumulative":{k:v*6 for k,v in metrics.items()},"by_stage":by_phase,"by_condition":by_case,"improvement_vs":diffs,
        "paired_root_bootstrap_95_descriptive":ci,"late_minus_early":swing,"mode_counts":dict(choices),
        "original_archive_direct_reuse":reused,"reactivation_effect_roots":hits,"reactivation_gate":len(hits)/n>=1/3,
        "technical_failures_preserved":failures,"cost":costs,
        "per_policy_observations":312,"per_policy_outcome_rows_including_unseen_eval":600,
        "per_policy_paid_actions_including_sealed_test":912,"test_feedback_to_learner":0}


def native(track,version):
    from wdg_c9.native import ROOTS
    rows,signatures={},{}
    failures={}
    folder=DST/(track+"_states")
    folder.mkdir()
    for role in ("primary","replay"):
        reports=[]
        signatures[role]=[]
        baseline=ROOT/f"wdg-c9-{track}-{role}-v1"
        retries=[ROOT/f"wdg-c9-{track}-{role}-{name}" for name in version.split(",")]
        for root in ROOTS[track]:
            src=baseline/str(root)
            row=read(src/"result.json")
            for attempt,candidate in enumerate(retries,1):
                retry=candidate/str(root)
                if row["status"]=="COMPLETED" or not (retry/"result.json").exists():
                    continue
                failures.setdefault(role,[]).append(row|{"attempt":attempt})
                for filename in ("journal.sqlite","state.bin"):
                    if (src/filename).exists():
                        compress(folder/f"failed_{role}_{root}_{attempt}_{filename}.gz",(src/filename).read_bytes())
                src=retry
                row=read(src/"result.json")
            reports.append(row)
            if row["status"]!="COMPLETED":
                signatures[role].append(None)
                continue
            checked_blob(src/"state.bin",row["state"],folder,f"{role}_{root}.bin.gz")
            restore=row["restore"]
            signatures[role].append(digest([row["science"],row["state"]["semantic"],known_journal(row),
                {k:v for k,v in restore.items() if k not in {"cpu","rss"}} if restore else None]))
        rows[role]=reports
        compress(DST/f"{track}_{role}.json.gz",encode(reports))
    match=sum(a is not None and a==b for a,b in zip(signatures["primary"],signatures["replay"],strict=True))
    done=[r for r in rows["primary"] if r["status"]=="COMPLETED"]
    good=[r["science"] for r in done if r["index"]<4]
    other=[r["science"] for r in done if r["index"]>=4]
    summary={"valid_roots":len(done),"total_roots":len(ROOTS[track]),"parity":match,"failed_before_recovery":failures,
        "cost":{role:{"training_cpu":sum(r["runtime"]["cpu"] for r in reports if r["status"]=="COMPLETED"),
            "evaluation_cpu":sum(r["runtime"]["evaluator_cpu"] for r in reports if r["status"]=="COMPLETED"),
            "rss":max((r["runtime"]["rss"] for r in reports if r["status"]=="COMPLETED"),default=0),
            "bytes":sum(r["state"]["bytes"] for r in reports if r["status"]=="COMPLETED")} for role,reports in rows.items()}}
    if not good or not other:
        return summary|{"status":"INCONCLUSIVE"}
    if track=="h012":
        def metrics(group,scope):
            return {arm:{m:avg([r["scores"][scope][arm][m] for r in group]) for m in ("regret","mse","success")}
                    for arm in ("full","blocked","random","origin")}
        subsets={n:{s:metrics(g,s) for s in ("old","new")} for n,g in (("changed",good),("stable",other))}
        new=subsets["changed"]["new"]
        old=subsets["changed"]["old"]
        tests={"beats_random":new["random"]["regret"]-new["full"]["regret"]>=.025,
               "beats_blocked":new["blocked"]["regret"]-new["full"]["regret"]>=.025,
               "old_retained":old["full"]["mse"]-old["origin"]["mse"]<=.025}
        summary.update(scores=subsets,criteria=tests,changed_query_sets=sum(r["science"]["overlap_with_full"]["blocked"]!=12 for r in done),
            routes={k:Counter(r["science"]["updates"][k]["event"] for r in done) for k in ("full","blocked","random")})
    else:
        arms=("composition","singles","content_substitution","raw")
        def means(group,phase_list,scope):
            return {k:avg([r["stages"][phase]["score"][scope][k] for r in group for phase in phase_list]) for k in arms}
        shared=means(good,[0,1],"seen_combination")
        novel=means(good,[2],"novel_combination")
        null=means(other,[0,1,2],"seen_combination")
        tests={a+"_gain":shared[a]-shared["composition"]>=.025 for a in arms if a!="composition"}
        tests.update(novel_noninferiority=novel["composition"]-novel["raw"]<=.025,
                     no_common_noninferiority=null["composition"]-null["raw"]<=.025)
        summary.update(shared=shared,novel=novel,no_common=null,criteria=tests,
            source_acceptance=sum(v["approved"] for r in done for v in r["science"]["source_learning"]))
    return summary|{"status":("SUPPORTED_DEV" if all(tests.values()) else "FALSIFIED_DEV")
                      if match==summary["total_roots"] else "INCONCLUSIVE"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("f4","h012","q017"))
    p.add_argument("--version",default="fixed")
    a=p.parse_args()
    result=(f4() if a.panel=="f4" else native(a.panel,a.version))
    write_json(DST/f"{a.panel}_summary.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"original_archive_direct_reuse","signatures"}},indent=2))

if __name__=="__main__":
    main()
