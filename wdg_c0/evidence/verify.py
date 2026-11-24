"""Verification and export only. Never modifies the original runs."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

from wdg01a.common import check, digest, encode
from wdg_multicore.isolation import verify_evaluator_receipt

ROOT = Path("wdg_c0")
REUSE,BLOCK,FRESH,SEPARATE,STRONG = ("SAME_CORE_REUSE","SAME_CORE_REUSE_BLOCKED",
    "FRESH_CORE","SEPARATE_MODELS","STRONG_GENERAL_LEARNER")


def read(path):
    return json.loads(path.read_bytes())


def verify(path, design):
    rows={}
    for track in design["tracks"]:
        for scenario in design["variants"]:
            name=f"{track}-{scenario}"
            directory=path/name
            row=read(directory/"result.json")
            key=(directory/"key").read_bytes()
            last="0"*64
            seals={}
            receipts={}
            for entry in row["journal"]:
                body={k:v for k,v in entry.items() if k not in ("seq","sha")}
                check(digest([entry["seq"],last,body])==entry["sha"],"journal hash chain")
                last=entry["sha"]
                p=entry["payload"]
                if entry["kind"]=="LOCK":
                    check(digest(p["lock"])==p["lock_sha256"],"preserved prediction")
                    seals[p["lock_sha256"]]=p["lock"]
                if entry["kind"]=="RESULT":
                    r=verify_evaluator_receipt(p["receipt"],key)
                    check(r["lock_sha256"] in seals and digest(r)==p["result_sha256"],"signed result")
                    lock=seals[r["lock_sha256"]]
                    check(lock["fixed_at"]<=r["evaluated_at"] and
                          lock["prediction"]["world_seal"]==r["world_seal"],"timing or world seal")
                    receipts[r["lock_sha256"]]=r
            for stage,items in row["results"].items():
                check(all(receipts[v["lock_sha256"]]==v for v in items.values()),"export integrity")
            check(not row["checkpoint"]["vault_marker_present"] and row["restore"]["corruption_rejected"],
                  "checkpoint boundary failure")
            rows[name]=row
    return rows


def scientific(rows):
    output={}
    for name,row in rows.items():
        metrics={}
        for stage,items in row["results"].items():
            metrics[stage]={arm:{k:v for k,v in data.items() if k not in ("lock_sha256","attempt","evaluated_at")}
                            for arm,data in items.items()}
        states={arm:r["state"] for arm,r in row["roles"].items()}
        locks=[item["payload"]["lock"]["prediction"] for item in row["journal"] if item["kind"]=="LOCK"]
        output[name]={"data":row["data"],"metrics":metrics,"states":states,"predictions":locks,
                      "slots":row["checkpoint"]["slots"]}
    return output


def summaries(rows,design):
    findings={}
    for name,row in rows.items():
        def metrics(result):
            if row["track"]=="p18":
                spec = result["metrics"].get("shared",result["metrics"].get("neural"))
                return {"mse":spec["mse"],"goal_success":spec["outcome"]["reachable_success_rate"],
                        "goals":spec["outcome"]["success"],"regret":spec["outcome"]["mean_regret"]}
            return {"mse":result["mse"],"goal_success":result["goal_success_rate"],
                    "goals":[item["success"] for item in result["goals"]],
                    "native_plan_first_action_matches":[item["first_equals_native"] for item in result["goals"]],
                    "mean_goal_error":sum(item["error"] for item in result["goals"])/len(result["goals"])}
        metrics_sets={stage:{arm:metrics(values) for arm,values in rec.items()}
                      for stage,rec in row["results"].items()}
        pre=metrics_sets["B_pre"]
        scope=design["falsifier"]
        objective="mse" if row["track"]=="p18" else "goal_success"
        sign=-1 if objective=="mse" else 1
        comparisons={arm:sign*(pre[REUSE][objective]-pre[arm][objective]) for arm in (FRESH,BLOCK,STRONG)}
        minimum=scope["p18_min_mse_gain_over_block_and_fresh" if objective=="mse"
                      else "tb_min_goal_gain_over_block_and_fresh"]
        forgetting=metrics_sets["A_after"][REUSE]["mse"]-metrics_sets["A_before"][REUSE]["mse"]
        retention_cut=scope["p18_max_a_loss_increase" if objective=="mse" else "tb_max_a_loss_increase"]
        base=pre[BLOCK]["goals"]
        treatment=pre[REUSE]["goals"]
        harmed=sum(x and not y for x,y in zip(base,treatment))
        helped=sum(y and not x for x,y in zip(base,treatment))
        decision=all(comparisons[arm]>=minimum-1e-12 for arm in (BLOCK,FRESH))
        findings[name]={"metrics":metrics_sets,"delta_primary_vs_arm":comparisons,
                        "pre_b_primary":objective,"gain_gate":decision,
                        "a_loss_change":forgetting,"a_retention_gate":forgetting<=retention_cut,
                        "paired_pre_b_goals_harmed_vs_block":harmed,"paired_pre_b_goals_helped_vs_block":helped,
                        "a_relation_slots":row["checkpoint"]["slots"],
                        "after_b_relation_slots":row["roles"][REUSE]["new_relations"],
                        "restore":row["restore"],"resource":row["resource"],
                        "episode_counts":{d:len(data) for d,data in row["data"].items()},
                        "training_actions":{d:sum(len(x.get("rows",x.get("actions",[None]))) for x in data)
                                            for d,data in row["data"].items()}}
    return findings


def main():
    p=argparse.ArgumentParser()
    p.add_argument("primary",type=Path)
    p.add_argument("replay",type=Path)
    p.add_argument("prior",type=Path)
    args=p.parse_args()
    d=read(ROOT/"design.json")
    a,b=(verify(path,d) for path in (args.primary,args.replay))
    check(scientific(a)==scientific(b),"primary/replay scientific disagreement")
    evidence=ROOT/"evidence"
    records={"primary_raw":a,"replay_raw":b}
    prior={}
    for path in args.prior.glob("*-*"):
        found=next((p for p in (path/"result.json",path/"failure.json") if p.is_file()),None)
        if found:
            prior[path.name]=read(found)
    records["v1_preserved"]=prior
    for label,data in records.items():
        with (evidence/(label+".json.gz")).open("xb") as f:
            f.write(gzip.compress(encode(data),mtime=0))
    summary={"replay_match":True,"primary":read(args.primary/"execution.json"),
             "replay":read(args.replay/"execution.json"),"conditions":summaries(a,d)}
    with (evidence/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")
    print(json.dumps({k:{"delta":v["delta_primary_vs_arm"],"retention":v["a_loss_change"],
                         "slots":v["a_relation_slots"],"harm":v["paired_pre_b_goals_harmed_vs_block"],
                         "help":v["paired_pre_b_goals_helped_vs_block"],
                         "restore":v["restore"]} for k,v in summary["conditions"].items()},indent=2))


if __name__=="__main__":
    main()
