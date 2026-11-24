"""Read-only journal custody, deterministic comparison, and per-root reporting."""
import argparse
import gzip
import json
from pathlib import Path

from wdg01a.common import check, digest, encode
from wdg_multicore.isolation import verify_evaluator_receipt

OUT=Path("wdg_c1/evidence")


def read(path):
    return json.loads(path.read_bytes())


def verify(folder):
    rows,failed={},{}
    for d in sorted(folder.iterdir()):
        if not d.is_dir():
            continue
        if (d/"failure.json").is_file():
            failed[d.name]=read(d/"failure.json")
            continue
        row=read(d/"result.json")
        key=(d/"key").read_bytes()
        previous="0"*64
        locks,starts,results={},set(),set()
        for e in row["journal"]:
            b={k:v for k,v in e.items() if k not in ("seq","sha")}
            check(digest([e["seq"],previous,b])==e["sha"],"broken journal")
            previous=e["sha"]
            p=e["payload"]
            if e["kind"]=="LOCK":
                check(digest(p["lock"])==p["lock_sha256"],"changed sealed prediction")
                locks[p["lock_sha256"]]=p["lock"]
            elif e["kind"]=="STARTED":
                check(p["lock_sha256"] in locks,"release before lock")
                starts.add((p["lock_sha256"],p["attempt"]))
            elif e["kind"]=="RESULT":
                r=verify_evaluator_receipt(p["receipt"],key)
                h,attempt=r["lock_sha256"],r["attempt"]
                contract=locks[h]["prediction"]
                check((h,attempt) in starts and r["world_seal"]==contract["world_seal"] and
                      r["evaluator_sha256"]==contract["evaluator_sha256"] and
                      r["evaluated_at"]>=locks[h]["fixed_at"] and digest(r)==p["result_sha256"],"receipt mismatch")
                results.add(digest(r))
        exported=[*row["before"].values(),*(v for pair in row["post"].values() for v in pair.values())]
        check({digest(r) for r in exported}==results,"raw receipt omissions")
        check(len([p for p in locks.values() if p["prediction"]["phase"]=="pre"])==
              len(row["public"])-1,"missing B precommit")
        rows[d.name]=row
    return rows,failed


def science(rows):
    def metrics(x):
        return x["metrics"]
    return {name:{"train":r["training"],"public":r["public"],"physics":r["private_audit"],
                  "state":r["a_checkpoint"]["checkpoint"]["state"],"direct":r["direct_forecast"],
                  "tests":r["tests"],"before":{x:metrics(v) for x,v in r["before"].items()},
                  "post":{x:{s:metrics(v) for s,v in p.items()} for x,p in r["post"].items()},
                  "locked":[e["payload"]["lock"]["prediction"] for e in r["journal"] if e["kind"]=="LOCK"],
                  "final": {k:({a:v["state"] for a,v in x.items()} if r["track"]=="p18" else x["state"])
                            for k,x in r["updates"].items()}}
            for name,r in rows.items()}


def p18_summary(r,d):
    def arm(group,key):
        models=group["metrics"][key]
        m=models.get("shared",models.get("neural"))
        return {k:m[k] for k in ("mse","action_rank_accuracy","oracle_plan_agreement",
                                "goal_model_rank_agreement","goal_success","regret")}
    old=arm(r["before"]["A"],"native")
    before={view:{a:arm(metrics,a) for a in metrics["metrics"]}
            for view,metrics in r["before"].items() if view!="A"}
    after={}
    for view,x in r["post"].items():
        a={k:arm(x["A"],k) for k in x["A"]["metrics"]}
        b={k:arm(x["B"],k) for k in x["B"]["metrics"]}
        after[view]={"A":a,"B":b,"a_mse_change":{k:e["mse"]-old["mse"] for k,e in a.items()}}
    a,b=after["native"]["A"],after["native"]["B"]
    margin=d["p18_filters"]
    gates={}
    for method in ("native","reverse","reset_adam","balanced_replay","b_only"):
        gates[method]=[a[method]["mse"]-old["mse"]<=margin["a_allowed_increase"],
                       b["fresh"]["mse"]-b[method]["mse"]>=margin["b_min_gap_vs_fresh"],
                       b[method]["goal_success"]>=b["fresh"]["goal_success"]]
    return {"A_before":old,"B_pre":before,"post":after,"joint_gates":gates,
            "a_mse_local_rescue":{k:a["native"]["mse"]-a["restore:"+k]["mse"] for k in ("encoder","head","both")}}


def tb_summary(r):
    cut=r["a_checkpoint"]["checkpoint"]
    before={k:v["metrics"] for k,v in r["before"].items() if k!="A"}
    native=before["native"]
    required=native["native"]["goals"].get("relation_required")
    slot=required.get("required_slot") if required else None
    available=slot in cut["slots"]
    hit=bool(required and available and required["success"] and
             not native[f"mask:slot:{slot}"]["goals"]["relation_required"]["success"])
    factors={}
    for name,group in before.items():
        first=group["native"]
        factors[name]={}
        prototype=before["native"]["native"]
        for label,g in first["goals"].items():
            other=prototype["goals"][label]
            factors[name][label]={"first_action_changed":g["physical_first"]!=other["physical_first"],
                                  "top5_intersection":len({tuple(x) for x in g["top5_physical"]}&
                                                          {tuple(x) for x in other["top5_physical"]}),
                                  "native_to_view_success_loss":other["success"] and not g["success"],
                                  "retained_vs_fresh_success_loss":group["fresh"]["goals"][label]["success"] and not g["success"]}
    def condensed(x):
        return {a:{"mse":o["mse"],"goals":{l:{k:g[k] for k in ("success","error","physical_first",
                    "slot_indices","physical_slot_indices")} for l,g in o["goals"].items()}} for a,o in x.items()}
    return {"learned_slots":cut["slots"],"required_goal":required,"required_slot_learned":available,
            "selective_removal_paired_success_loss":hit,"views":{k:condensed(v) for k,v in before.items()},
            "plan_factorial":factors,"physics":r["private_audit"]["physics"],
            "A_before":r["before"]["A"]["metrics"]["native"]["mse"],
            "A_after":r["post"]["native"]["A"]["metrics"]["native"]["mse"],
            "B_after":condensed(r["post"]["native"]["B"]["metrics"])}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("primary",type=Path)
    p.add_argument("replay",type=Path)
    p.add_argument("--prior",type=Path)
    a=p.parse_args()
    data=read(Path("wdg_c1/design.json"))
    first,failed=verify(a.primary)
    second,failed_replay=verify(a.replay)
    s1,s2=science(first),science(second)
    matched={k:s1[k]==s2[k] for k in sorted(set(s1)&set(s2))}
    out={"matched":matched,"technical_failures":failed,"replay_failures":failed_replay,
         "p18":{k:p18_summary(v,data) for k,v in first.items() if v["track"]=="p18"},
         "track_b":{k:tb_summary(v) for k,v in first.items() if v["track"]=="tb"},
         "resources":{label:{"wall_seconds":read(path/"runtime.json")["wall_seconds"],
                             "completed_role_cpu_seconds":sum(c["cpu_seconds"] for x in raw.values()
                                                              for c in x["resources"].values()),
                             "max_role_rss_kib":max((c["peak_rss_kib"] for x in raw.values()
                                                      for c in x["resources"].values()),default=None)}
                      for label,path,raw in (("primary",a.primary,first),("replay",a.replay,second))}}
    for name,x in (("primary",first),("replay",second)):
        with (OUT/f"{name}_raw.json.gz").open("xb") as f:
            f.write(gzip.compress(encode(x),mtime=0))
    if a.prior:
        values={x.parent.name:read(x) for x in a.prior.glob("*/failure.json")}
        (OUT/"prior_technical_failures.json").write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2)
        f.write("\n")
    print(json.dumps({"matched":matched,"failures":list(failed),"replay_failures":list(failed_replay),
                      "resources":out["resources"]},indent=2))

if __name__=="__main__":
    main()
