"""Stand-alone archived endpoint and cost audit. No Core or FKC imports."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from zipfile import ZipFile


def readable(t):
    if isinstance(t,int):
        return str(t)
    if t[0]=="V":
        return f"v{t[1]}"
    return "(" + ",".join(map(readable,t)) + ")"


def key(l,r):
    return readable(l)+"=="+readable(r)


def read(z, seed, arm):
    return json.loads(gzip.decompress(z.read(f"{seed}/{arm}.json.gz")))


def continuing(r):
    e = {}
    for p, row in r["linked"].items():
        e[p] = [row["stop"],[(x["mode"],x["fired"],x["focus"],x["scope"],x["audit"]["decision_log"])
                              for x in row["passes"]]]
    calls = {}
    for p,c in r["calls"].items():
        calls[p] = [c[k] for k in ("raw","minimal","operators","status")]
        calls[p].append([{k:v for k,v in x.items() if k!="call"} for x in c["events"]])
    return r["state_digest"],e,calls


def relation_readout(arm):
    actions, tracked, changes = Counter(),Counter(),Counter()
    examples = []
    for p,row in arm["linked"].items():
        cached = [edge for edges in row["proactive_prior"].values() for edge in edges]
        current = [edge for edges in row["end_relations"].values() for edge in edges]
        enc = lambda rs: {json.dumps(e,sort_keys=True,separators=(",",":")) for e in rs}
        older,new = enc(cached),enc(current)
        changes["new"] += len(new-older)
        changes["removed"] += len(older-new)
        changes["retained"] += len(older&new)
        for x in row["passes"]:
            if x["mode"]!="FOCUSED":
                continue
            changed = set(x["fired"])
            focus = set(x["focus"])
            available = enc([e for graph in x["relation_input"] for links in graph.values() for e in links])
            for r in x["audit"]["decision_log"]:
                k = key(r["orig_lhs"],r["orig_rhs"])
                if r["phase"]!="phase2_entailment" or k not in focus:
                    continue
                action = ("UNRESOLVED_BOUNDED" if r["action"]=="MAINTAIN_NOT_PROVED_ENTAILED_2VAL"
                          else r["action"])
                actions[action] += 1
                for edge in cached:
                    if json.dumps(edge,sort_keys=True,separators=(",",":")) not in available:
                        continue
                    u,v = edge[1:3]
                    direction = ("from_support" if u in changed and v==k else
                                 "toward_support" if v in changed and u==k else None)
                    if direction is not None:
                        tracked[direction] += 1
                        examples.append({"seed":arm["seed"],"period":int(p),"edge":edge,"direction":direction,
                                         "decision":r,"classified":action})
    return actions,tracked,changes,examples


def audit(z, plan, report):
    cases, directions, changes, costs = [],Counter(),Counter(),{}
    picks, by_action, parity, use = [],Counter(),[],[]
    attributes = ("cpu_s","wall_s")
    for seed in plan["seeds"]:
        prefix = read(z,seed,"prefix")
        row = next(r for r in report["lineages"] if r["seed"]==seed)
        records = {arm:read(z,seed,arm) for arm in plan["arms"]}
        for arm,r in records.items():
            assert r["begin"]==prefix["state_digest"] and r["seed"]==seed and r["arm"]==arm
            c = costs.setdefault(arm,{"times":Counter(),"review_status":Counter(),"visits":0,"checkpoint":[],
                                      "metadata_bytes":[],"rule_actions":Counter(),"outputs":0,"passes":0})
            c["checkpoint"].append(r["sizes"]["24"]["bytes"])
            c["outputs"] += sum(len(a["events"]) for a in r["calls"].values())
            if r["setup"].get("relation_init"):
                for q in attributes:
                    c["times"]["initialization_"+q] += r["setup"]["relation_init"][q]
            for a in r["step_times"].values():
                for q in attributes:
                    c["times"]["step_"+q] += a[q]
            c["times"]["monitor_callback_wall_s"] += sum(a["monitor_callback_wall_ns"]/1e9 for a in r["calls"].values())
            c["times"]["checkpoint_cpu_s"] += sum(a["measurement"]["cpu_s"]+a["snapshot"]["cpu_s"]
                                                   for a in r["sizes"].values())
            if r["linked"]:
                c["metadata_bytes"].append(r["linked"]["24"]["operational_relation_bytes"])
            for a in r["linked"].values():
                c["review_status"][a["stop"]] += 1
                c["visits"] += a["visit_used"]
                c["passes"] += len(a["passes"])
                for q in attributes:
                    c["times"]["acquisition_"+q] += sum(t[q] for t in a["acquisition"])
                    c["times"]["reconstruction_"+q] += sum(t[q] for p in a["passes"] for t in p["relation_construction"])
                    c["times"]["traversal_"+q] += sum(p["traversal"][q] for p in a["passes"] if p["traversal"])
                    c["times"]["revision_cpu_or_wall_"+q] += sum(p["review_time"][q] for p in a["passes"])
                for p in a["passes"]:
                    for e in p["audit"]["decision_log"]:
                        c["rule_actions"]["UNRESOLVED_BOUNDED" if e["action"]=="MAINTAIN_NOT_PROVED_ENTAILED_2VAL"
                                          else e["action"]] += 1
        assert len({r["scopes"]["16"]["cache_order_sha256"] for r in records.values()})==1
        same = continuing(records["demand"])==continuing(records["proactive"])
        assert same==row["demand_proactive_parity"]
        if same:
            parity.append(seed)
        act,direct,ch,examples = relation_readout(records["proactive"])
        by_action.update(act)
        directions.update(direct)
        changes.update(ch)
        official = sum(len(v["preexisting_directly_used"]) for v in row["arms"]["proactive"]["review"].values())
        assert len(examples)==official
        if any(r["period"]>plan["boundary"]+4 for r in examples):
            use.append(seed)
        picks.extend(examples)
        cases.append({"seed":seed,"on_demand_equal":same,"prior_links_used":len(examples)})
    expected = report["registered"]
    assert sorted(use)==expected["H1_preexisting_relation_use"]["seeds"]
    assert sorted(parity)==expected["H2_matched_reconstruction"]["seeds"]
    return {"cases":cases,"prior_direction_counts":dict(directions),"relationship_turnover":dict(changes),
            "actions_at_related_targets":dict(by_action),"evidence_examples":picks,"per_arm":costs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("registration",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    with ZipFile(a.archive) as z:
        assert z.testzip() is None
        out = audit(z,json.loads(a.registration.read_bytes()),json.loads(a.report.read_bytes()))
    with a.out.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(out,f,sort_keys=True,separators=(",",":"))
        f.write("\n")
    print("Matched endpoints and costs",len(out["cases"]))


if __name__=="__main__":
    main()
