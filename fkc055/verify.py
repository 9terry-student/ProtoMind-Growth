"""Independent frozen math replay and exact loan of witnessed executable evidence."""
from collections import Counter
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from fkc046.run import blob
from fkc047.observe import digest
from fkc047.run import load
from fkc054 import verify as B
from fkc054.run import checksum, validate_checkpoint
from .run import plan_for
from .source import operational, extend, previous_science

need = B.need


def source_roles(cp):
    """Independent decoder of the already-verified selected FKC-054 input tape."""
    ext = cp["final_checkpoint"]["online_endo_state"]
    need(ext["v"] == 2, "unknown serialized extractor")
    grounds = [B.E.kpair(x) for x in ext["gk_pair"]]
    rows = ext["cand_unver"]
    packed = {i: payload for i, payload in cp["side_checkpoint"]["refs"]}
    need(len(packed) == len(cp["side_checkpoint"]["refs"]), "duplicate compact input")
    strp = ext["str_pool"]
    settled = {"==".join((strp[a],strp[b])) for a,b,_ in ext["verified_cache"]}
    out = {}
    for i, (l, r, _, source, direct, lgg, ws) in enumerate(rows):
        k = B.E.kpair((l,r))
        if k in settled:
            need(i not in packed,"unexpected settled tape")
            continue
        n = packed.pop(i, [])
        first = grounds[ws[0]] if type(ws[0]) is int else B.E.kpair(ws[0])
        if source == 2:
            need(len(n) == 2*lgg-1 and lgg >= 1, "partial ordered LGG source")
            out[k] = [["plotkin_lgg",[first,grounds[n[0]]]]] + [
                ["plotkin_lgg",[grounds[a],grounds[b]]] for a,b in zip(n[1::2],n[2::2])]
        else:
            names = {0:"shared_abs",1:"erase_abs"}
            need(source in names and len(n)==direct-1 and direct>=1, "partial direct source")
            out[k] = [[names[source],[first]]] + [[names[x%2],[grounds[x//2]]] for x in n]
    need(not packed, "source roles contain unmatched refs")
    return out


def check(folder, ident, plan, engine, end, previous, tape):
    stem = folder/f"{engine}-P{end:02d}"
    cp = load(Path(str(stem)+".checkpoint.json.gz"))
    tf = Path(str(stem)+".trace.json.gz")
    trace = load(tf)
    validate_checkpoint(cp, ident, engine, previous["end_period"], end)
    need(cp["trace_sha256"] == checksum(tf) and trace["engine"] == engine, "broken atomic pair")
    (data, inventories, final_tape) = B.check(cp, trace, plan, ident, "relational", previous, tape)
    for t in trace["relations"].values():
        work = [u for u in t["visits"] if "coverage" in u["operations"]]
        if engine == "shared":
            c = t["coverage_index"]
            need(c["queries"]==len(work)==c["active"]+c["dormant"]==c["builds"]+c["shared"]
                 and c["active"]==sum(u["pool"]==0 for u in work)
                 and c["dormant"]==sum(u["pool"]==2 for u in work), "inconsistent coverage-index accounting")
        else:
            need("coverage_index" not in t, "control is not uncached")
    return cp, trace, final_tape, data, inventories


def paired(raw, shared):
    ca, a, _, _, s1 = raw
    cb, b, _, _, s2 = shared
    need(ca["state_digest"] == cb["state_digest"] and ca["side_checkpoint"] == cb["side_checkpoint"]
         and s1 == s2, "nonidentical matched mathematical or operational trajectory")
    fields = ("target","pool","epoch","action","witness","scope","reused_proof_failure","context")
    fields_boundary = ("roots","entry_edges","held_pre","reached","start_q","initial_examined","reset_mask","action_pruned",
                       "examined_after_policy","incoming_debt","incoming_uncertain","cached_full","events","native_changes",
                       "waves","last_debt","uncertain_keys","terminal","held_out")
    coverage_queries, witnesses = 0, 0
    for p, A in a["relations"].items():
        S = b["relations"][p]
        need([{k:u[k] for k in fields} for u in A["visits"]] == [{k:u[k] for k in fields} for u in S["visits"]],
             "changed action, target order, or exact witness at "+p)
        need(all(A[k]==S[k] for k in fields_boundary), "different effect on queue/evidence at "+p)
        need(a["calls"][p]["events"] == b["calls"][p]["events"]
             and a["audit"][p]["revision"]["decision_log"] == b["audit"][p]["revision"]["decision_log"],
             "native construction or decision chronology changed")
        coverage_queries += sum("coverage" in u["operations"] for u in A["visits"])
        witnesses += sum(u["action"]=="MAINTAIN_EXPERIENCE" for u in A["visits"])
    return {"review_pairs": len(s1), "coverage_queries": coverage_queries, "exact_coverage_witnesses": witnesses}


def continuation(logs, prior, cut):
    base = {}
    mixed = []
    extension_first = Counter()
    terminal = {}
    for arc in [*prior,*logs]:
        for pn, t in sorted(arc["relations"].items(),key=lambda pair:int(pair[0])):
            p = int(pn)
            for e in t["events"]:
                child = e["child"]
                first = child not in base
                if p > cut and first:
                    extension_first[e["lane"]] += 1
                    ids = set(e["parents"])
                    early = sorted(k for k in ids if base.get(k,p) <= cut)
                    later = sorted(k for k in ids if cut < base.get(k,p) < p)
                    if early and later:
                        mixed.append({"period": p, **e, "old_inputs": [[x,base[x]] for x in early],
                                      "later_inputs": [[x,base[x]] for x in later]})
                base.setdefault(child,p)
            if p > cut: terminal[p] = [len(t["held_out"][0])+len(t["held_out"][1]),
                                       len(t["held_out"][2])+len(t["held_out"][3]),len(t["last_debt"]),
                                       len(t["uncertain_keys"])]
    return {"first_by_lane":dict(extension_first),"mixed_age_first":len(mixed),
            "mixed_age_receipts":mixed,"period_history_active_dormant_debt_uncertain":terminal}


def coverage_index(logs):
    s = Counter()
    for x in logs:
        for t in x["relations"].values():
            s.update({k:v for k,v in t["coverage_index"].items() if not k.startswith("max_")})
            for k,v in t["coverage_index"].items():
                if k.startswith("max_"):
                    s[k] = max(v,s[k])
    return dict(s)


def assess(folder, cohort, seed):
    plan = plan_for(cohort)
    origin, source_sha = operational(plan, seed)
    start = extend(origin, plan)
    tape = source_roles(origin)
    ident = {"cohort": cohort, "seed": seed, "plan_digest": digest(plan), "fkc054_checkpoint_sha256": source_sha}
    seed_box = folder/str(seed)
    tick = plan["comparison"]
    raw = check(seed_box,ident,plan,"uncached",tick,start,tape)
    shared = check(seed_box,ident,plan,"shared",tick,start,tape)
    match = paired(raw,shared)
    scopes, logs = shared[3].copy(), [shared[1]]
    previous, tape = shared[0], shared[2]
    for p in plan["blocks"][1:]:
        result = check(seed_box,ident,plan,"shared",p,previous,tape)
        previous, log, tape, rs, _ = result
        logs.append(log);scopes.update(rs)
    hist = previous_science(plan,seed)
    return {"seed":seed, "source_sha256":source_sha, "source_digest":origin["state_digest"], "matched":match,
            "uncached_cost":B.summarize_cost([raw[1]]), "paired_shared_cost":B.summarize_cost([shared[1]]),
            "paired_index":coverage_index([shared[1]]),"full_index":coverage_index(logs),
            "full_shared_cost":B.summarize_cost(logs),"scopes":scopes,
            "after_boundary":B.developmental_history([*hist,*logs],previous,plan["boundary"]),
            "mixed_age":continuation(logs,hist,plan["boundary"]),
            "terminal_core_bytes":logs[-1]["sizes"][str(plan["periods"])]["bytes"]}


def summarize(plan, rows):
    cold = sum(x["uncached_cost"].get("coverage_cpu_s",0.) for x in rows)
    hot = sum(x["paired_shared_cost"].get("coverage_cpu_s",0.) for x in rows)
    cols = Counter()
    for r in rows: cols.update(r["matched"])
    return {"integrity":"PASSED", "cohort":plan["cohort"], "complete": {x["seed"] for x in rows} == set(plan["seeds"]),
            "scope":cols, "paired_coverage_cpu_s": {"uncached":cold,"shared":hot},
            "mixed_age_total":sum(x["mixed_age"]["mixed_age_first"] for x in rows),"lineages":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cohort");p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path);p.add_argument("seeds",nargs="*",type=int);x=p.parse_args()
    plan=plan_for(x.cohort);selected=x.seeds or plan["seeds"]
    need(set(selected)<=set(plan["seeds"]) and len(selected)==len(set(selected)), "unregistered assessor seeds")
    c,w=process_time(),perf_counter()
    rows=[]
    for s in selected:
        rows.append(assess(x.folder,x.cohort,s));print("verified",s,flush=True)
    output=summarize(plan,rows);output["assessor"]={"cpu_s":process_time()-c,"wall_s":perf_counter()-w}
    with x.out.open("xb") as f:f.write(blob(output)+b"\n")
    print(output["integrity"],output["scope"],output["paired_coverage_cpu_s"],output["mixed_age_total"],flush=True)


if __name__=="__main__":
    main()
