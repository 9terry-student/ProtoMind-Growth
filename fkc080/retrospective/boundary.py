"""One post hoc episode. Contrast an actual general theorem, its siblings and local rewrite availability."""
import argparse,json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from .episode import ALT,A,B,G,S,C,ROOT,V,X,plan_for,read,member,need,checksum,exposure,lookup,only,raw,write,instance


def rulebook(snapshot,omit):
    kept=[r for r in snapshot["laws"] if raw(r) not in omit]
    order=list(map(raw,kept));pairs=[V.parse_key(k) for k in order]
    rawrules=[(r["lhs"],r["rhs"]) for r in kept]
    return order,rawrules,C.build_rule_index(rawrules),V.NF(pairs,1)


def step(book,t):
    order,rs,index,ref=book
    x,tape=C.rewrite_with_trace(V.J(t),rs,max_steps=1,rule_index=index)
    a=ref.step(t)
    if a is None:
        need(tape==[] and V.T(x)==t,"unobserved extra step")
        return None
    y,i,path=a
    need(y==V.T(x) and len(tape)==1 and tape[0]["law_idx"]==i and tuple(tape[0]["path"])==path,"step disagreement")
    return {"key":order[i],"path":list(path),"output":x}


def case(pack,receipts):
    base=json.loads((ROOT/"retrospective/episode.json").read_bytes());j="320"
    rr=json.loads(receipts.read_bytes());obj,=(v for v in (rr if isinstance(rr,list) else [rr]) if v["seeds"]==[S])
    need(checksum(pack/obj["name"])==obj["sha256"],"wrong data")
    with ZipFile(pack/obj["name"]) as a:
        log,h=member(a,obj,f"{S}/shared-P{j}.trace.json.gz")
        cp,_=member(a,obj,f"{S}/shared-P{j}.checkpoint.json.gz")
    need(h==base["traces"][-1]==cp["trace_sha256"] and cp["state_digest"]==log["state_digest"],"wrong trajectory")
    old=read(plan_for("confirmatory"),S)["proofs"];native=cp["final_checkpoint"]
    ev=lookup(log,j);roles=exposure(log,old,j);i=only(ev,ALT,99999);general=ev[i]
    m=only(ev,general["parents"][0],i);parent=roles[m];snap=native["online_law_snapshot"]
    need(general["lane"]=="revision" and B in parent["inherited"] and m==39 and i==788,"different provenance")
    need(ALT not in old and ALT not in log["audit"][j]["cycle"]["expansion_input_keys"] and
         ALT in {raw(q) for q in native["online_theory"]["active_red"]} and ALT in {raw(q) for q in snap["laws"]},
         "timing or availability error")
    roots=[q["key"] for q in base["cases"]];family=set(roots)
    need(ALT not in family and not any(ALT in r["parents"] for r in ev.values()) and
         not (family&set(general["parents"]+ev[m]["parents"])),"direct dependency overclaim")
    cited=[v["key"] for v in parent["roles"]]+general["parents"][1:]
    positions=[q["event"] for q in base["cases"]]
    outcomes={}
    for name,omit in [("full",set()),("omit_specific",family),("omit_general",{ALT}),("omit_both",family|{ALT})]:
        b=rulebook(snap,omit);counts=Counter();rows=[]
        for k in roots:
            t,v=V.parse_key(k);answer=step(b,t)
            label="no_step"
            if answer:
                if answer["output"]!=V.J(X) or answer["path"]:label="other_rewrite"
                elif answer["key"]==ALT:label="general"
                elif answer["key"]==k:label="specific"
                else:label="other_root"
            rows.append([k,answer,label]);counts[label]+=1
        outcomes[name]={"counts":dict(counts),"decisions":rows,"available_rules":len(b[0])}
    a,v=V.parse_key(ALT)
    need(all(instance(a,V.parse_key(k)[0])[v[1]]==X for k in roots),"not all specializations")
    out={"universal_event":i,"universal_receipt":general,"immediate_source":parent,"support_first_records":{k:old[k] for k in cited},
         "specific_events_before":sum(n<i for n in positions),"specific_events_after":sum(n>i for n in positions),
         "uses_of_general_as_parent":0,"detached_single_step":outcomes}
    write(ROOT/"retrospective/boundary.json",out)
    print(cited,out["support_first_records"],out["specific_events_before"],out["specific_events_after"])
    print({k:z["counts"] for k,z in outcomes.items()})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--individual",type=Path)
    q=a.parse_args().individual
    if q:case(q/"confirmatory-pack",q/"confirmatory-pack/54139.json")
    else:case(ROOT/"results",ROOT/"results/confirmatory_archive_receipts.json")
