"""Post hoc direct request: was a newly assembled side itself made with a previous network member?"""
from collections import Counter,defaultdict
import json
from fkc053.verify import need
from fkc058.run import write
from fkc085.source import ROOT
from fkc085.checks import independently_link
from fkc085.future import sealed_bank
from fkc085.run import plan_for


def relevant(g):
    edges={(i,j):(k,age,u,role) for i,j,k,age,u,role,*_ in g["edges"]}
    links=independently_link(edges);participate=defaultdict(list);emerge=defaultdict(list)
    for b,v,num,kind,*_ in g["gaps"]:
        if kind!="CLOSED_GROWTH":continue
        for i,j in links[b,v]:
            a,u,r=[edges[p] for p in ((i,j),(i,v),(b,j))]
            keys=[e[0] for e in (a,u,r)]
            for k in keys:participate[k].append(keys)
            if a[1]=="carried" and {u[1],r[1]}=={"carried","first"}:
                q=u if u[1]=="first" else r
                emerge[q[0]].append(keys)
    need(sum(map(len,emerge.values()))==g["counts"].get("emerging_closed_triples",0),"omitted triangles")
    return {x[0] for x in edges.values()},participate,emerge


def lineage(r,q):
    s=r["seed"];trial=q["future"]["trial"];g=trial["network"]
    need(s==q["seed"],"history crossover")
    old,part,_=relevant(r["network"]);_,active,emerge=relevant(g)
    known=set(r["active_red"]+r["balanced"]);roles=defaultdict(list)
    for i,j,k,age,u,novel,*_ in g["edges"]:
        if age=="first":roles[k].append([i,j,u,novel])
    counted=Counter();detail=[]
    for key,x in sorted(trial["fresh_edges"].items()):
        example={"key":key,"first":x,"roles":roles[key],"closed_participation":len(active[key]),
                 "closed_emergence":len(emerge[key]),"one_triple":emerge[key][:1]}
        refs=[]
        for j,t in enumerate(x["parents"]):
            if x["lane"]=="expand" and j in x["explicit"]:use="direct_expansion"
            elif x["lane"]=="revision" and j>0:use="direct_revision_rule"
            else:use="other_named_reference"
            refs.append({"slot":j,"key":t,"role":use,"active_before":t in known,"link":t in old,
                         "old_closed":t in part,"coassembly":any(t in z for z in emerge[key])})
        example["references"]=refs;detail.append(example)
        counted["first_keys"]+=1;counted["lane_"+x["lane"]]+=1
        counted["with_new_reverse"]+=int(any(v[-1]=="distinct" for v in roles[key]))
        counted["participating_keys"]+=int(bool(active[key]));counted["emerging_keys"]+=int(bool(emerge[key]))
        for label in ("active_before","link","old_closed","coassembly"):
            counted["direct_"+label]+=int(any(j[label] and j["role"]!="other_named_reference" for j in refs))
    need(set(roles)==trial["fresh_edges"].keys(),"incomplete first links")
    return {"seed":s,"counts":dict(counted),"first_edge_keys":detail}


if __name__=="__main__":
    p=plan_for("confirmatory");f=ROOT/"results";z=json.loads((f/"confirmatory_verification.json").read_bytes())
    need(z["status"]=="PASSED" and z["complete"] and z["cohort"]=="confirmatory","incomplete")
    bank=sealed_bank(p);rows=[lineage(r,q) for r,q in zip(bank["results"],z["lineages"],strict=True)]
    f=f/"posthoc_birth_receipts.json";need(not f.exists(),"already complete");write(f,rows)
    for x in rows:print(x["seed"],x["counts"])
