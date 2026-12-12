"""Analytical sensitivity only: zero new trials, no altered vote."""
import json,gzip,argparse
from collections import Counter,defaultdict
from hashlib import sha256
from zipfile import ZipFile
from fkc045 import verify as V
from fkc053.verify import kpair,need
from .diagnostic import BASE,connections

def read(n,c,s,m):
    root=BASE/f"fkc{n:03}"/"results"
    rec=next(x for x in json.loads((root/(c+"_archive_receipts.json")).read_bytes()) if x["seeds"]==[s])
    member=f"{s}/{m}.json.gz"
    with ZipFile(root/rec["name"])as z:raw=z.read(member)
    need(sha256(raw).hexdigest()==rec["members"][member],"mismatched native observation")
    return json.loads(gzip.decompress(raw))

def representations(cp):
    ext=cp["online_endo_state"];ids=cp["online_theory"]["teids"]
    need(ext["params"]["propagate_old_edges"] and len(ids)==36,"unverified propagation premise")
    reps=dict(ext["rep_tree"]);names=set(ids)
    need(all(reps[eid]==i for i,eid in enumerate(ids)),"no canonical leaf")
    table={(f,x):y for f,x,y in cp["app_cache"]}
    def walk(node):
        if type(node)is int:return ids[node]
        value=table[walk(node[0]),walk(node[1])]
        need(value is not None and value not in names,"stored representative contains a reducible alias")
        return value
    need(all(walk(expression)==idx for idx,expression in reps.items()),"invalid witness")
    return len(reps)

def restrict(general,candidate):
    terms=V.parse_key(general);body=V.parse_key(candidate)
    for xs in (body,body[::-1]):
        sub={}
        if (all(V.match(a,b,sub)for a,b in zip(terms,xs,strict=True)) and set(sub)=={0}
                and V.is_app(sub[0])and V.tvars(sub[0])):
            need(tuple(V.subst(a,sub)for a in terms)==xs,"not a genuine instance")
            return V.J(sub[0])
    return None

def inside(root,needle):
    if type(root)is int:return False
    return needle in root or any(inside(child,needle)for child in root)

def trace(c,r,m):
    s=r["seed"];doc=read(99,c,s,m);cp=doc["state"]
    b=min(map(int,doc["periods"]))-1
    root=BASE/"fkc099"/"results"
    with ZipFile(root/f"FKC-099_{c}_{s}_reproof.zip")as z:rep=z.read(f"{c}-replay/{s}/{m}.json")
    need(sha256(rep).hexdigest()==r["replay_binding"][m]["summary"],"mismatched report")
    audit=json.loads(rep)
    need(audit["final"]==doc["latest"]==r["terminal"][m]["state_digest"],"mismatched input")
    table={(u,v):(i,x)for i,(u,v,x)in enumerate(cp["app_cache"])}
    pages={p["period"]:p for p in cp["inquiry"]["pages"]if p["period"]>b}
    links=connections(doc,b,audit)
    matched=defaultdict(list);obs=Counter();legs=[];out=[]
    for group in r["outcome"]["details"][m]["groups"]:
        t=group["period"];k=group["literal"];page=pages[t]
        proposal=page["search"]["binding_test"];base=proposal["options"][0]
        recipe=base["input"]["recipe"];val=base["input"]["application"][-1]
        ids=cp["online_theory"]["teids"]
        need(val in ids and table[tuple(ids[i]for i in recipe)]==(base["input"]["row"],val)
             and base["input"]["row"]<page["rows_before"],"phantom recipe")
        obs["scheduled"]+=1
        for q in group["legs"][::2]:
            term=page["plans"][q["slot"]]
            root_call=term["ground"][term["side"]]
            need(term["assignment"]==[recipe]and inside(root_call,recipe),"recipe not inside a root")
            obs["proper_subtree"]+=1
            exact={kpair(term["ground"]),kpair(term["ground"][::-1])}
            ix=q.get("row")
            if ix is None:continue
            records=[]
            for period,h in audit["query_ground"].items():
                z=h.get(str(ix))
                if not z:continue
                need(int(period)>=t,"future row")
                records.append([int(period),z["key"],z["first"],z["count"]])
                for side in V.parse_key(z["key"]):
                    need(not inside(V.J(side),recipe),"native shortest representative includes proper alias")
                obs["exact_spelling"]+=int(z["key"]in exact)
            eligible=any(first and count==1 for _,_,first,count in records)
            obs["represented"]+=bool(records);obs["first_unique"]+=eligible
            obs["terminal_answer"]+=1
            obs["strict_negative_legs"]+=group["rejection"]
            obs["strict_negative_first_unique"]+=bool(group["rejection"]and eligible)
            if group["rejection"]and eligible:matched[(t,k)].append(ix)
            legs.append(dict(period=t,row=ix,spelling=sorted(exact),ground=records,
                             strict_rejection=group["rejection"],literal=k,recipe=recipe,assignment_eid=val))
    for e in links:
        for (t,k),rows in matched.items():
            subset=sorted({row[0]for row in e["rows"]if row[4]in rows})
            if not subset:continue
            shape=restrict(k,e["key"])
            under=e["n"]-len(subset)<e["threshold"]
            obs["negative_anchor_in_extraction"]+=1
            obs["proper_restriction"]+=bool(shape)
            obs["marginal_restriction"]+=bool(shape and under)
            out.append(dict(literal=k,period=t,anchor_rows=rows,positions=subset,extraction=e,
                            binding=shape,marginal=under))
    return dict(arm=m,seed=s,totals=obs,representatives=representations(cp),legs=legs,native=out)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("base","analysis"));parser.add_argument("cohort",choices=("pilot","confirmatory"))
    args=parser.parse_args();c=args.cohort
    if args.phase=="base":
        seeds=[92003,92009]if c=="pilot"else[92101,92113,92123,92131,92143,92153]
        doc={s:representations(read(98,c,s,"P")["state"])for s in seeds}
    else:
        d=json.loads((BASE/"fkc099"/"results"/(c+"_verification.json")).read_bytes())
        need((d["complete"]and d["status"]=="PASSED")or(c=="confirmatory"and d["records_complete"]and d["status"]=="INCOMPLETE"and d["unresolved_locked_history"]==[92153]),"unverified status")
        doc={m:[trace(c,r,m) for r in d["lineages"]]for m in ("A","N")}
    print(json.dumps(doc,separators=(",",":"),sort_keys=True))
if __name__=="__main__":main()
