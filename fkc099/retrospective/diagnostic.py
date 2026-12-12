"""Post-lock investigator's diagnostic. Reads only completed reports and capsules.
No solver, outcome injection, index feed, parameter selection or new physical run.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import argparse,gzip,json
from fkc045 import verify as V
from fkc053.verify import kpair,need

BASE=Path(__file__).resolve().parents[2]

def book_pages(book):
    chain=[]
    while book:
        chain.append(book)
        book=book.get("prior")
    return [q for item in reversed(chain) for q in item["pages"]]

def tables(cp):
    # Retain time and order. Never extrapolate a blank table position.
    ids=cp["online_theory"]["teids"]; names=set(ids)
    bank=cp["app_cache"]; rows={(a,b):(i,v) for i,(a,b,v)in enumerate(bank)}
    need(len(bank)==len(rows)and len(names)==36,"table or naming")
    def get(tree,x):
        if type(tree)is int:return ids[tree],-1
        if V.is_var(tree):
            need(tree[1]==0,"not unary")
            return x,-1
        l,il=get(tree[0],x)
        if l is None:return None,-1
        r,ir=get(tree[1],x)
        if r is None:return None,-1
        i,v=rows.get((l,r),(-1,None))
        return v,max(i,il,ir)
    def signs(k):
        left,right=V.parse_key(k)
        support={}
        for x in range(len(cp["id_key"])):
            l,a=get(left,x)
            if l is None:continue
            r,b=get(right,x)
            if r is None:continue
            support[x]=(l==r,max(a,b),l,r)
        return support
    return rows,signs

def connections(doc,first,rep):
    # Only query rows that the replay linked to an actual Tier 1 registration qualify here.
    cp=doc["state"];steps=rep["selection"]["execution"]
    evidence=rep["query_ground"];records=defaultdict(list)
    for x in steps:
        j=x["row"]
        for t,who in evidence.items():
            g=who.get(str(j))
            if g and g["first"] and g["count"]==1:
                records[g["key"]].append([x["status"],j,x["period"],int(t),x["plan"]["proposal"]])
    need(all(len(y)==1 for y in records.values()),"non-unique ground role")
    links=[];seen=set()
    for page in cp["joint_review"]["pages"]:
        t=page["period"]
        for j,item in enumerate(page["receipts"]):
            k=item["child"];fresh=k not in seen
            seen.add(k)
            if t<=first or not fresh or item["lane"]!="extract":continue
            z=item["typed"];roles=z.get("threshold_roles",[])
            if not roles:continue
            need(len(roles)==z["support"],"mismatched role multiplicity")
            idx=[]
            for i,(tag,ground)in enumerate(roles):
                for g in ground:
                    for status,row,at,start,ask in records.get(g,[]):
                        if at<=start<=t:idx.append([i,tag,g,status,row,at,start,ask])
            if not idx:continue
            kind=item["source"]
            cut=cp["config"]["endo_min_"+{"shared_abs":"shared","erase_abs":"erase","plotkin_lgg":"lgg"}[kind]+"_support"]
            need(z["support"]>=cut,"subthreshold proof")
            levels={}
            for status in ("ALL","COUNTEREXAMPLE","AGREEMENT","FIRST_OBSERVATION"):
                lost={i for i,_,_,state,*_ in idx if state==status or status=="ALL"}
                levels[status]=len(roles)-len(lost)<cut
            later=[(p["period"],i,a["child"]) for p in cp["joint_review"]["pages"] if p["period"]>t
                   for i,a in enumerate(p["receipts"]) if k in a["parents"]]
            links.append(dict(t=t,event=j,key=k,source=kind,n=len(roles),threshold=cut,rows=idx,
                              marginal=levels,terminal=[i for i,a in enumerate(cp["joint_review"]["pages"][-1]["held"])
                                                       if k in a],later_literal_uses=later))
    return links

def status(cp,first,rep=None):
    b=cp["inquiry"];log=book_pages(b)
    need(len(set(r["period"]for r in log))==len(log),"duplicate period")
    ids=cp["online_theory"]["teids"]
    tape,signs=tables(cp)
    old=set();recent=set();invalid=defaultdict(list)
    objections=defaultdict(list);scheduled=defaultdict(list)
    ev=Counter();screen=Counter();late=Counter()
    for q in log:
        t=q["period"];test=q["search"].get("binding_test",{})
        if t>first:
            for k,(x,a,d)in test.get("objections",[]):
                objections[k].append([t,x,a,d])
            if test.get("status")=="MATCH":
                aa,nn,uu=[e["input"]for e in test["options"]]
                for label,z in (("base",aa),("named",nn),("other",uu)):
                    value=z["application"][-1]
                    earlier=cp["app_cache"][:q["rows_before"]]
                    late[label+"_birth"]+=z["birth"]
                    late[label+"_return_count"]+=sum(v==value for x,y,v in earlier)
                    late[label+"_prior_operand_count"]+=sum(value in (x,y)for x,y,v in earlier)
                    late[label+"_n"]+=1
        for v in q["trials"]:
            u=q["plans"][v["slot"]];k=u["proposal"]
            if t>first:
                if k in objections:screen["trial_despite_objection"]+=1
                if k in invalid and t>invalid[k][-1][0]:screen["trial_after_excluded"]+=1
                ev[v["status"]]+=1
                scheduled[k].append([t,v["slot"],v["status"]])
            if v["status"]!="COUNTEREXAMPLE":continue
            i,observed=tape[tuple(u["pair"])]
            need(observed==v["answer"]and v["before"]<=i<v["after"],"reverse lookup")
            invalid[k].append([t,i,u["assignment"]])
            (recent if t>first else old).add(k)
    need(set(b["excluded"])==set(invalid) and not old&recent,"excluded/observed mismatch")
    c=cp["online_endo_state"];sp=c["str_pool"]
    final={"==".join((sp[a],sp[z])):s for a,z,s in c["verified_cache"]}
    formal={kpair(a[:2]):a[4]for a in c["refuted_meta"]}
    offered=set(cp["online_theory"]["processed_ref_keys"])
    through=defaultdict(list)
    for pg in cp["joint_review"]["pages"]:
        for i,x in enumerate(pg["receipts"]):
            if x["source"]!="refutation_spec":continue
            origin=kpair(x["typed"]["parent_refuted"])
            through[origin].append([pg["period"],i,x["child"]])
    pool=Counter()
    for label,ks in (("old",old),("recent",recent),("all",set(invalid))):
        pool[label+"_excluded"]=len(ks)
        pool[label+"_formal_in_cache"]=sum(final.get(k)==1 for k in ks)
        pool[label+"_refuted_meta"]=len(ks&formal.keys())
        pool[label+"_four"]=sum(formal.get(k,0)>=4 for k in ks)
        pool[label+"_current_processed"]=len(ks&offered)
        pool[label+"_spec_sources"]=len(ks&through.keys())
        pool[label+"_spec_outputs"]=sum(len(through.get(k,()))for k in ks)
    pool["any_native_sources"]=len(through)
    pool["any_native_outputs"]=sum(map(len,through.values()))
    pool["new_native_outputs"]=sum(t>first for e in through.values()for t,_,_ in e)
    screen["n_objections"]=sum(map(len,objections.values()))
    screen["distinct_objections"]=len(objections)
    screen["distinct_trials_after_or_during_objection"]=len({k for k in scheduled if k in objections and
        any(t>=objections[k][0][0] for t,_,_ in scheduled[k])})
    # Which empirically rejected unary claims also have two or more successful
    # bindings? Count permitted lookup paths, NOT valid open laws.
    names=set(ids);images=defaultdict(set)
    for u,v,z in cp["app_cache"]:
        if z is not None and u in names:images[u].add(z)
    sizes=Counter();results=[]
    for k in sorted(invalid):
        a,w=V.parse_key(k)
        if V.tvars(a)|V.tvars(w)!={0}:continue
        hits=signs(k)
        agree={v for v,e in hits.items()if e[0]}
        disagree=set(hits)-agree
        need(disagree,"an observed mismatch must remain visible")
        proposed=sum(len(agree&vs)>=2 and not disagree&vs for vs in images.values())
        for r in ("all","old" if k in old else "recent"):
            sizes[r+"_unary"]+=1
            sizes[r+"_at_least_two"]+=int(len(agree)>=2)
            sizes[r+"_nonconstant_samples"]+=int(len({hits[x][2]for x in agree})>=2)
            sizes[r+"_named_heads"]+=int(proposed>0)
            sizes[r+"_named_heads_total"]+=proposed
        results.append(dict(key=k,tests=invalid[k],agree=len(agree),different=len(disagree),
                            distinct_answers=len({hits[x][2]for x in agree}),potential_heads=proposed,
                            cache=final.get(k),historical_support=formal.get(k),
                            offered_at_terminal=k in offered,constructor=through.get(k,[])))
    return dict(seed=cp["config"]["seed"],arm=b["header"]["mode"],end=cp["completed_periods"],
                last_promotion=max(x["period_added"]for x in cp["promoted_meta"]),
                trials=ev,screen=screen,exclusion=pool,signs=sizes,records=results,exposure=late,
                repeated=sorted([[k,v]for k,v in objections.items()if len(v)>1]),
                evidence=connections({"state":cp},first,rep)if rep else [])

def one(n,c,s,m):
    root=BASE/f"fkc{n:03}"/"results";mon=json.loads((root/f"{c}_verification.json").read_bytes())
    p=next(z for z in mon["lineages"]if z["seed"]==s)
    need((mon["complete"]and p["status"]=="PASSED") or (n==99 and c=="confirmatory"and mon["records_complete"] and mon["status"]=="INCOMPLETE" and p["status"]==("SUPPLEMENTAL_RECONCILED"if s==92153 else "PASSED")),"particularly incomplete group")
    a=p["binding"];f=root/a["name"]
    need(sha256(f.read_bytes()).hexdigest()==a["sha256"],"raw archive")
    name=f"{s}/{m}.json.gz"
    with ZipFile(f)as f:z=f.read(name)
    need(sha256(z).hexdigest()==a["members"][name],"original member")
    q=json.loads(gzip.decompress(z))
    receipt=next(x for x in json.loads((root/f"{c}_archive_receipts.json").read_bytes())if x["seeds"]==[s])
    with ZipFile(root/receipt["proof"])as d:h=d.read(f"{c}-replay/{s}/{m}.json")
    need(sha256(h).hexdigest()==p["replay_binding"][m]["summary"],"replay member")
    proof=json.loads(h)
    need(q["latest"]==proof["final"]==p["terminal"][m]["state_digest"],"fork or time error")
    return status(q["state"],min(map(int,q["periods"]))-1,proof)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("stage",type=int,choices=(98,99))
    parser.add_argument("cohort",choices=("pilot","confirmatory"));parser.add_argument("arm",nargs="+")
    args=parser.parse_args();seeds=([92003,92009]if args.cohort=="pilot"else [92101,92113,92123,92131,92143,92153])
    out={}
    for m in args.arm:
        batch=[one(args.stage,args.cohort,s,m)for s in seeds]
        summary={k:dict(sum((Counter(d[k])for d in batch),Counter()))
                 for k in ("trials","screen","exclusion","signs","exposure")}
        out[m]={"summary":summary,"histories":batch}
    print(json.dumps(out,separators=(",",":"),sort_keys=True))

if __name__=="__main__":main()
