"""P320, 54139. Do the new special cases need to be mistaken for new mathematics?"""
from collections import Counter,deque
from functools import lru_cache
from itertools import combinations
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import raw,need,kpair
from fkc054.run import checksum
from fkc058.run import write
from fkc074.assay import joined
from fkc077.assay import active
from fkc077.space import X
from fkc079.graph import extract,exact_factor
from fkc079.observation import pack
from fkc080.index import read
from fkc080.run import plan_for
from fkc080.schema import Archive,instance,C
from fkc080.source import ROOT,PREVIOUS,operational,receipt,member
from .towers import Census,splice

S=54139
P="(v0,(35,19))==(8,v0)"
A="((35,19),v0)==(8,(32,v0))"
B="(v0,((35,19),v1))==((33,v0),v1)"
G="((8,(32,v0)),v1)==v0"
ALT="(((35,19),v0),v1)==v0"


def exposure(log,old,j):
    ctx={raw(v):[pool,i] for pool in ("red","bal") for i,v in enumerate(log["constructor_inputs_exact"][j][pool])}
    cycle=log["audit"][j]["cycle"]
    need(ctx.keys()==set(cycle["expansion_input_keys"]),"missing inputs")
    carry=set(cycle["carried_in_keys"]);out={};n=0;call=log["calls"][j]
    for pos,e in enumerate(log["relations"][j]["events"],1):
        if e["lane"]!="expand":continue
        n+=1;k=e["child"];roles=joined(e,call["events"][n-1],n,ctx)
        need([r["key"] for r in roles]==[kpair(z) for z in call["raw"][k].get("parent_laws",[])],"ordered role")
        out[pos]={"ordinal":n,"event":pos,"key":k,"roles":roles,"source":e["source"],
                  "inherited":[r["key"] for r in roles if r["key"] in carry and r["actual_context"] is not None and old[r["key"]][0]<int(j)]}
    need(n==len(call["events"])==len(call["raw"]),"missing expansions")
    return out


def lookup(log,j):
    return {i:r for i,r in enumerate(log["relations"][j]["events"],1)}


def only(ev,k,prior):
    pos,=(i for i,e in ev.items() if e["child"]==k and i<prior)
    return pos


def two_steps(t):
    a,b=V.parse_key(A);g,h=V.parse_key(G)
    sub=instance(a,t[0]);u=splice(t,(0,),V.subst(b,sub));z=instance(g,u)
    need(V.subst(h,z)==X,"two-law alternative not valid")
    return V.J(u)


class Reach:
    def __init__(self,book):
        self.book=book;self.pairs=list(map(V.parse_key,book.order));self.at=lru_cache(None)(self.roots)
        self.steps=lru_cache(None)(self.generate)

    def roots(self,t):
        out=[]
        for i,(u,v) in enumerate(self.pairs):
            params=instance(u,t)
            if params is not None:out.append((V.subst(v,params),i,()))
        return out

    def generate(self,t):
        out=list(self.at(t))
        if V.is_app(t):
            for j in range(2):
                for v,i,p in self.steps(t[j]):out.append((splice(t,(j,),v),i,(j,)+p))
        need((out[0] if out else None)==self.book.reference.step(t),"priority discrepancy")
        return out

    def search(self,t):
        prev={t:None};todo=deque([t]);edges=0
        y,tape=C.rewrite_with_trace(V.J(t),self.book.native,max_steps=1,rule_index=self.book.index)
        initial=self.steps(t)
        need((not initial and V.T(y)==t and not tape) or
             (tape and initial and initial[0]==(V.T(y),tape[0]["law_idx"],tuple(tape[0]["path"]))),"first step")
        while todo and X not in prev and len(prev)<256:
            a=todo.popleft()
            for b,i,path in self.steps(a):
                edges+=1
                if b not in prev:prev[b]=(a,i,path);todo.append(b)
        status="REACHED" if X in prev else "CENSORED" if todo else "NO_PATH"
        witness=[]
        if X in prev:
            node=X
            while prev[node]:
                base,i,path=prev[node];witness.append([self.book.order[i],path,V.J(node)]);node=base
        return {"status":status,"states":len(prev),"edges":edges,"initial_choices":len(initial),"witness":witness[::-1]}


def assay(pack_dir,report,records):
    p=plan_for("confirmatory");z,h=operational(p,S);before=z["final_checkpoint"];earlier=read(p,S)
    book=Archive(p,before,earlier);old=earlier["proofs"];trial=Census(book);red=Reach(book)
    f,r,state=receipt("confirmatory",S)
    with ZipFile(f) as arc:q,h0=member(arc,r,f"{S}/shared-P316.trace.json.gz")
    doc=json.loads(report.read_bytes());vr,=(row for row in doc["lineages"] if row["seed"]==S)
    rr=json.loads(records.read_bytes());obj,=(v for v in (rr if isinstance(rr,list) else [rr]) if v["seeds"]==[S])
    need(doc["status"]=="PASSED" and vr["plan_digest"]==digest(p) and vr["initial_checkpoint_sha256"]==h and
         checksum(pack_dir/obj["name"])==obj["sha256"],"unverified native observation")
    with ZipFile(pack_dir/obj["name"]) as arc:new,h1=member(arc,obj,f"{S}/shared-P320.trace.json.gz")
    need(q["state_digest"]==state["state_digest"] and new["state_digest"]==vr["end_state_digest"],"wrong episode")
    previous=lookup(q,"316");events=lookup(new,"320")
    before_roles=exposure(q,old,"316");roles=exposure(new,old,"320")
    i=only(previous,A,99999);j=only(previous,B,99999);j0=only(previous,previous[j]["parents"][0],j)
    need(P in before_roles[i]["inherited"] and P in before_roles[j0]["inherited"] and
         old[P][0]==312 and old[A][0]==old[B][0]==316 and old[G][0]==24 and A in book.held and
         A not in book.order and B in book.held and G in book.order and
         A in {raw(t) for t in before["online_theory"]["active_bal"]},"sibling claim failed")
    need(all(trial.nf(u)==trial.nf(v) is not None for u,v in map(V.parse_key,[P,A,B,G,ALT])),"symbolic proof")
    root=V.parse_key(ALT)[0][0];ef=trial.nf(root)
    need(ef==("L",("F",0)) and two_steps(V.parse_key(ALT)[0]),"universal expansion")
    earlier_table=PREVIOUS/p["earlier_table"];need(checksum(earlier_table)==p["earlier_table_sha256"],"older input")
    orig,=(r for r in json.loads(earlier_table.read_bytes())["results"] if r["seed"]==S);forms=list(map(pack,orig["forms"]))
    known={(forms[i],forms[j]) for i,j,*_ in orig["known"]}
    eligible={(forms[i],forms[j]) for i,j,*_ in orig["active"]}
    extra={k for k,v in (old|earlier["extra_observations"]).items() if v[0]==316}
    new_pairs={exact_factor(book.a,u,v) for _,u,v in extract(extra)}
    need(None not in new_pairs,"ambiguous latest factor")
    cases=[];counter=Counter();witnesses={};dc=[];covered=[]
    newkeys={u["key"]:u for u in vr["future"]["new_keys"]}
    for n,e in events.items():
        k=e["child"]
        if k not in newkeys or n!=newkeys[k]["event"]:continue
        u,v=V.parse_key(k)
        if v!=X or not V.is_app(u) or u[0]!=root or V.tvars(u[1]):continue
        need(e["lane"]=="revision" and not newkeys[k]["verified"],"changed family membership")
        i0=only(events,e["parents"][0],n);support=roles[i0];d=(X,u[1])
        op=trial.nf(d);need(op is not None,"unresolved decoder")
        pair=(op,ef);dc.append(d)
        category="P312_ACTIVE" if pair in eligible else "P312_OTHER" if pair in known else "P316_NEW" if pair in new_pairs else "NOT_RECORDED"
        direct=red.search(u);counter[direct["status"]]+=1;counter[category]+=1
        counter["new_active"]+=int(newkeys[k]["active_after"]);counter["B_actual_inherited"]+=int(B in support["inherited"])
        counter["A_direct_or_immediate"]+=int(A in e["parents"] or A in events[i0]["parents"])
        counter["G_direct_or_immediate"]+=int(G in e["parents"] or G in events[i0]["parents"])
        counter["no_first_step"]+=int(direct["initial_choices"]==0)
        covered.append(pair)
        cases.append({"event":n,"key":k,"actual_revision":e,"applied_to":support,"active_after":newkeys[k]["active_after"],
                      "decoder":V.J(d),"form":op,"earlier":category,"alternative_intermediate":two_steps(u),"red_only":direct})
    need(cases,"no observed family")
    same=[];different=[];lost=[]
    for ia,ib in combinations(range(len(cases)),2):
        if covered[ia]==covered[ib]:same.append([ia,ib]);continue
        for x in book.a.order:
            l,r=book.a.probe(dc[ia],x),book.a.probe(dc[ib],x)
            if l is not None and r is not None and l!=r:
                different.append([ia,ib,x,digest(l),digest(r)]);break
        else:lost.append([ia,ib])
    any_use={key:sum(key in ev["parents"] for ev in events.values()) for key in (A,B,G)}
    result={"seed":S,"traces":[h0,h1],"common_parent":[P,old[P]],"sibling_A":before_roles[i],
            "sibling_B":{"source":before_roles[j0],"revision_index":j,"actual_revision":previous[j]},
            "old_general_rule":[G,old[G]],"alternative_universal":[ALT,two_steps(V.parse_key(ALT)[0])],
            "universal_key_previously_present":ALT in old or ALT in earlier["extra_observations"],
            "universal_key_returned":any(e["child"]==ALT for e in events.values()),"later_parent_events":any_use,
            "earlier_online_rules":len(red.pairs),"cases":cases,"counts":dict(counter),"distinct_forms":len(set(covered)),
            "same":same,"different":different,"unresolved":lost}
    write(ROOT/"retrospective/episode.json",result)
    print(dict(counter),len(set(covered)),len(same),len(different),len(lost),any_use,result["universal_key_previously_present"],result["universal_key_returned"])


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--individual",type=Path)
    q=a.parse_args().individual
    if q:
        assay(q/"confirmatory-pack",q/"confirmatory-reports/54139.json",q/"confirmatory-pack/54139.json")
    else:
        d=ROOT/"results";assay(d,d/"confirmatory_verification.json",d/"confirmatory_archive_receipts.json")
