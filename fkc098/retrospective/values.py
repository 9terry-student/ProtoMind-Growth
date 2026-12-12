"""Exploratory chronologies, after the locked comparisons. Not an actor or a verdict.
Read the exact sealed original and reproof; count observed values, not causal claims.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from functools import lru_cache
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
from zipfile import ZipFile
import gzip,json,sys
from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc070.bank import closed_values
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc097.retrospective.content import label
from fkc091.witness import threshold
from fkc098.source import ROOT,plan_for
from fkc098.archive import read,put_atomic

class Observations:
    def __init__(self,plan,doc):
        self.doc=doc;self.cp=cp=doc["state"]
        self.ids={digest(x):i for i,x in enumerate(cp["id_key"])}
        self.rows=cp["app_cache"]
        self.lookup={(x,y):(j,v) for j,(x,y,v)in enumerate(self.rows)}
        need(len(self.ids)==len(cp["id_key"]) and len(self.lookup)==len(self.rows),"nonunique data")
        self.first={};self.by_operand=defaultdict(list)
        for j,(x,y,z)in enumerate(self.rows):
            if z is not None:self.first.setdefault(z,j)
            for v in {x,y}:self.by_operand[v].append(j)
        self.period={};self.free={};self.directed={}
        self.page={pg["period"]:pg for pg in cp["inquiry"]["pages"]if pg["period"]>plan["boundary"]}
        for t,q in self.page.items():
            lo,hi,start,end=doc["periods"][str(t)]
            need(lo==q["rows_before"]and start==q["bank_before"],"wrong cut")
            for j in range(lo,hi):self.period[j]=t
            if not q["plans"]:self.free[t]=lo
            elif len(q["plans"])==len(q["trials"]) and "after" in q["trials"][-1]:
                self.free[t]=q["trials"][-1]["after"]
            else:
                # Without the final cut, make no free-suffix inference here.
                self.free[t]=hi
            for item,trial in zip(q["plans"],q["trials"]):
                idx=self.lookup.get(tuple(item["pair"]))
                if idx and trial["before"]<=idx[0]<trial.get("after",trial["before"]):
                    self.directed[idx[0]]=(item["proposal"],trial["slot"],trial["status"])
        self.resolved={}
        for f in doc["feedback"].values():
            for entry in f:
                i,v=self.lookup[entry["fi"],entry["ai"]]
                need(v==entry["resolved_eid"],"incorrect shortcut")
                self.resolved[i]=entry["resolution_kind"]
        self.close=closed_values(cp)
        self.length=threshold(self.rows,cp["actions"])
    @lru_cache(None)
    def lengths(self,cut):
        # Independent prefix proof by monotone relaxation over previously witnessed rows only.
        result={u:(1,u)for u in self.cp["actions"]}
        for iteration in range(5):
            updates=0
            for i in range(cut):
                x,y,z=self.rows[i]
                if z is None or x not in result or y not in result:continue
                l,r=result[x],result[y]
                count=l[0]+r[0]
                if count<result.get(z,(6,None))[0]:
                    result[z]=(count,[i,l[1],r[1]]);updates+=1
            if not updates:break
        need(updates==0,"insufficient relaxation")
        return result
    def extent(self,v,cut):
        cost,form=self.lengths(cut)[v]
        need(self.length(cut,v)==cost,"inconsistent prefix minimum")
        def check(term):
            if type(term)is int:
                need(term in self.cp["actions"],"unknown leaf")
                return term
            i,a,b=term;x,y=check(a),check(b)
            need(i<cut and self.rows[i][:2]==[x,y],"future edge")
            if self.verify(i)!="CHECKED":raise ArithmeticError
            return self.rows[i][2]
        try:
            need(check(form)==v,"not a route");verified=True
        except ArithmeticError:verified=False
        return dict(leaves=cost,witness=form,verified=verified)
    def identity(self,other,value):
        k=self.cp["id_key"][value];u=other.ids.get(digest(k))
        if u is not None:
            need(k==other.cp["id_key"][u],"canonical collision")
        return u
    def match(self,other,i):
        x,y,v=self.rows[i]
        f,a=[self.identity(other,z)for z in (x,y)]
        row=other.lookup.get((f,a))
        if row is None:return {"status":"ABSENT"}
        j,r=row
        if r is None:return {"row":j,"status":"NO_ANSWER"}
        need(self.identity(other,v)==r,"contradictory observed result")
        return dict(status="MATCH",row=j,period=other.period.get(j),directed=other.directed.get(j))
    def compared(self,other,value):
        u=self.identity(other,value)
        if u is None:return None
        return [u,other.cp["id_period"][u],other.first.get(u)]
    @lru_cache(None)
    def verify(self,j):
        x,y,v=self.rows[j]
        try:
            z=self.close(v);h=("A",self.close(x),self.close(y))
            need(L.norm(h)==Referee(5000000).run(h)==z and
                 all(label(self.close(a))==self.cp["id_key"][a]for a in (x,y,v)),"semantic mismatch")
            return "CHECKED"
        except (AssertionError,Censored,RecursionError) as e:
            if isinstance(e,AssertionError)and str(e)!="independent lambda bound reached":raise
            return "BOUNDED_UNRESOLVED"
    def location(self,j):
        t=self.period[j]
        return "LATER_DIRECTED_ROOT" if j in self.directed else "FREE_SUFFIX" if j>=self.free[t]else "OTHER_PREFIX"
    def follow(self,group,pos,controls):
        v=group["legs"][pos]["value"]
        period=group["period"]
        pair=[group["legs"][k]["row"]for k in (pos,pos+2)]
        need(self.first[v]==pair[0] and self.cp["id_period"][v]==period and
             self.rows[pair[0]][-1]==v==self.rows[pair[1]][-1] and self.free[period]>pair[1] and
             all(self.verify(i)=="CHECKED" for i in pair),"missing or incorrect creation")
        later=[];before=[]
        for j in self.by_operand.get(v,[]):
            x,y,z=self.rows[j];fresh=z is not None and self.first[z]==j
            if fresh:
                need(self.cp["id_pair"][z]==[x,y]and self.cp["id_period"][z]==self.period[j],
                     "missing causal creation pair")
            p=self.period[j]
            data=dict(period=p,row=j,application=self.rows[j],as_function=x==v,as_argument=y==v,
                      where=self.location(j),proposal=self.directed.get(j),feedback=self.resolved.get(j),
                      born_here=fresh,verification=self.verify(j)if z is not None else "NO_ANSWER")
            if fresh:
                data["controls"]={m:self.compared(other,z)for m,other in controls.items()}
            if j<self.free[period]:
                data["pre_mate"]=j<pair[1];before.append(data)
            else:later.append(data)
        return dict(period=period,literal=group["literal"],pos=pos,input=group["legs"][pos]["assignment"],
                    value=v,pair=pair,free_cut=self.free[period],earlier_operand_rows=before,
                    extent_at_first=self.extent(v,pair[0]+1),extent_after_match=self.extent(v,pair[1]+1),
                    extent_at_end=self.extent(v,len(self.rows)),
                    controls={m:dict(same_value=self.compared(other,v),calls=[self.match(other,i)for i in pair])
                              for m,other in controls.items()},later=later)

def analyze(home,cohort,seed):
    cpu=process_time();elapsed=perf_counter()
    plan=plan_for(cohort);docs,receipt=read(plan,home,seed)
    raw=home/(cohort+"-pack")/receipt["name"]
    reproof=home/f"FKC-098_{cohort}_{seed}_reproof.zip"
    hashes={"original":sha256(raw.read_bytes()).hexdigest(),"reproof":sha256(reproof.read_bytes()).hexdigest()}
    with ZipFile(reproof)as z:
        report=z.read(f"{cohort}-reports/{seed}.json")
        hashes["report"]=sha256(report).hexdigest()
        history=json.loads(report)
        need(history["seed"]==seed and history["status"]=="PASSED"and history["binding"]==receipt,"missing check")
        for m in plan["arms"]:
            for tag,ext in [("summary",".json"),("chronology",".trace.json.gz")]:
                v=z.read(f"{cohort}-replay/{seed}/"+m+ext)
                need(sha256(v).hexdigest()==history["replay_binding"][m][tag],"changed replay")
    views={m:Observations(plan,d)for m,d in docs.items()};a=views["P"];controls={k:views[k]for k in "DF"}
    details=history["outcome"]["details"]["P"];followed=[];totals=Counter();classes={};unique={}
    for g in details["groups"]:
        if not g["new"]:continue
        assert g["paired"]and g["eligible"]
        classes.setdefault(g["literal"],g["open"])
        for slot in g["fresh_positions"]:
            trace=a.follow(g,slot,controls);followed.append(trace)
            totals["new_values"]+=1
            totals["pre_or_within_prefix_uses"]+=len(trace["earlier_operand_rows"])
            for step in ("extent_at_first","extent_after_match","extent_at_end"):
                size=trace[step]["leaves"]
                totals[step+"_"+str(size)]+=1
                if not trace[step]["verified"]:totals["extent_unresolved"]+=1
            for e in trace["earlier_operand_rows"]:
                if e["verification"]=="CHECKED":
                    point="before_match" if e["pre_mate"]else "after_match_but_in_prefix"
                    totals[point+"_success"]+=1
                    totals[point+"_birth"]+=int(e["born_here"])
            for m,r in trace["controls"].items():
                totals["value_absent_"+m]+=int(r["same_value"]is None)
                totals["both_roots_"+m]+=int(all(b["status"]=="MATCH"for b in r["calls"]))
            totals["absent_from_both"]+=int(all(r["same_value"]is None for r in trace["controls"].values()))
            flags=set()
            for event in trace["later"]:
                if event["row"]in unique:continue
                unique[event["row"]]=event
                totals["operand_rows"]+=1
                if event["verification"]!="CHECKED":
                    totals[event["verification"]]+=1;continue
                category=event["where"]
                totals["checked_"+category]+=1
                if event["born_here"]:
                    totals["new_"+category]+=1
                    if all(v is None for v in event["controls"].values()):totals["different_"+category]+=1
            for event in trace["later"]:
                if event["verification"]=="CHECKED":
                    flags.add("feeds_"+event["where"])
                    if event["born_here"]:flags.add("creates_"+event["where"])
            totals.update(flags)
    need(len(followed)==len({t["value"]for t in followed})==details["metrics"].get("fresh_answer_pairs",0),
         "different canonical count")
    return dict(seed=seed,cohort=cohort,hashes=hashes,counts=dict(totals),facts=followed,literals=classes,
                warning="Exploratory physical occurrences. No inferred causal necessity, planned knowledge use or promotion.",
                costs=dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-elapsed,
                           peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))

if __name__=="__main__":
    h=Path(sys.argv[1]);cohort=sys.argv[2];seed=int(sys.argv[3])
    record=analyze(h,cohort,seed)
    put_atomic(ROOT/"retrospective"/f"{cohort}_{seed}_values.json",blob(record)+b"\n")
    print(seed,record["counts"],record["costs"])
