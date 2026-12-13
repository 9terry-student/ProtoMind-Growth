"""Emit byte cards for 92101 partial custody, ordinary passes or all. No scores."""
from fkc102.retention import journal,HOME,pairs,PROJECT,parent
from fkc102.source import BRANCH,SETS
from fkc102.escrow import require,oid
from fkc102.archive import put_atomic
from fkc102 import pack,capacity
import sys,json
PARTIAL=92101
def manifest(which):
    require(which in ("partial","ordinary","all"),"type")
    capacity.check(HOME)
    j=journal();lock=parent()
    require(j.inspect("HEAD")==lock=="680aa76d9fd94906a65e3265f652f6f581f60abe","not registered")
    desired=SETS["confirmatory"][0]
    if which=="partial":desired=[PARTIAL]
    if which=="ordinary":desired=[s for s in desired if s!=PARTIAL]
    rows=[]
    for s,kind,file,rec in pairs():
        if kind!="proof"or s not in desired:continue
        name=rec["name"];ref=j.ref(name);obj=j.inspect(ref);b=j.read(name);x,_=pack.components(b)
        arms=list("J" if s==PARTIAL else "WMJ")
        require(x["seed"]==s and x["cohort"]=="confirmatory" and x["arms"]==arms and x["kind"]==kind and
            x["logical_zip"]==rec["logical_zip"]and x["logical_zip"]["bytes"]>0 and
            rec["members"]=={a["name"]:a["member"]["sha256"]for a in x["members"]}and oid(b)==obj and
            pack.card(b)=={k:rec[k]for k in ("bytes","sha256")},"alteration")
        report=HOME/"confirmatory-reports"/f"{s}.json";data=report.read_bytes();r=json.loads(data)
        require(pack.card(data)==x["members"][0]["member"]and r["binding"]==json.loads(
            (HOME/"confirmatory-pack"/f"{s}.json").read_bytes()),"unbound report")
        files=[dict(name=str(file.relative_to(HOME)),**pack.card(file.read_bytes())),
               dict(name=name,**pack.card(b),ref=ref,git_blob=obj,stage_path="fkc102/results/"+name),
               dict(name=str(report.relative_to(HOME)),**pack.card(data))]
        entry=dict(seed=s,evidence_status=r["status"],logical_zip=x["logical_zip"],decoded=x["decoded"],files=files)
        if s==PARTIAL:
            require(r["status"]==r["locked_status"]==rec["locked_status"]=="INCOMPLETE" and
                rec["arms"]==r["arms"]==arms and r["missing_arms"]==rec["missing_arms"]==list("WM")
                and not r["coupled_assessment"] and "outcome"not in r and len(x["members"])==4,"partial only")
            entry.update(arms=arms,missing_arms=list("WM"))
        else:require(r["status"]=="PASSED"and len(x["members"])==8,"wrong coupled report")
        rows.append(entry)
    require([x["seed"] for x in rows]==desired,"missing expected records")
    z=pack.canon(dict(phase=102,kind="replays",cohort="confirmatory",arms=list("WMJ"),entries=rows,
                       git_dir="retention.git",branch=BRANCH,anchor=lock))
    name="replays-"+"-".join(map(str,desired))+".json"
    put_atomic(HOME/name,z)
    print("INVENTORY",name,len(z),pack.hashof(z),len(rows))
    if which=="partial":
        for n in ("where-W.json","published-notes-92101.json","partial-seal-cost.json"):
            print("DIAGNOSTIC",n,pack.card((PROJECT/"exceptions"/n).read_bytes()))
if __name__=="__main__":manifest(sys.argv[1])
