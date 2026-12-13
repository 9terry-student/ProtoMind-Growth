"""Halted-stage amendment: custody only, never run or grade an actor.
Use the same locked content and final Git checks; preserve exact failed
inputs and the only actual 92101 replay. This does not authorize another
status for any endpoint, source or previous phase.
"""
from pathlib import Path
import resource,sys,os,json
from time import process_time,perf_counter
from fkc102.assemble import verify
from fkc102.escrow import require,oid
from fkc102.source import ROOT,BASE,git,plan_for
from fkc102.retention import HOME,PROJECT,NAMES,parent,journal,alternate,pairs
from fkc102.capacity import TREE_LIMIT,check
from fkc102.archive import put_atomic
from fkc102 import pack
from retain_outcomes import readback,K,S
def persist(lock,title):
    tic=perf_counter()
    require(parent()==lock and not git("status","--porcelain"),"locked source not clean")
    plan_for("confirmatory")
    j=journal();j.verify(alternate(),lock)
    new={};allfiles={}
    for rec in j.git("ls-tree","-rz",lock,"--","fkc102").decode().split("\0")[:-1]:
        fields,name=rec.split("\t");mode,t,obj=fields.split()
        require(mode=="100644" and t=="blob","unexpected registration mode")
        body=(ROOT.parent/name).read_bytes();require(oid(body)==obj,"different source")
        allfiles[name]=body
    require(len(allfiles)==70,"wrong locked tree")
    for path in PROJECT.rglob("*"):
        if not path.is_file():continue
        require(not path.is_symlink(),"a real file is required")
        name="fkc102/"+path.relative_to(PROJECT).as_posix()
        require(name not in allfiles,"locked source hidden")
        if name=="fkc102/SHA256SUMS.txt":continue
        new[name]=path.read_bytes()
    names=set("RESULTS.md RESULTS_KO.md RESUME_HANDOFF.md".split())
    names|={"results/confirmatory_"+item+".json"for item in ("observed_cost","archive_receipts","resource_and_scope","verification")}
    names|={"retrospective/"+item+suffix+".json"for item in ("accounting","development","profile")for suffix in ("","-cost")}
    names|={"exceptions/"+item for item in (
        "confirmatory-replay-92101-M.txt","confirmatory-replay-92101-W.txt","where-W.json","partial-seal-cost.json",
        "published-notes-92101.json","locate_observer_cut.py","preserve_incomplete.py","retain_outcomes.py","historical.py",
        "bridge_profile.py","retain_tree.py","custody.py","OBSERVER.md")}
    require(set(new)=={"fkc102/"+x for x in names},"unexpected side material: "+str(set(new)^{"fkc102/"+x for x in names}))
    verdict=json.loads(new["fkc102/results/confirmatory_verification.json"])
    require(verdict["status"]=="INCOMPLETE"and not verdict["complete"]and not verdict["promotion"]
        and len(verdict["lineages"])==6 and [r["seed"]for r in verdict["lineages"]if r["status"]!="PASSED"]==[S]and
        verdict["decisions"]=={k:"INCOMPLETE"for k in K}and verdict["locked_collector_rejection"]=="missing or duplicate history",
        "inconsistent stop")
    seals=json.loads(new["fkc102/results/confirmatory_archive_receipts.json"])
    for s,kind,file,r in pairs():
        n=r["name"];named="fkc102/results/"+n
        require(n in NAMES and named not in new and named not in allfiles,"duplicate")
        a,=[x for x in seals if x["seeds"]==[s]]
        if kind=="raw":require({k:a[k]for k in r}==r,"changed original receipt")
        else:require(a["proof_receipt"]==r,"changed reproof receipt")
        q=readback(file.parent/n,r,kind,s)
        if kind=="proof":require(q==next(x for x in verdict["lineages"]if x["seed"]==s),"wrong report")
        new[named]=j.read(n)
        require(pack.card(new[named])=={k:r[k]for k in ("bytes","sha256")},"changed envelope")
    require({Path(n).name for n in new if n.endswith(".zip")}==NAMES,"incomplete custody")
    allfiles.update(new)
    sums="".join(pack.hashof(data)+"  "+n+"\n"for n,data in sorted(allfiles.items())).encode()
    put_atomic(PROJECT/"SHA256SUMS.txt",sums)
    new["fkc102/SHA256SUMS.txt"]=sums;allfiles.update(new)
    require(sum(map(len,allfiles.values()))<=TREE_LIMIT,"physical guard")
    q=check(HOME)
    added=sum(len(b)for n,b in new.items()if not n.endswith(".zip"))
    require(q["remaining"]["git"]>=added+1550000 and q["free"]>=180000000+added+1550000,"preserve release guard")
    ident=[git("config","user."+k).decode().strip()for k in ("name","email")]
    require(all(ident)and title.startswith("FKC-102:"),"identity/title")
    final,tree=j.assemble(lock,new,title,ident)
    verify(final,tree,allfiles,lock)
    print("CUSTODY_ONLY",len(new),sum(map(len,allfiles.values())),process_time(),perf_counter()-tic,resource.getrusage(0).ru_maxrss)
if __name__=="__main__":
    os.environ.update(GIT_CONFIG_COUNT="2",GIT_CONFIG_KEY_0="core.packedGitWindowSize",GIT_CONFIG_VALUE_0="8m",GIT_CONFIG_KEY_1="core.packedGitLimit",GIT_CONFIG_VALUE_1="96m")
    resource.setrlimit(resource.RLIMIT_AS,(1000*2**20,1000*2**20));resource.setrlimit(resource.RLIMIT_CPU,(180,182))
    persist(sys.argv[1],sys.argv[2])
