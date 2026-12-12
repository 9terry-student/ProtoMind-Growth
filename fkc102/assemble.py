"""Publish the exact local child in an isolated bare repo after verification.

Like the actor outputs, every assembled path is independently accounted for.
The old source branch stays at the pristine registration. Git reads the new
capsules by local blob identity, not through a worktree filter or a side link.
"""
from pathlib import Path
from .source import ROOT,BRANCH,BASE,git,plan_for
from .retention import HOME,PROJECT,NAMES,parent,journal,alternate,pairs
from .archive import logical,put_atomic
from .capacity import check,TREE_LIMIT
from .escrow import oid,require
from . import pack
from io import BytesIO
from zipfile import ZipFile
import json,os,sys

def files(lock):
    require(parent()==lock and not git("status","--porcelain"),"prereg source not clean")
    plan_for("confirmatory")
    j=journal();j.verify(alternate(),lock)
    new={};allfiles={}
    for rec in j.git("ls-tree","-rz",lock,"--","fkc102").decode().split("\0")[:-1]:
        fields,name=rec.split("\t")
        mode,t,obj=fields.split()
        require(mode=="100644"and t=="blob","unexpected original mode")
        data=(ROOT.parent/name).read_bytes()
        require(oid(data)==obj,"registration material changed")
        allfiles[name]=data
    for path in PROJECT.rglob("*"):
        if not path.is_file():continue
        require(not path.is_symlink(),"expected real evidence file")
        name="fkc102/"+path.relative_to(PROJECT).as_posix()
        require(name not in allfiles,"older file shadowed")
        if name=="fkc102/SHA256SUMS.txt":continue
        new[name]=path.read_bytes()
    expected={"RESULTS.md","RESULTS_KO.md","RESUME_HANDOFF.md","results/confirmatory_observed_cost.json",
        "results/confirmatory_archive_receipts.json","results/confirmatory_resource_and_scope.json",
        "results/confirmatory_verification.json","retrospective/accounting.json","retrospective/development.json"}
    require(set(new)=={"fkc102/"+n for n in expected},"incomplete or foreign results")
    verdict=json.loads(new["fkc102/results/confirmatory_verification.json"])
    require(verdict["status"]=="PASSED" and verdict["complete"]and len(verdict["lineages"])==6,"no cohort verdict")
    seals=json.loads(new["fkc102/results/confirmatory_archive_receipts.json"])
    for s,kind,file,r in pairs():
        n=r["name"]
        named="fkc102/results/"+n
        require(n in NAMES and named not in new and named not in allfiles,"duplicate")
        a,=[a for a in seals if a["seeds"]==[s]]
        if kind=="raw":require({k:a[k]for k in r}==r,"changed receipt")
        else:require(a["proof_receipt"]==r,"changed reproof")
        body=logical(file.parent/n,r,kind,"confirmatory",s)
        with ZipFile(BytesIO(body))as z:
            require(len(z.namelist())==len(r["members"]) and all(
                pack.hashof(z.read(u))==h for u,h in r["members"].items()),"changed member")
            if kind=="proof":
                embedded=json.loads(z.read(f"confirmatory-reports/{s}.json"))
                require(embedded==next(x for x in verdict["lineages"]if x["seed"]==s),"wrong report")
        new[named]=j.read(n)
        require(pack.card(new[named])=={k:r[k]for k in ("bytes","sha256")},"drift")
    require({Path(n).name for n in new if n.endswith(".zip")}==NAMES,"missing envelope")
    allfiles.update(new)
    sums="".join(pack.hashof(data)+"  "+n+"\n"for n,data in sorted(allfiles.items())).encode()
    put_atomic(PROJECT/"SHA256SUMS.txt",sums)
    new["fkc102/SHA256SUMS.txt"]=sums;allfiles.update(new)
    require(sum(map(len,allfiles.values()))<=TREE_LIMIT,"archive guard")
    return new,allfiles

def assemble(lock,title):
    new,allfiles=files(lock);j=journal()
    q=check(HOME)
    added=sum(len(b)for name,b in new.items()if not name.endswith(".zip"))
    require(q["remaining"]["git"]>=added+1550000,"index/trees margin")
    require(q["free"]>=180000000+added+1550000,"do not spend reserve")
    ident=[git("config","user."+k).decode().strip()for k in ("name","email")]
    require(all(ident)and title.startswith("FKC-102:"),"identity or commit title")
    final,tree=j.assemble(lock,new,title,ident)
    verify(final,tree,allfiles,lock)
def verify(final,tree,allfiles,lock):
    j=journal()
    require(j.inspect("HEAD")==final and j.inspect(final+"^{tree}")==tree and
            j.inspect(final+"^")==lock and j.inspect(final+":protomind_core")==
            "dd1e3f572f408dff9a76d6fb5723de435820b9b5","lost immutable ancestry")
    require(j.git("diff","--name-only",BASE,final,"--",".",":(exclude)fkc102")==b"","old stage changed")
    require(not git("status","--porcelain")and parent()==lock,"source dirtied")
    cards={}
    for rec in j.git("ls-tree","-rz",final,"--","fkc102").decode().split("\0")[:-1]:
        fields,name=rec.split("\t");mode,t,obj=fields.split();b=j.git("cat-file","blob",obj)
        require(mode=="100644"and t=="blob"and oid(b)==obj and allfiles[name]==b,"wrong committed bytes")
        if Path(name).name in NAMES:
            require(obj==j.inspect(j.ref(Path(name).name)),"committed a different object")
        cards[name]={**pack.card(b),"git_blob":obj}
    require(set(cards)==set(allfiles),"missing")
    out=pack.canon(dict(branch=BRANCH,commit=final,tree=tree,phase="fkc102",stage="final",files=cards))
    put_atomic(HOME/"final-frozen.json",out)
    print("PERSISTENT",check(HOME))
    print(final);print(tree);print("final-frozen.json",len(out),pack.hashof(out),len(cards))

if __name__=="__main__":assemble(sys.argv[1],sys.argv[2])
