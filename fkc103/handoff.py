"""Build immutable identity cards for the separate owner-only preservation lane."""
import json,sys
from pathlib import Path
from . import pack
from .source import git,BRANCH,ARMS,schedule,ROOT
from .retention import HOME
from .archive import put_atomic
from .capacity import check

def require(cond,msg):
    if not cond:raise ValueError(msg)

def filecard(x):
    require(x.is_file()and not x.is_symlink(),"missing regular file")
    return dict(name=str(x.relative_to(HOME)),**pack.card(x.read_bytes()))

def manifest(c,flag):
    require(flag in ("acquisitions","replays"),"inventory type")
    kind="raw"if flag=="acquisitions"else "proof";check(HOME)
    lock=git("rev-parse","HEAD").decode().strip()
    entries=[]
    for s in schedule(c)["seeds"]:
        f=HOME/(c+"-pack")/f"{s}.json"if kind=="raw"else HOME/f"FKC-103_{c}_{s}_reproof.json"
        if not f.exists():continue
        r=json.loads(f.read_bytes());loc=f.parent/r["name"]
        expect=f"{c}_{s}.zip"if kind=="raw"else f"FKC-103_{c}_{s}_reproof.zip"
        require(loc.name==r["name"]==expect,"unexpected name")
        b=loc.read_bytes();x,_=pack.components(b)
        require(x["seed"]==s and x["cohort"]==c and x["arms"]==list(ARMS)and x["kind"]==kind and
            x["logical_zip"]==r["logical_zip"]and x["logical_zip"]["bytes"]>0 and
            r["members"]=={a["name"]:a["member"]["sha256"]for a in x["members"]}and
            pack.card(b)=={k:r[k]for k in ("bytes","sha256")},"altered seal")
        files=[filecard(f),filecard(loc)]
        state="SEALED_ACTOR_ORIGINAL"
        if kind=="proof":
            report=HOME/(c+"-reports")/f"{s}.json";data=report.read_bytes()
            require(pack.card(data)==x["members"][0]["member"],"changed report")
            require(json.loads(data)["binding"]==json.loads((HOME/(c+"-pack")/f"{s}.json").read_bytes()),
                   "changed acquisition receipt")
            files.append(filecard(report));state=json.loads(data)["status"]
        entries.append(dict(seed=s,evidence_status=state,logical_zip=x["logical_zip"],decoded=x["decoded"],files=files))
    require(entries,"no seals in context")
    z=pack.canon(dict(phase=103,kind=flag,cohort=c,arms=list(ARMS),entries=entries,
                       branch=BRANCH,anchor=lock))
    name=c+"-"+flag+"-"+"-".join(str(x["seed"])for x in entries)+".json"
    put_atomic(HOME/name,z)
    print("../fkc103-machine/"+name,len(z),pack.hashof(z),len(entries))

def frozen(phase):
    require(phase in ("lock","final"),"invalid freeze")
    head=git("rev-parse","HEAD").decode().strip();cards={}
    require(git("branch","--show-current").decode().strip()==BRANCH and not git("status","--porcelain"),"dirty")
    tree=git("rev-parse","HEAD^{tree}").decode().strip()
    for rec in git("ls-tree","-rz",head,"--","fkc103").decode().split("\0")[:-1]:
        typed,name=rec.split("\t");mode,t,obj=typed.split()
        b=git("cat-file","blob",obj)
        require(mode=="100644"and t=="blob" and (ROOT.parent/name).read_bytes()==b,"unsealed bytes")
        cards[name]={**pack.card(b),"git_blob":obj}
    out=pack.canon(dict(branch=BRANCH,commit=head,tree=tree,phase="fkc103",stage=phase,files=cards))
    name=phase+"-frozen.json";check(HOME,len(out));put_atomic(HOME/name,out)
    print(head,tree,len(cards),sum(c["bytes"]for c in cards.values()))
    print(name,len(out),pack.hashof(out),check(HOME))

if __name__=="__main__":
    if len(sys.argv)==2:frozen(sys.argv[1])
    else:manifest(*sys.argv[1:])
