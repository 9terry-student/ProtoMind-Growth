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
    require(flag=="acquisitions","inventory type")
    kind="raw";check(HOME)
    lock=git("rev-parse","HEAD").decode().strip()
    entries=[];complete=[]
    for s in schedule(c)["seeds"]:
        if not (HOME/(c+"-pack")/f"{s}_{ARMS[-1]}.json").exists():continue
        for i,m in enumerate(ARMS,1):
            f=HOME/(c+"-pack")/f"{s}_{m}.json"
            r=json.loads(f.read_bytes());loc=f.parent/r["name"]
            expect=f"{c}_{s}_{m}.zip"
            require(loc.name==r["name"]==expect,"unexpected name")
            b=loc.read_bytes();x,_=pack.components(b)
            seal=HOME/c/str(s)/(m+".seal")
            require(x["seed"]==s and x["cohort"]==c and x["arms"]==[m]and x["kind"]==kind and
                x["logical_zip"]==r["logical_zip"]and x["logical_zip"]["bytes"]>0 and
                r["members"]=={str(s)+"/"+m+".json.gz":x["members"][0]["member"]["sha256"]} and
                x["members"][0]["member"]==json.loads(seal.read_bytes())and
                pack.card(b)=={k:r[k]for k in ("bytes","sha256")},"altered seal")
            entries.append(dict(seed=s,arm=m,ordinal=i,evidence_status="SEALED_ACTOR_ORIGINAL",logical_zip=x["logical_zip"],
                                decoded=x["decoded"],files=[filecard(f),filecard(loc)],raw_seal=filecard(seal)))
        complete.append(s)
    require(entries,"no complete original set in context")
    z=pack.canon(dict(phase=125,kind=flag,cohort=c,arms=list(ARMS),member_roles=schedule(c)["member_roles"],
                       trajectories_per_seed=1,entries=entries,envelope_policy="PER_ARM",branch=BRANCH,anchor=lock))
    name=c+"-"+flag+"-"+"-".join(map(str,complete))+".json"
    put_atomic(HOME/name,z)
    print("../fkc125-machine/"+name,len(z),pack.hashof(z),len(entries))

def frozen(phase):
    require(phase in ("lock","final"),"invalid freeze")
    head=git("rev-parse","HEAD").decode().strip();cards={}
    require(git("branch","--show-current").decode().strip()==BRANCH and not git("status","--porcelain"),"dirty")
    tree=git("rev-parse","HEAD^{tree}").decode().strip()
    for rec in git("ls-tree","-rz",head,"--","fkc125").decode().split("\0")[:-1]:
        typed,name=rec.split("\t");mode,t,obj=typed.split()
        b=git("cat-file","blob",obj)
        require(mode=="100644"and t=="blob" and (ROOT.parent/name).read_bytes()==b,"unsealed bytes")
        cards[name]={**pack.card(b),"git_blob":obj}
    out=pack.canon(dict(branch=BRANCH,commit=head,tree=tree,phase="fkc125",stage=phase,files=cards))
    name=phase+"-frozen.json";check(HOME,len(out));put_atomic(HOME/name,out)
    print(head,tree,len(cards),sum(c["bytes"]for c in cards.values()))
    print(name,len(out),pack.hashof(out),check(HOME))

if __name__=="__main__":
    if len(sys.argv)==2:frozen(sys.argv[1])
    else:manifest(*sys.argv[1:])
