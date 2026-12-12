"""Pin immutable Git-only envelope refs and canonical full archive identities."""
from pathlib import Path
from .retention import journal,HOME,pairs
from . import pack
from .escrow import require,oid
from .archive import put_atomic
from .source import git,BRANCH
import json,sys

def manifest(flag):
    require(flag in ("acquisitions","replays"),"inventory type")
    chosen="raw"if flag=="acquisitions"else "proof"
    j=journal();lock=git("rev-parse","HEAD").decode().strip()
    require(j.inspect("HEAD")==lock,"do not move previous seal")
    entries=[]
    for s,kind,f,r in pairs():
        if kind!=chosen:continue
        name=r["name"];tag=j.ref(name);obj=j.inspect(tag);b=j.read(name);x,_=pack.components(b)
        require(x["seed"]==s and x["cohort"]=="confirmatory"and x["arms"]==list("WMJ")and x["kind"]==kind and
            x["logical_zip"]==r["logical_zip"]and x["logical_zip"]["bytes"]>0 and
            r["members"]=={a["name"]:a["member"]["sha256"]for a in x["members"]}and oid(b)==obj and
            pack.card(b)=={k:r[k]for k in ("bytes","sha256")},"alteration")
        files=[dict(name=str(f.relative_to(HOME)),**pack.card(f.read_bytes())),
               dict(name=str((f.parent/name).relative_to(HOME)),**pack.card(b),ref=tag,git_blob=obj,
                    stage_path="fkc102/results/"+name)]
        state="SEALED_ACTOR_ORIGINAL"
        if kind=="proof":
            report=HOME/"confirmatory-reports"/f"{s}.json"
            data=report.read_bytes()
            require(pack.card(data)==x["members"][0]["member"],"changed report")
            require(json.loads(data)["binding"]==json.loads((HOME/"confirmatory-pack"/f"{s}.json").read_bytes()),
                   "changed acquisition receipt")
            files.append(dict(name=str(report.relative_to(HOME)),**pack.card(data)))
            state=json.loads(data)["status"]
        entries.append(dict(seed=s,evidence_status=state,logical_zip=x["logical_zip"],decoded=x["decoded"],files=files))
    if not entries:return
    z=pack.canon(dict(phase=102,kind=flag,cohort="confirmatory",arms=list("WMJ"),entries=entries,
                       git_dir="retention.git",branch=BRANCH,anchor=lock))
    name=flag+"-"+"-".join(str(x["seed"])for x in entries)+".json"
    put_atomic(HOME/name,z)
    print("../fkc102-machine/"+name,len(z),pack.hashof(z),len(entries))
if __name__=="__main__":manifest(sys.argv[1])
