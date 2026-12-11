"""Cache exact successful calls to the unchanged native verifier for a disrupted replay."""
import argparse
import json
import os
from pathlib import Path
from sys import version_info
from time import process_time,perf_counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc047.run import load
from fkc053.verify import need
from fkc054.run import checksum,validate_checkpoint
from fkc055.coverage import rebind
from fkc055.source import extend
from fkc055.verify import check as original,source_roles
from .intervene import ARMS,dictionary,install,withdraw
from .run import plan_for,prepare,write
from . import verify as V

SEED=54133
ARCHIVE_SHA="82b37105cadad2175ab448bf3229fe775723d20f931fe6121faa073ff84361ed"


def replay_for(cache,source,receipt):
    ms=receipt["members"]
    cache.mkdir(exist_ok=True,parents=True)
    def checked(folder,ident,plan,engine,end,previous,tape):
        need(ident["seed"]==SEED and ident["cohort"]=="confirmatory" and ident["condition"] in ARMS
             and end in plan["blocks"] and engine=="shared","not the originally interrupted exact replay")
        base=folder/f"{engine}-P{end:02d}"
        cp_path=Path(str(base)+".checkpoint.json.gz")
        trace_path=Path(str(base)+".trace.json.gz")
        a,b=checksum(cp_path),checksum(trace_path)
        need(a==ms[cp_path.relative_to(source).as_posix()] and b==ms[trace_path.relative_to(source).as_posix()],
             "sealed original test pairs have changed")
        ctx={"checkpoint_sha256":a,"trace_sha256":b,"previous_core_sha256":digest(previous["final_checkpoint"]),
             "previous_side_sha256":previous["side_digest"],"previous_state_sha256":previous["state_digest"],
             "source_roles_sha256":digest(tape),"plan_sha256":digest(plan),"identity":ident,"end":end,
             "sha256_of_original_archive":ARCHIVE_SHA,"schema":"FKC058-EXACT-REPLAY-CACHE-1"}
        name=cache/f"{ident['condition']}-P{end:02d}.json"
        if name.exists():
            q=json.loads(name.read_bytes());items=q["verified_native_payload"]
            need(q["context"]==ctx and digest(items)==q["verified_native_payload_sha256"],
                 "checkpointed independent verifier result has changed")
            cp,trace=load(cp_path),load(trace_path)
            validate_checkpoint(cp,ident,engine,previous["end_period"],end)
            need(cp["trace_sha256"]==b and trace["engine"]==engine,"invalid recovered atomic pair")
            return cp,trace,*items
        c,w=process_time(),perf_counter()
        cp,trace,*items=original(folder,ident,plan,engine,end,previous,tape)
        need(json.loads(blob(items))==items,"verified native payload cannot be losslessly checkpointed")
        write(name,{"context":ctx,"verified_native_payload_sha256":digest(items),"verified_native_payload":items,
                    "cpu_s":process_time()-c,"worker_wall_s":perf_counter()-w})
        print("checkpointed integrated original verifier",ident["condition"],end,flush=True)
        return cp,trace,*items
    return checked


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=(*ARMS,"assemble"))
    a.add_argument("source",type=Path);a.add_argument("pack",type=Path);a.add_argument("cache",type=Path)
    a.add_argument("output",type=Path,nargs="?");p=a.parse_args()
    if version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0":
        a.error("Python 3.13 and PYTHONHASHSEED=0 required")
    rp=json.loads((p.pack/f"{SEED}.json").read_bytes())
    need(rp["seed"]==SEED and rp["cohort"]=="confirmatory" and rp["sha256"]==ARCHIVE_SHA
         and checksum(p.pack/rp["name"])==ARCHIVE_SHA,"not the exact preserved raw archive")
    plan=plan_for("confirmatory")
    checking=replay_for(p.cache,p.source,rp)
    if p.mode=="assemble":
        if p.output is None:
            a.error("supply exact finished verification output path")
        c,w=process_time(),perf_counter()
        row=rebind(V.assess,check=checking)(p.source,plan,SEED)
        z=V.summary(plan,[row])
        refs=[json.loads((p.cache/f"{arm}-P{q:02d}.json").read_bytes()) for arm in ARMS for q in plan["blocks"]]
        z.update(verifier_cpu_s=sum(x["cpu_s"] for x in refs)+process_time()-c,verifier_wall_s=perf_counter()-w,
                 replay_cache_verified_calls=len(refs),sum_replayed_block_worker_wall_s=sum(x["worker_wall_s"] for x in refs),
                 recovery_scope="unchanged verifier linked to exact replay checkpoints; interrupted verification CPU excluded")
        with p.output.open("xb") as f:f.write(blob(z)+b"\n")
        print({k:x for k,x in z.items() if k!="lineages"},flush=True)
        return
    if p.output is not None:
        a.error("the branch replay writes only its authenticated proof checkpoints")
    old,m=prepare(plan,SEED)
    src=extend(old,plan);supply=dictionary(m["pairs"],p.mode)
    previous=install(src,supply)
    V.audit_install(src,previous,supply)
    tape=source_roles(old)
    ident={"cohort":"confirmatory","seed":SEED,"plan_digest":digest(plan),"fkc057_anchor_sha256":m["anchor_sha256"],
           "input_digest":digest(m),"condition":p.mode}
    for j,end in enumerate(plan["blocks"]):
        cp,trace,tape,rs,_=checking(p.source/str(SEED)/p.mode,ident,plan,"shared",end,previous,tape)
        previous=cp
        if j==0:
            previous,rec=withdraw(cp,supply)
            V.audit_withdraw(cp,previous,supply,rec)


if __name__=="__main__":
    main()
