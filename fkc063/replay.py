"""Authenticated per-block cache of successful unchanged mathematical replay."""
import gzip,json
from pathlib import Path
from time import process_time

from fkc046.run import blob
from fkc047.observe import digest
from fkc047.run import load
from fkc053.verify import need
from fkc054.run import checksum,validate_checkpoint
from fkc055.verify import check as native_check


def attest(folder,ident,p,end,prev,tape,dest):
    stem=folder/f"shared-P{end:02d}"
    a,b=(Path(str(stem)+f".{k}.json.gz") for k in ("checkpoint","trace"))
    if not a.is_file() or not b.is_file():raise ValueError("missing exact atomic tape")
    z,w=checksum(a),checksum(b)
    nonce={"input_state_digest":prev["state_digest"],"input_side_digest":prev["side_digest"],
           "input_roles_digest":digest(tape),"checkpoint_sha256":z,"trace_sha256":w,
           "plan_digest":digest(p),"identity":ident,"period":end,"schema":"FKC063_NATIVE_REPLAY_1"}
    rpath=dest/f"verified-P{end:02d}.json.gz"
    if rpath.exists():
        r=json.loads(gzip.decompress(rpath.read_bytes()))
        data=r["verified"]
        need(nonce==r["binding"] and digest(data)==r["verified_sha256"],"replay record has a different exact input")
        cp=load(a);t=load(b);validate_checkpoint(cp,ident,"shared",prev["end_period"],end)
        need(cp["trace_sha256"]==w and r["result_state_digest"]==cp["state_digest"]
             and t["engine"]=="shared","changed sealed native replay inputs")
        return cp,t,*data,r["worker_cpu_s"],checksum(rpath)
    c=process_time()
    cp,t,roles,values,inventory=native_check(folder,ident,p,"shared",end,prev,tape)
    elapsed=process_time()-c
    data=[roles,values,inventory]
    need(json.loads(blob(data))==data,"mathematical replay payload must be losslessly resumable")
    r={"binding":nonce,"verified":data,"verified_sha256":digest(data),"result_state_digest":cp["state_digest"],
       "worker_cpu_s":elapsed}
    dest.mkdir(parents=True,exist_ok=True)
    ready=rpath.with_suffix(".prepared")
    ready.write_bytes(gzip.compress(blob(r),compresslevel=6,mtime=0))
    need(json.loads(gzip.decompress(ready.read_bytes()))==r,"failed atomic verifier checkpoint readback")
    ready.replace(rpath)
    print("native proof block checkpointed",ident["seed"],end,flush=True)
    return cp,t,*data,elapsed,checksum(rpath)
