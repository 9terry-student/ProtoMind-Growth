
"""Read-only use of the pinned Inquiry-016 residual-scope expert."""
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/payload","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check, encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
from inquiry_010.core import RAW,fitted,predict,raw_masks,logprob
from inquiry_016.policy import PREDS_1BIT,PREDS_2BIT,clamp,fit_residual_scope

source=None


def estimate(rows,width):
    model=fitted(rows,raw_masks(width),{})[0]
    return [predict(model,{},x) for x in range(64)]


def handle(op,r):
    global source
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/repo/wdg_c8/native.py").exists()
              and len(Path("/proc/net/route").read_text().splitlines())==1,"role separation")
        return os.readlink("/proc/self/ns/mnt")
    if op=="source_fit":
        source={"grid":estimate(r["rows"],2),"rows":r["rows"]}
        return {"learned_sha256":sha256(encode(source)).hexdigest(),"archive_grid":source["grid"]}
    if op=="adapt":
        obs=r["rows"]
        rng=Random(r["seed"])
        real=source["grid"]
        scrambled=real.copy()
        rng.shuffle(scrambled)
        null=clamp((sum(y for _,y in obs)+2)/(len(obs)+4))
        null_ll=sum(logprob(null,y) for _,y in obs)
        old_ll=sum(logprob(clamp(real[x]),y) for x,y in obs)
        preds,memo={},{}
        basis=[[(x>>i)&1 for x in range(64)] for i in range(6)]
        # Only publicly observed input bit columns. No latent concept labels.
        probes=[PREDS_1BIT,PREDS_1BIT+PREDS_2BIT]
        controls={"full":{"ARCHIVE":real},"discard":{"ARCHIVE":real} if old_ll>=null_ll else {},
                  "presence":{"ARCHIVE":[.5]*64},"shuffled_fit":{"ARCHIVE":scrambled}}
        for arm,bank in controls.items():
            plist=probes[1]
            preds[arm],memo[arm]=fit_residual_scope(obs,plist,bank,basis,True)
        props=memo["full"]
        p=preds["full"].copy()
        if props:
            mask=dict(probes[1])[props["predicate"]]
            for x in range(64):
                branch=props["exception_rescue"] if mask[x] else props["valid_base"]
                if branch=="ARCHIVE":
                    p[x]=scrambled[x]
                elif branch=="NEG_ARCHIVE":
                    p[x]=1-scrambled[x]
        preds["same_scope_shuffled"]=p
        preds["same_scope_old_global"]=real
        preds["current_native_raw"]=estimate(obs,3)
        preds["raw_full_replay"]=estimate(source["rows"]+obs,3)
        return {"preds":preds,"metadata":memo,"old_ll":old_ll,"null_ll":null_ll,"global_failure":old_ll<null_ll,
                "snapshot":{"archive":real,"adapt":obs,"source_rows":source["rows"],"fitted_scope":props,
                            "scrambled":scrambled}}
    raise ValueError(op)


for line in sys.stdin.buffer:
    try:
        req=json.loads(line);op=req.pop("op")
        audit_core_ingress(req)
        ans={"value":handle(op,req),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        ans={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(ans)+b"\n")
