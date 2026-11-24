"""Minimal native GrowthCore bridge; no evaluator modules mounted."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import pickle
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/payload","/deps","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check,digest,encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
import numpy as np
from p18_wdg02_h007.core import GrowthCore

models={}
def state():
    result={}
    for k,m in models.items():
        desc=m.export()
        desc.pop("runtime_token",None)
        result[k]=desc
    n=models["GROWTH_FULL"]
    return {"revision":len(n.rows["C"]),"models":result,"rng":digest(rng.bit_generator.state)}

for incoming in sys.stdin.buffer:
    try:
        r=json.loads(incoming); op=r.pop("operation"); audit_core_ingress(r)
        if op=="init":
            bounds=json.loads(Path("/prior").read_bytes())
            models={k:GrowthCore(r["seed"],k,bounds,arm=k) for k in ("GROWTH_FULL","GROWTH_BLOCK")}
            rng=np.random.default_rng(r["seed"]+77)
            check(all(importlib.util.find_spec(name) is None for name in (
                "p18_wdg02_h007.world","p18_wdg02_h007.evaluator")) and not Path("/vault").exists()
                  and len(Path("/proc/net/route").read_text().splitlines())==1 and sys.flags.isolated,
                  "native worker not isolated")
            value=state()
        elif op=="source":
            for m in models.values():
                m.learn_source(r["phase"],r["rows"])
            value=state()
        elif op=="begin":
            for m in models.values(): m.start_target()
            value=state()
        elif op=="question":
            m=models["GROWTH_FULL"]
            sel,origin=m.choose_menu_query(r["xs"],rng,q_mode="STRUCT_GUIDED_Q")
            value={"selected":list(sel),"origin":origin,
                   "candidates":{a:v.tolist() for a,v in dict(zip(("structured","static"),m.predict_competing(r["xs"]))).items()}}
        elif op=="observe":
            for m in models.values():m.observe_target(r["row"],next_x=r["next_x"])
            value=state()
        elif op=="forecast":
            value={k:m.predict(r["xs"]).tolist() for k,m in models.items()}
            value["SAME_STATE_REMOVE_NODE"]=models["GROWTH_FULL"].predict(r["xs"],ablate="REMOVE_NODE").tolist()
        elif op=="save":
            blob=pickle.dumps((models,rng),protocol=5)
            with Path("/export/state.pkl").open("xb") as f:f.write(blob)
            value={"sha256":sha256(blob).hexdigest(),"bytes":len(blob),"state_sha256":digest(state())}
        elif op=="restore":
            blob=Path("/incoming/state.bin").read_bytes()
            check(sha256(blob).hexdigest()==r["sha"],"checkpoint SHA mismatch")
            models,rng=pickle.loads(blob)
            value=state()
        else:raise ValueError("unknown operation")
        out={"result":value,"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        out={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(out)+b"\n")
