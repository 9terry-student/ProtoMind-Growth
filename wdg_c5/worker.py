"""Frozen H007 bridge: same-state interventions and restorable learner egress."""
from contextlib import contextmanager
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
import torch
from p18_wdg02_h007.core import GrowthCore
from p18_wdg02_h007.rivals import NeuralRival
torch.set_num_threads(1)

models={}

def state(full=True):
    trace={}
    for arm,m in models.items():
        if isinstance(m,GrowthCore):
            x=m.export()
            x.pop("runtime_token",None)
            x.update(params=m.total_param_count(),
                     base_sha256=digest({k:getattr(m,"base_"+k).export() for k in "ABC"}))
        else:
            x={"params":sum(t.numel() for t in m.net.parameters()), "steps":m.updates,
               "weights_sha256":sha256(b"".join(p.detach().numpy().tobytes() for p in m.net.state_dict().values())).hexdigest()}
        x["history_sha256"]=digest(m.rows)
        trace[arm]=x if full else digest(x)
    return {"revision":len(models["GROWTH_FULL"].rows["C"]),"models":trace,
            "query_rng_sha256":digest(rng.bit_generator.state),
            "torch_rng_sha256":sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()}

@contextmanager
def mute_transfer(model):
    saved=model.use_transferred_struct
    model.use_transferred_struct=False
    try:
        yield
    finally:
        model.use_transferred_struct=saved

def forecast(xs):
    g=models["GROWTH_FULL"]
    before=state(False)
    res={k:m.predict(xs).tolist() for k,m in models.items()}
    res["SAME_STATE_REMOVE_NODE"]=g.predict(xs,ablate="REMOVE_NODE").tolist()
    res["SHAM"]=g.predict(xs,ablate="SEVER_UNRELATED_EDGE").tolist()
    with mute_transfer(g):
        res["TRANSFER_USE_BLOCK"]=g.predict(xs).tolist()
    check(res["SHAM"]==res["GROWTH_FULL"] and before==state(False),"inference mutated state or sham changed forecast")
    return res

def archives(phase,xs):
    m=models["GROWTH_FULL"]
    p=m._predict_source_A(xs) if phase=="A" else m.base_B.predict(xs)
    return p.tolist()

for line in sys.stdin.buffer:
    try:
        r=json.loads(line);op=r.pop("operation");audit_core_ingress(r)
        if op=="boundary":
            check(sys.flags.isolated and not Path("/vault").exists() and not Path("/mnt/c").exists()
                  and len(Path("/proc/net/route").read_text().splitlines())==1,"isolated role required")
            check(all(importlib.util.find_spec(n) is None for n in (
                  "p18_wdg02_h007.world","p18_wdg02_h007.evaluator","p18_wdg01_h006.world")),"evaluator source in learner")
            x={"filesystem_role_separate":True,"mount":str(Path("/proc/self/ns/mnt").readlink())}
        elif op=="init":
            bounds=json.loads(Path("/prior").read_bytes())
            seed=r["seed"]
            rng=np.random.default_rng(seed+77)
            torch.manual_seed(seed)
            models={}
            for a in r["arms"]:
                if a=="PRETRAINED_NEURAL":
                    models[a]=NeuralRival(seed,a,a)
                else:
                    models[a]=GrowthCore(seed,a,bounds,arm="GROWTH_BLOCK" if a=="FRESH_CORE" else a)
            x=state()
        elif op=="source":
            m=models[r["arm"]]
            m.learn_source(r["phase"],r["rows"])
            x=state(False)
        elif op=="begin":
            for m in models.values():
                m.start_target()
            x=state()
        elif op=="forecast":
            x=forecast(r["xs"])
        elif op=="archives":
            x=archives(r["phase"],r["xs"])
        elif op=="question":
            n=models["GROWTH_FULL"]
            a,origin=n.choose_menu_query(r["xs"],rng,q_mode="STRUCT_GUIDED_Q")
            q=n.predict_competing(r["xs"])
            x={"choice":list(a),"origin":origin,"structured":q[0].tolist(),"static":q[1].tolist()}
        elif op=="observe":
            for m in models.values():
                m.observe_target(r["row"],next_x=r["next_x"])
            x=state()
        elif op=="state":
            x=state()
        elif op=="export":
            name=r["name"]
            check(name.isascii() and name.replace("_","").isalnum(),"unsafe checkpoint file name")
            blob=pickle.dumps((models,rng,torch.get_rng_state().numpy()),protocol=5)
            with (Path("/export")/(name+".pkl")).open("xb") as out:
                out.write(blob)
            x={"sha256":sha256(blob).hexdigest(),"bytes":len(blob),"state_sha256":digest(state())}
        elif op=="restore":
            blob=Path("/incoming/state.bin").read_bytes()
            check(sha256(blob).hexdigest()==r["sha"],"checkpoint SHA mismatch")
            saved=pickle.loads(blob)
            models,rng=saved[:2]
            if len(saved)==3:
                torch.set_rng_state(torch.as_tensor(saved[2].copy()))
            else:
                torch.manual_seed(0)  # v4 Ridge had no Torch state or optimizer; a deterministic unused lane.
            x=state()
        else:
            raise ValueError("unknown native operation")
        result={"result":x,"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        result={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(result)+b"\n")
