"""Post hoc R4 revision comparators under identical calibration/adaptation rows."""
import argparse
from dataclasses import replace
from pathlib import Path
import time
import numpy as np
import torch

from ..core import Core, arrays, fit
from ..rivals import Neural, nn
from ..study import Evaluator, atomic, online, score
from ..audit import read


def neural_checkpoint(seed, cfg, name, checkpoint_path, rows):
    width,steps=cfg
    model=Neural(seed,modular=name!="REPLAY_NEURAL",width=width,steps=steps)
    for stage in "ABCD":
        model.heads[stage]=nn.Sequential(nn.Linear(width+6*model.modular,width//2),
                                         nn.Tanh(),nn.Linear(width//2,2))
    sealed=read(checkpoint_path)
    model.shared.load_state_dict({k:torch.tensor(v) for k,v in sealed["shared"].items()})
    model.heads.load_state_dict({k:torch.tensor(v) for k,v in sealed["heads"].items()})
    model.rows=dict(rows)
    return model


def run_world(seed, path, output, proto):
    ev=Evaluator(output/f"{seed}_EXCHANGE.jsonl")
    try:
        ev.call("open",family="R4",seed=seed)
        c=ev.call("stage",stage="C_AFTER",key=71,n=24)["rows"]
        d=ev.call("stage",stage="D_AFTER",key=72,n=20)["rows"]
        ho=ev.call("holdout",stage="D_AFTER",n=80,seed_key=73,key="D_AFTER")["inputs"]
        baseline=Core.restore(read(path/"RECURSIVE_FULL.json"))
        static=Core.restore(read(path/"STATIC_WITH_REVISION_selective_revision.json"))
        fixed_no_revision=Core.restore(read(path/"STATIC_WITH_REVISION.json"))
        selective=Core.restore(read(path/"RECURSIVE_FULL_selective_revision.json"))
        nodes_changed=static.nodes["C.0"].version>1
        if nodes_changed:
            x,a,y=arrays(d)
            node=static.nodes["D.0"]
            base=static.base(x,a)
            old=np.asarray(node.coef)
            coef=old + fit(base,y[:,0]-base@old,.40)
            static.nodes["D.0"]=replace(node,version=node.version+1,coef=coef.tolist())
        arms={}
        for name,learner in (("RECURSIVE_UNREVISED",baseline),("RECURSIVE_SELECTIVE",selective),
                  ("STATIC_UNREVISED",fixed_no_revision),("STATIC_LOCAL_D_REFIT",static)):
            predictor=lambda x,a:learner.predict("D",x,a)
            arms[name]=score(ev,"D_AFTER",predictor,ho,learner) | online(ev,name,predictor,baseline.step_predict,5,stage="D_AFTER",hold=lambda x:learner.should_hold("D",x))
        for name,cfg in proto["rivals"].items():
            model=neural_checkpoint(seed,cfg,name,path/(name+".json"),baseline.rows)
            predictor=lambda x,a:model.predict("D",x,a)
            old=name+"_UNREVISED"
            arms[old]=score(ev,"D_AFTER",predictor,ho) | online(ev,old,predictor,baseline.step_predict,5,stage="D_AFTER")
            x,a,y=arrays(c)
            xx,aa,yy=arrays(baseline.rows["C"])
            before=((model.predict("C",xx,aa)[:,0]-yy[:,0])**2).mean()
            now=((model.predict("C",x,a)[:,0]-y[:,0])**2).mean()
            t=time.process_time()
            fired=bool(now>max(.015,2.5*before))
            if fired:
                model.learn("C",baseline.rows["C"]+c)
                model.learn("D",d)
            updated=name+"_REFIT"
            atomic(output/f"{seed}_{updated}.json",model.state())
            arms[updated]=score(ev,"D_AFTER",predictor,ho) | online(ev,updated,predictor,baseline.step_predict,5,stage="D_AFTER") | {"detected":fired,"fit_cpu_s":time.process_time()-t}
        return {"seed":seed,"static_detector_fired":nodes_changed,"arms":arms}
    finally:
        ev.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase3",type=Path)
    p.add_argument("protocol",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    results=[]
    for path in sorted(a.phase3.glob("R4_*.json")):
        rec=read(path)
        results.append(run_world(rec["result"]["seed"],path.parent/rec["attempt"],a.out,read(a.protocol)))
    atomic(a.out/"REVISION_CONTROLS.json",results)
    print("Revised checkpoints tested on",len(results),"R4 worlds")


if __name__=="__main__":
    main()
