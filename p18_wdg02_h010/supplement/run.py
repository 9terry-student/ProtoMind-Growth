"""Reuse scored R4 checkpoints without rerunning their completed development arms."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from ..core import Core
from ..study import Evaluator, atomic, online, score
from ..audit import PKG, read


class CalibrationClient(Evaluator):
    def __init__(self,path):
        self.log=path.open("xb")
        self.proc=subprocess.Popen([sys.executable,"-m","p18_wdg02_h010.supplement.evaluator"],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                    cwd=PKG.parent,encoding="utf-8")
        self.seq=0


def evaluate(world_seed, path, output):
    locked=read(path/"RECURSIVE_FULL_selective_revision.json")
    current=Core.restore(locked)
    historic=Core.restore(locked)
    restored=[]
    for failure in current.failures:
        node=failure["node"]
        from ..core import Concept
        historic.nodes[node["uid"]]=Concept(**(node|{"parents":tuple(node["parents"])}))
        restored.append(node["uid"])
    if "C.0" not in restored:
        return {"seed":world_seed,"status":"NO_STORED_C_FAILURE"}
    result=[]
    ev=CalibrationClient(output/f"{world_seed}_EXCHANGE.jsonl")
    try:
        ev.call("open",family="R4",seed=world_seed)
        menu=ev.call("menu")["inputs"]
        x=np.asarray([v["x"] for v in menu]); a=np.asarray([v["a"] for v in menu])
        old=historic.predict("C",x,a)[:,0]; new=current.predict("C",x,a)[:,0]
        for c_stage,d_stage in (("C","D"),("C_AFTER","D_AFTER")):
            c_inputs=ev.call("holdout",stage=c_stage,n=80,seed_key=1600,key=c_stage)["inputs"]
            d_inputs=ev.call("holdout",stage=d_stage,n=80,seed_key=1601,key=d_stage)["inputs"]
            for policy, choice in (("CONTENT_GUIDED", np.argsort(-abs(old-new),kind="stable")[:5]),
                                   ("UNIFORM",np.random.default_rng(world_seed).choice(24,5,replace=False))):
                ys=[]
                for i in choice.tolist():
                    ev.event("challenge_lock",{"index":i,"old_hypothesis":float(old[i]),"new_hypothesis":float(new[i])},True)
                    ys.append(ev.call("challenge",index=i,stage=c_stage)["y"][0])
                err_old=float(np.mean((old[choice]-ys)**2))
                err_new=float(np.mean((new[choice]-ys)**2))
                reselect=err_old < .9*err_new
                for allow in (False,True):
                    selected=historic if allow and reselect else current
                    name=f"{c_stage}:{policy}:{allow}"
                    csc=score(ev,c_stage,lambda x,a:selected.predict("C",x,a),c_inputs,selected,"C")
                    ds=score(ev,d_stage,lambda x,a:selected.predict("D",x,a),d_inputs,selected,"D")
                    gs=online(ev,name,lambda x,a:selected.predict("D",x,a),selected.step_predict,5,
                              stage=d_stage,hold=lambda x:selected.should_hold("D",x))
                    result.append({"context":c_stage,"policy":policy,"allow_readmit":allow,
                                   "selected_historic":allow and reselect,"query_ids":choice.tolist(),
                                   "old_observed_mse":err_old,"new_observed_mse":err_new,
                                   "c":csc,"d":ds,"goals":gs})
    finally:
        ev.close()
    return {"seed":world_seed,"status":"COMPLETE","restored_ids":restored,"results":result}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase3",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for path in sorted(args.phase3.glob("R4_*.json")):
        rec=read(path)
        rows.append(evaluate(rec["result"]["seed"],path.parent/rec["attempt"],args.out))
    atomic(args.out/"FAILURE_MEMORY.json",rows)
    print("R4 archived failure contexts",sum(r["status"]=="COMPLETE" for r in rows),"of",len(rows))


if __name__=="__main__":
    main()
