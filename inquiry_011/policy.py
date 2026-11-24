"""Replay one learner, then choose a scoped target program on independent evidence."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_010.core import Learner, fitted, predict, raw_masks, logprob
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import prior
    Learner,fitted,predict,raw_masks,logprob=(prior.Learner,prior.fitted,prior.predict,prior.raw_masks,prior.logprob)


def outcome_gain(grid, raw, xs, bits):
    return sum(logprob(grid[x],y)-logprob(raw[x],y) for x,y in zip(xs,bits))/len(xs)


class Session:
    def __init__(self,live,config):
        self.fit=Learner("DAG-REUSE",live,config["source_gates"])
        self.c=config
        self.sealed=False
        self.old=None
        self.grids={}
        self.routes={}
        self.evidence={}
        self.support={}
        self.refit={}

    def save(self):
        self.old=deepcopy((self.fit.registry,self.fit.models,self.fit.raw))
        return {"base_versions":{a:m["version"] for a,m in self.old[0].items()}}

    def candidate_lock(self, action):
        old_registry, old_models, raw=self.old
        base=old_models[action]
        new=self.fit.registry
        dependencies=[f for f in base["features"] if f[0]=="c"]
        grids={"RAW":[predict(raw[action],{},x) for x in range(64)]}
        if dependencies:
            grids["ARCHIVE"]=[predict(base,old_registry,x) for x in range(64)]
        if dependencies and all(f[1] in new for f in dependencies):
            remapped={**base,"features":tuple(("c",a,new[a]["version"]) if kind=="c" else (kind,a,rev)
                                             for kind,a,rev in base["features"])}
            grids["REMAP"]=[predict(remapped,new,x) for x in range(64)]
        self.grids[action]=grids
        self.evidence[action]=[]
        return {"action":action,"grids":grids,"old_dependencies":dependencies,
                "new_versions":{a:e["version"] for a,e in new.items()}}

    def receive(self,action,block,contexts,bits):
        if any(x not in self.fit.live for x in contexts) or len(contexts)!=len(bits):
            raise ValueError("guard received an invalid context")
        g=self.grids[action]
        gains={a:outcome_gain(q,g["RAW"],contexts,bits) for a,q in g.items() if a!="RAW"}
        self.evidence[action].extend(zip(contexts,bits))
        if block=="screen":
            self.routes[action]=max(gains,key=gains.get) if gains and max(gains.values()) >= self.c["screen_margin"] else "RAW"
            return {"stage":"screen","candidates":gains,"selected":self.routes[action]}
        current=self.routes[action]
        keep=current!="RAW" and gains[current]>=self.c["verify_margin"]
        self.routes[action]=current if keep else "RAW"
        self.refit[action]=fitted(self.evidence[action],raw_masks(3),{})[0]
        return {"stage":"verify","candidates":gains,"tested":current,"selected":self.routes[action],
                "verdict":"APPROVE_FOR_TARGET" if keep else "ABSTAIN"}

    def readout(self, contexts):
        if set(self.refit)!={2,3}:
            raise ValueError("validation incomplete")
        self.sealed=True
        result={}
        for a,g in self.grids.items():
            variants={name:[g.get(mode,g["RAW"])[x] for x in contexts] for name,mode in
                      (("raw_quarantine","RAW"),("archive_always","ARCHIVE"),("remap_always","REMAP"),
                       ("validated",self.routes[a]))}
            variants["raw_refit"]=[predict(self.refit[a],{},x) for x in contexts]
            result[a]={"variants":variants,"chosen":self.routes[a],"eligible":list(g)}
        return result


def worker():
    s=None
    start=time.process_time()
    for line in sys.stdin:
        args=json.loads(line); op=args.pop("op")
        if op=="finish":
            print(json.dumps({"cpu_seconds":time.process_time()-start}),flush=True)
            return
        if s is not None and s.sealed:
            raise ValueError("readout closed the wire")
        if op=="init":
            s=Session(**args); result={"concepts":0}
        elif op in ("save","candidate_lock","receive","readout"):
            result=getattr(s,op)(**args)
        elif op in ("begin","batch","observe","freeze","close"):
            result=getattr(s.fit,op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    worker()
