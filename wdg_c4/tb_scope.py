"""Private E2 relation intervention over native numeric transitions."""
import numpy as np

from wdg01a.common import check, digest


class Physics:
    def __init__(self,seed):
        from tools.v1010_world import CrossAxisDynamicsSpec,CrossAxisDynamicsWorld
        self.spec=CrossAxisDynamicsSpec(seed,"E2")
        self.cls=CrossAxisDynamicsWorld
        self.seed=seed

    def episode(self, seed, kind, steps, position):
        rng=np.random.default_rng(seed+27)
        world=self.cls("old",seed,self.spec)
        x=world.reset()
        start=x.tolist()
        actions=rng.integers(5,size=steps).tolist()
        tr=self.transition(seed,kind,position%2)
        previous=-1
        observed=[]
        for t,a in enumerate(actions):
            x=tr(x,a,previous,t)
            observed.append(x.tolist())
            previous=a
        return {"identity":f"episode-{position}","start_obs":start,"actions":actions,"outcomes":observed}

    def transition(self, seed, kind, hidden, exclude=False):
        old=self.cls("old",seed,self.spec)
        null=self.cls("old",seed,self.spec,null_world=True)
        expanded=self.cls("A",seed,self.spec)
        def move(x,a,prev,t):
            base=null.transition(x,a,prev)
            full=old.transition(x,a,prev)
            weight={
                "SUSTAINED":1.,"VISIBLE":np.asarray(x)[...,self.spec.axes[4]]>=0,
                "TIME_SHIFT":float(t<2),"OVERLAP":1.,"DIFFERENT":-.75,
                "ALIASED":1. if hidden else 0.,"NULL":0.,
            }[kind]
            weight=0. if exclude else weight
            other=(expanded.transition(x,a,prev)-full)*np.expand_dims(
                np.asarray(x)[...,self.spec.axes[0]]>=0,-1) if kind=="OVERLAP" else 0
            return (base+(full-base)*np.expand_dims(weight,-1)+other).astype(np.float32)
        return move

    def targets(self, kind, cfg):
        from itertools import product
        h=cfg["horizon"]
        seq=np.asarray(list(product(range(5), repeat=h)))
        axis=int(self.spec.relations["old"]["d"])
        qualified=[]
        probes=[]
        for hidden in (0,1):
            options=[]
            for i in range(cfg["attempts"]):
                seed=self.seed+9200+i*131
                x=self.cls("old",seed,self.spec).reset()
                def all_ends(f):
                    o=np.repeat(x[None],len(seq),axis=0)
                    prev=np.full(len(seq),-1)
                    for t,a in enumerate(seq.T):
                        o=f(o,a,prev,t)
                        prev=a
                    return o
                active=all_ends(self.transition(seed,kind,hidden))
                control=all_ends(self.transition(seed,kind,hidden,True))
                separation=np.abs(active[:,axis,None]-control[:,axis][None,:]).min(axis=1)
                best=int(separation.argmax())
                options.append({"seed":seed,"start_obs":x.tolist(),"axis":axis,"goal":float(active[best,axis]),
                                "horizon":h,"physical":active.tolist(),"map_hash":digest(active.tolist()),
                                "candidate":best,"without_best":float(separation[best]),"hidden_branch":hidden,
                                "without_physics":control.tolist()})
            pick=next((r for r in options if r["without_best"]>=cfg["separation"]),
                      max(options,key=lambda r:r["without_best"]))
            pick["qualified"]=pick["without_best"]>=cfg["separation"]
            pick["candidate_trace"]=[dict(seed=r["seed"],distance=r["without_best"]) for r in options]
            qualified.append(pick)
            for j in (1,3,5):
                seed=pick["seed"]
                state=np.asarray(pick["start_obs"],dtype=np.float32)+np.eye(6,dtype=np.float32)[self.spec.axes[4]]*(j-3)*.17
                prior, action=divmod(self.spec.slot_old-5,5)
                nxt=self.transition(seed,kind,hidden)(state,action,prior,3)
                off=self.transition(seed,kind,hidden,True)(state,action,prior,3)
                probes.append({"fields":{"x":state.tolist(),"prev":int(prior),"action":int(action)},
                               "next":nxt.tolist(),"effect":float(np.linalg.norm(nxt-off))})
        if kind=="ALIASED":
            # Same raw input and known driver history, distinct hidden branch predictions.
            x=np.asarray(qualified[0]["start_obs"])
            seed=qualified[0]["seed"]
            axis_k=self.spec.relations["old"]["k"]
            r=self.spec.relations["old"]
            x[axis_k]=float(r["s_dir"])*min(1.,float(r["th"])+.65)
            p,a=divmod(self.spec.slot_old-5,5)
            a0=self.transition(seed,kind,0)(x,a,p,3)
            a1=self.transition(seed,kind,1)(x,a,p,3)
            check(float(np.linalg.norm(a0-a1))>1e-6,"missing paired alias witness")
            alias={"same_public":{"x":x.tolist(),"action":a,"prev":p},
                   "different_actual":[a0.tolist(),a1.tolist()]}
        else:
            alias=None
        return qualified,probes,seq.tolist(),alias
