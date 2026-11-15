"""Evaluator only. No learner or planner imports this module."""
from itertools import product
import numpy as np
from track_b_origin.representation import initial, advance
from track_b_v05.environment import Episode

class World:
    def __init__(self, kind, seed):
        self.kind=kind; self.seed=seed; self.rng=np.random.default_rng(seed)
    def reset(self):
        self.obs=self.rng.uniform(-.8,.8,6).astype(np.float32);self.prev=-1
        return self.obs.copy()
    def step(self, action):
        self.obs=self.transition(self.obs,np.asarray(action),np.asarray(self.prev))
        self.prev=action
        return self.obs.copy()
    def transition(self, obs, action, prev):
        x,y,z,u,v,w=np.moveaxis(obs,-1,0)
        offset=np.asarray((.68,.58,-.68,-.48,.23))[action]
        gain=-1. if self.kind=='reverse' else .55 if self.kind=='shift' else 1.
        old=(prev==0)*(action==2)*np.maximum(x,0)*gain
        first=(prev==1)*(action==3)*np.maximum(x+.3,0)
        second=(prev==3)*(action==4)*np.maximum(u,0)
        use_a=self.kind in ('A','AB','reverse')
        use_b=self.kind in ('B','AB','reverse')
        return np.stack((x,.35*y+offset+.20*np.sin(7*x),
            .16*z+np.where(action==2,.10,-.25)+1.70*old+use_b*1.6*second,
            .32*u+.22*np.sin(7*x+action)+use_a*1.3*first,
            .22*v+offset*x,.38*w+.24*np.cos(6*x-action)),axis=-1).astype(np.float32)

KINDS=('old','shift','A','B','AB','reverse')
SCHEDULE=(('old',8),('shift',16),('A',16),('B',16),('AB',16),('reverse',16),('old',16))

def collect(kind,seed,index,length=12):
    env=World(kind,seed);start=history=initial(env.reset())
    rng=np.random.default_rng(seed+97);actions=rng.integers(5,size=length);out=[]
    for a in actions:out.append(env.step(int(a)))
    return Episode(f'e/{index}',start,actions,np.stack(out))

def sequences(horizon):return np.asarray(list(product(range(5),repeat=horizon)),dtype=np.int64)

def oracle(world,start,horizon,axis,goal):
    seq=sequences(horizon);obs=np.repeat(start[None,:6],len(seq),axis=0);prev=np.full(len(seq),-1)
    for a in seq.T:obs=world.transition(obs,a,prev);prev=a
    loss=np.abs(obs[:,axis]-goal)
    return dict(best=float(loss.min()),fraction=float(np.mean(loss<=.12)),
        span=float(np.ptp(obs[:,axis])),optimal_actions=seq[int(loss.argmin())].tolist())

def tasks(kind,seed):
    # Revised from the initial oracle-only audit (before any learner results).
    # Reset rejection sampling uses only oracle feasibility, never policy failure.
    specs=((2,2,.1,'reachable'),(4,2,.55,'reachable'),(5,2,1.,'reachable'),
           (4,3,.25,'reachable'),(5,3,.65,'unreachable'),(3,2,-.25,'easy'),(5,2,1.8,'composition'))
    for i,(h,axis,goal,stratum) in enumerate(specs):
        fallback=None
        for attempt in range(64):
            env=World(kind,seed+i*37+attempt*101);start=initial(env.reset())
            stats=oracle(env,start,h,axis,goal)
            if fallback is None:fallback=(env,start)
            ok=(stats['best']<=.12 and stats['fraction']<=.5) if stratum=='reachable' else (
                stats['best']>.12 if stratum=='unreachable' else stats['fraction']>.5 if stratum=='easy' else
                stats['best']<=.12)
            if ok:break
        else:env,start=fallback
        yield env,start,h,axis,goal,.12
