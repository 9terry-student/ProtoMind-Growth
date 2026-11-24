"""Private evaluator world families for two small native component panels."""
import numpy as np


def h_world(root,index):
    rng=np.random.default_rng(root)
    w=rng.uniform(.7,1.2,4)*rng.choice([-1,1],4)
    contrast=rng.uniform(.56,.91)*rng.choice([-1,1])
    def samples(n,new,repeated=False,goals=False):
        x=rng.uniform(-1.,1.,(n,4))
        if new:
            x[:,0]=rng.uniform(.13,1.0,n)
        if repeated:
            x=np.repeat(x[::3],3,axis=0)
        acts=np.repeat(np.arange(3)[None,:],n,axis=0) if goals else rng.integers(0,3,(n,1))
        design=[]
        truth=[]
        for i,t in enumerate(x):
            for a in acts[i]:
                u,v,s,b=t
                action=int(a)-1
                q=.32*w[0]*u*v+.48*action*(.15+w[1]*v)+.26*np.sin(2.7*b+w[2]*u)
                z=.35*w[3]*s+.36*np.sin(u+b)+.22*action*v
                if new and index<4:
                    q+=contrast*action*(.75+abs(s))-.32*u
                end=np.tanh(t*.93+action*.05+rng.normal(0,.003,4)).tolist()
                design.append({"x":t.tolist(),"a":int(a),**({"condition":i//3} if repeated else {})})
                truth.append({"y":[float(q),float(z)],"x_next":end})
        return design,truth
    return samples


def t_world(root,index):
    rng=np.random.default_rng(root)
    mask=rng.permutation(6)
    polarity=rng.integers(0,2,6)
    table=[[((x>>int(i))&1)^int(polarity[k]) for k,i in enumerate(mask)] for x in range(64)]
    hidden=[[a^b,c^d,e] for a,b,c,d,e,_ in table]
    sources=[]
    for j in (0,1):
        train=rng.permutation(64).tolist()*2
        val=rng.permutation(64).tolist()
        sources.append([[[x,hidden[x][j]] for x in rows] for rows in (train,val)])
    stages=[]
    for p in (2,3,4):
        formula=[int(i!=j) if p==2 else int(i and j) if p==3 else int(i or j) for i,j,_ in hidden]
        if index>=4:
            coord=int(mask[4])
            formula=[a[2]^int(p==3) for a in hidden] if p!=4 else [((x>>coord)&1)^((x>>int(mask[5]))&1) for x in range(64)]
        novel_pair=tuple(rng.integers(0,2,2).tolist())
        novel=[x for x in range(64) if p==4 and tuple(hidden[x][:2])==novel_pair]
        choices=[x for x in range(64) if x not in set(novel)]
        selected=rng.choice(choices,16,replace=False).tolist()
        stages.append({"phase":p,"obs":selected,"truth":formula,"novel":novel})
    return sources,stages
