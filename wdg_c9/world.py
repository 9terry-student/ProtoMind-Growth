
"""Private simulator: three laws, seven successive task exposures, numerical cues."""
import numpy as np

SCHEDULE=(0,1,1,2,0,2,0)


class World:
    def __init__(self,root,kind,family):
        self.rng=np.random.default_rng(root)
        self.kind=kind
        self.family=family
        self.weights=self.rng.normal(0.,.72,(3,7))
        self.orientation=float(self.rng.choice([-1.,1.]))
        self.cue=np.array([-.9,0.,.9])*self.orientation

    def sample(self,step,n):
        target=SCHEDULE[step]
        rng=self.rng
        x=rng.uniform(-1,1,(n,6))
        u,v,p,q,t,j=x.T
        if self.family=="periodic":
            features=np.column_stack((np.sin(3*u),v,p*q,np.sin(3*q),t,j,u*v))
        else:
            features=np.column_stack((u,v,p,q*q,t*j,j,u*v))
        d=features@self.weights.T
        if self.kind in ("shared","recurrence","rare","remap"):
            d[:,1]=.75*d[:,0]+.25*d[:,1]
        if self.kind=="rare":
            d[:,1]=np.where((u>.45)&(q<.15),-d[:,0],d[:,0])
        if self.kind=="partial":
            d[:,1]=np.where(u>0.,-d[:,0],d[:,0])
        if self.kind=="stable":
            d[:,1]=d[:,0]
            d[:,2]=d[:,0]
        states=np.full(n,target,dtype=int)
        if self.kind=="alias" and target in (1,2):
            states=np.where(rng.random(n)<.52,target,0)
        cue=self.cue[target]+rng.normal(0.,.16 if self.kind!="noisy" else .48,n)
        if self.kind=="alias":
            cue=rng.normal(0.,.10,n)
        if self.kind=="remap" and step in (3,4,5):
            cue=-cue
        direction=np.tanh(d[np.arange(n),states])
        y=np.column_stack((direction,-direction))
        price=rng.normal(0.,.07 if self.kind!="noisy" else .22,y.shape)
        readings=np.column_stack((x,cue))
        return [{"x":row,"paired":p,"mean":m,"law":int(s)}
                for row,p,m,s in zip(readings.tolist(),np.clip(y+price,-1.5,1.5).tolist(),y.tolist(),states,strict=True)]
