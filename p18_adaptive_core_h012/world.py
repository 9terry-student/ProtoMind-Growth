"""Evaluator-only numerical worlds and standard/public interventions."""
import numpy as np


class World:
    def __init__(self,family,seed):
        self.family=family
        self.seed=seed
        rng=self.rng(1)
        self.u=np.linalg.qr(rng.normal(size=(4,4)))[0]
        self.a=rng.normal(0,.24,(3,4))
        self.cut=int(rng.integers(1,3))
        self.mechanism=seed%2

    def rng(self,*tags):
        return np.random.default_rng(np.random.SeedSequence([self.seed,*tags]))

    def intensity(self,step,x):
        early=step>=self.cut
        if self.family in ("NONLINEAR","TRAP","NULL","OUTLIER","COVARIATE"):
            return 0.
        if self.family=="RETURN" and step==4:
            return 0.
        if self.family=="DRIFT":
            return min(1.,max(0.,(step-self.cut+1)/3))
        if self.family=="CONTEXT":
            return float(early and x[0]>.1)
        return float(early)

    def truth(self,x,a,window):
        p,q,r,s=np.asarray(x)@self.u
        if self.mechanism:
            u=np.tanh(2.5*p+.37*a)
            v=np.sin(2.7*q-.4*a)
        else:
            u=np.sin(2.6*p+.25*a)
            v=np.tanh(2.8*q+.43*(a-1))
        w=self.intensity(window,x)
        if self.family in ("SHARED","RETURN","DRIFT","CONTEXT","SWITCH"):
            u=(1-2*w)*u + .45*w*np.sin(2.5*s)
        left=.78*u+.51*v*u+.26*(a-1)+.13*s
        right=.65*v-.28*u*v+.18*r
        if self.family=="TRAP":
            left=.67*np.sin(2.1*r+.77*a)+.22*s
        if self.family in ("PRIVATE","PARTIAL"):
            left-=w*(1.7*u+.25*v)
        if self.family=="PARTIAL" and abs(p)>.45:
            right+=.65*w*r
        return np.array([left,right])

    def next_state(self,x,a,noise):
        return np.clip(.75*np.asarray(x)+self.a[a]+.12*np.sin(np.asarray(x)*2)+noise,-1.5,1.5)

    def unident(self,x,a):
        return self.family in ("NONLINEAR","TRAP","SWITCH","CONTEXT") and abs(x[2])>.5 and a!=2

    def y(self,x,a,window,rng,training=False):
        y=self.truth(x,a,window)
        if self.unident(x,a):
            y=y+rng.choice([-1.,1.])*np.array([.8,.42])
        y=y+rng.normal(0,.055,2)
        if self.family=="OUTLIER" and training and window>=self.cut and rng.random()<.19:
            y=y+rng.normal(0,2.8,2)
        return y

    def row(self,x,a,window,rng,training=False):
        return {"x":np.asarray(x).tolist(),"a":a,"y":self.y(x,a,window,rng,training).tolist(),
                "x_next":self.next_state(x,a,rng.normal(0,.047,4)).tolist()}

    def generate(self,n,window,key,kind):
        rng=self.rng(key)
        result=[]
        while len(result)<n:
            x=rng.uniform(-1.05,1.05,4)
            a=int(rng.integers(0,3))
            if kind=="A" and (x[0]>.37 or a==2):
                continue
            if kind=="B" and x[0]<-.42:
                continue
            if kind=="UNSEEN" and (x[0]<.42 or a!=2):
                continue
            if kind=="STREAM" and self.family=="COVARIATE":
                x[0]=abs(x[0])+.3
            result.append(self.row(x,a,window,rng,training=True))
        return result

    def menu(self,n,window):
        rng=self.rng(408,window)
        x=rng.uniform(-1.15,1.15,(n,4))
        return [{"x":v.tolist(),"a":i%3} for i,v in enumerate(x)]

    def goals(self,i):
        rng=self.rng(401,i)
        return rng.uniform(-.9,.9,4),float(rng.choice([-.65,-.25,.25,.65])),rng.normal(0,.14,(3,4))
