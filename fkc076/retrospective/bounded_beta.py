"""Detached operation oracle. Bound visits AND reductions, including copying intermediates."""
from fkc053 import lambda_check as L


class Censored(Exception):
    pass


class Referee:
    def __init__(self,limit):
        self.left=limit

    def tick(self):
        self.left-=1
        if self.left<0:raise Censored("term traversal limit")

    def lift(self,t,k,b=0):
        self.tick()
        if t[0]=="B":return ("B",t[1]+(k if t[1]>=b else 0))
        if t[0]=="F":return t
        if t[0]=="L":return ("L",self.lift(t[1],k,b+1))
        return ("A",self.lift(t[1],k,b),self.lift(t[2],k,b))

    def instantiate(self,t,a,b=0):
        self.tick()
        if t[0]=="B":
            if t[1]==b:return self.lift(a,b) if b else a
            return ("B",t[1]-int(t[1]>b))
        if t[0]=="F":return t
        if t[0]=="L":return ("L",self.instantiate(t[1],a,b+1))
        return ("A",self.instantiate(t[1],a,b),self.instantiate(t[2],a,b))

    def absent(self,t,b=0):
        self.tick()
        if t[0]=="B":return t[1]!=b
        if t[0]=="F":return True
        if t[0]=="L":return self.absent(t[1],b+1)
        return self.absent(t[1],b) and self.absent(t[2],b)

    def head(self,t):
        while t[0]=="A":
            self.tick();f=self.head(t[1])
            if f[0]!="L":return ("A",f,t[2])
            t=self.instantiate(f[1],t[2])
        return t

    def full(self,t):
        self.tick();t=self.head(t)
        if t[0] in ("B","F"):return t
        if t[0]=="A":return ("A",self.full(t[1]),self.full(t[2]))
        body=self.full(t[1])
        if body[0]=="A" and body[2]==("B",0) and self.absent(body[1]):
            return self.lift(body[1],-1)
        return ("L",body)

    def fill(self,u,x):
        self.tick()
        if u[0]=="F":return x
        if u[0]=="B":return u
        if u[0]=="L":return ("L",self.fill(u[1],x))
        return ("A",self.fill(u[1],x),self.fill(u[2],x))

    def run(self,u,x=("F",0)):
        try:return self.full(self.fill(u,x))
        except RecursionError as e:raise Censored("bounded depth") from e


def controls():
    f=("F",0);b=("B",0);eye=("L",b);dup=("L",("A",b,b));omega=("A",dup,dup)
    samples=[(("A",L.K,f),("L",f)),(("A",("A",L.K,f),omega),f),(("A",dup,f),("A",f,f)),
             (("L",("A",f,b)),f),(("A",("A",L.S,("A",L.K,f)),eye),f),(("A",L.K,eye),("L",eye))]
    for t,right in samples:
        if Referee(5000).run(t)!=right:raise ValueError("closed substitution control")
    try:Referee(400).run(omega)
    except Censored:return len(samples)+1
    raise ValueError("divergence survived limit")
