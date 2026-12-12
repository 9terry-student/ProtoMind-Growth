"""Independent bounded normal forms via a lazy S/K machine, not lambda substitution.

Only for detached interpretation. Unsaturated combinators are read back by
feeding a fresh variable at the current *level*. Readback contracts eta by
testing whether that variable occurs. Cycles, fuel failures and overexpansion
cannot produce a successful answer.
"""
from fkc045 import verify as V


class Bound(Exception):
    pass


class Thunk:
    __slots__=("code","result")
    def __init__(self,*code):
        self.code=code
        self.result=None


def app(f,x):return Thunk("apply",f,x)


class Machine:
    def __init__(self,cp,ids):
        self.graph=cp["id_pair"];self.ids=ids
        self.tool={}

    def spend(self):
        self.fuel-=1
        if self.fuel<0:raise Bound("force/readback budget")

    def tool_ref(self,i):
        if i not in self.tool:self.tool[i]=Thunk("eid",i)
        return self.tool[i]

    def term(self,t,env):
        if type(t) is int:return self.tool_ref(self.ids[t])
        if V.is_var(t):return self.tool_ref(env[t[1]]) if t[1] in env else Thunk("F",t[1])
        return app(self.term(t[0],env),self.term(t[1],env))

    def force(self,a):
        self.spend()
        if a.result is None:
            op,*data=a.code
            if op=="eid":
                i,=data
                if i<2:value=("K" if i==0 else "S",None,())
                else:
                    f,x=self.graph[i]
                    if not (0<=f<i and 0<=x<i):raise ValueError("bad S/K DAG")
                    value=self.call(self.force(self.tool_ref(f)),self.tool_ref(x))
            elif op=="apply":value=self.call(self.force(data[0]),data[1])
            elif op in ("F","level"):value=(op,data[0],())
            else:raise ValueError("unrecognized lazy operation")
            a.result=value
        return a.result

    def call(self,spine,y):
        self.spend()
        h,v,x=spine
        if h=="K" and len(x)==1:return self.force(x[0])
        if h=="S" and len(x)==2:
            return self.call(self.call(self.force(x[0]),y),app(x[1],y))
        return h,v,x+(y,)

    def eta(self,t,level):
        """Normal terms retain levels until after contraction."""
        self.spend()
        if t[0] in ("level","F"):return t==("level",level)
        if t[0]=="lambda":return self.eta(t[2],level)
        return any(self.eta(v,level) for v in t[1:])

    def quote(self,spine,d):
        self.spend();op,v,args=spine
        if op in ("K","S"):
            body=self.quote(self.call(spine,Thunk("level",d)),d+1)
            if body[0]=="A" and body[2]==("level",d) and not self.eta(body[1],d):
                # Removal of this *level* retains nested level IDs. Readback
                # must therefore use binder identities, not depth subtraction.
                return body[1]
            return "lambda",d,body
        term=(op,v)
        for arg in args:term=("A",term,self.quote(self.force(arg),d))
        return term

    def db(self,t,path):
        self.spend()
        if t[0]=="F":return t
        if t[0]=="level":return ("B",path.index(t[1]))
        if t[0]=="lambda":return ("L",self.db(t[2],(t[1],)+path))
        return ("A",self.db(t[1],path),self.db(t[2],path))

    def normal(self,t,env=None,budget=60000):
        self.fuel=budget
        try:
            value=self.force(self.term(t,{} if env is None else env))
            return self.db(self.quote(value,0),())
        except RecursionError as e:raise Bound("recursion bound") from e


def check():
    m=Machine({"id_pair":[None,None]},[0,1])
    x,y=("V",0),("V",1)
    eye=((1,0),0);diag=((1,eye),eye)
    examples=[(0,("L",("L",("B",1)))),(eye,("L",("B",0))),(((0,x),y),("F",0)),((eye,y),("F",1)),
              ((diag,x),("A",("F",0),("F",0))),(((0,x),(diag,diag)),("F",0)),(((1,(0,x)),eye),("F",0))]
    for t,q in examples:
        if m.normal(t)!=q:raise ValueError("combinator control")
    try:m.normal((diag,diag),budget=72)
    except Bound:return len(examples)+1
    raise ValueError("divergence must be unresolved")


if __name__=="__main__":print(check())
