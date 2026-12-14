"""Pre-data, non-scientific checks of transport, route accounting and declarative settings.
No actual candidate initialization, actor step, tool execution or substantive learner call.
"""
import ast, gzip, json
from hashlib import sha256
from .source import ROOT, BASE, git, schedule, inputs
from .report import chronology, digest, TARGET
from .syntax import nested, signature, contains
from . import pack
from .operational import CoreConfig
from .operational.formation import canonical

def run():
    p=schedule("pilot");q=schedule("confirmatory")
    assert not set(p["seeds"])&set(q["seeds"])
    assert (p["boundary"],p["periods"],q["seeds"])==(0,32,list(range(1320002,1320007)))
    assert p["incoming_trajectory"] is None
    assert git("rev-parse","HEAD:fkc131")==git("rev-parse",BASE+":fkc131")
    cc=dict(inputs("pilot"),seed=37)
    assert CoreConfig(**cc).to_dict()==cc
    for name in (ROOT/"operational").glob("*.py"):
        text=name.read_text()
        assert TARGET not in text
        ast.parse(text)
    assert TARGET not in (ROOT/"standalone.py").read_text()
    print("Static cold configuration, version boundary and seed disjointness passed.")
    z=37
    member=gzip.compress(canonical({"mock":True}),compresslevel=5,mtime=0)
    data=pack.zipbytes([(f"{z}/D.json.gz",member)],"raw")
    envelope=pack.encode(data,"raw","pilot",z,("D",))
    assert pack.restore(envelope,pack.card(envelope),"raw","pilot",z,("D",))==data
    print("Transport: isolated synthetic member, physical and logical bytes round trip.")
    shapes=[(0,),((0,),),((1,0),),((0,0),)]
    names=list(map(signature,shapes))
    assert contains(shapes[1],shapes[0]) and not contains(shapes[0],shapes[1])
    assert nested(shapes[::-1],{3})[3][0]==2
    u=dict(ep=1,step=2,pair=[1,0],g=None,before=0,bank=2,review=0)
    d=dict(pre=u,seal=digest(u),row=0,status="ANSWER",kind="DIRECT",after=1,answer=2,returned=names[2])
    v=dict(ep=2,step=2,pair=[0,0],g=None,before=1,bank=3,review=0)
    e=dict(pre=v,seal=digest(v),row=None,status="STOP",kind="UNEVALUATED",after=1,answer=None,returned=None)
    page=dict(period=1,cut=0,actions=[0,1],rows_before=0,bank_before=2,
              decisions=[d,e],turns=[[2,1,0],[1,1,0],[2,1,0]])
    doc=dict(state=dict(inquiry=dict(pages=[page]),app_cache=[[1,0,2]]),periods={"1":[0,1,2,3]})
    events,stats=chronology(doc,shapes,names)
    assert stats["cached_root"]==1 and len(events)==2 and stats["STOP"]==1
    for owner,key,value in ((u,"g",0),(d,"returned",names[0]),(e,"row",0),(d,"after",2),(d,"seal","invalid")):
        old=owner[key];owner[key]=value
        try:chronology(doc,shapes,names)
        except (AssertionError,ValueError):pass
        else:raise ValueError("missed malformed mock")
        owner[key]=old
    print("Accounting: observed direct, rowless stop, cached turn, five altered receipts rejected.")

if __name__=="__main__":run()
