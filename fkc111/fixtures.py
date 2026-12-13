"""Inert syntax-only checks. No learner state, prior history, task or episode."""
from .operational.transduction import induce,apply,features,compile_case,evaluate,relative,uses
from .operational.construction import as_model
from .report import shape,nested
from collections import Counter
import json

def run():
    for k in ((2,0),(1,("L",1,(0,1))),(5,(2,("L",1,(5,1))))):
        assert relative(k)==shape(json.loads(json.dumps(k)))
    a=(0,(0,1),(1,0));b=(1,(1,2),(2,1))
    spec,n=induce(a,b)
    assert uses(spec,"a")and apply(spec,(2,3))==(3,2)and apply(spec,(3,))is None
    d=Counter()
    c=compile_case([a,b],None,d)
    assert c["status"]=="PROPOSE"and c["learner"]["guard"]is None
    q=compile_case([a,b,(2,((2,),4),6)],c["learner"],d)
    # Test guard separability independently of the selected rule.
    assert list(features((1,2)))[0]==((),-2)
    assert q["learner"]is None or not q["learner"]["adverse"]or q["learner"]["guard"]
    copy=as_model(json.loads(json.dumps({"4":c})))
    assert evaluate(4,(2,3),copy,{},Counter())["learner"]==(3,2)
    assert nested([((1,),(0,)),(0,)],{1})[1]==[0,"1"]
    print("inert tree and grammar checks passed")
if __name__=="__main__":run()
