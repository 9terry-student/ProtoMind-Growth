"""Detached controls only: exhaustively compare small term substitutions, distinct free names and adverse ledgers."""
from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc075.retrospective.lazy_sk import Machine
from fkc077.space import X
from .checks import readback
from .future import sealed_bank
from .observation import literal,tabulate
from .routing import validate
from .run import plan_for
from .schema import instance,certify
from .source import ROOT
from .verify import adjudicate


def denied(f):
    try:f()
    except (AssertionError,KeyError,ValueError,RuntimeError):return 1
    raise ValueError("accepted a false claim")


def substitutions():
    y=("V",1);leaves=[X,y,0,1];atoms=[X,0,1]
    patterns=leaves+list(product(leaves,repeat=2))+[((k,u),u) for u in leaves for k in leaves]
    targets=atoms+list(product(atoms,repeat=2))+[((k,u),v) for k,u,v in product(atoms,repeat=3)]
    def pieces(z):return {z}|(pieces(z[0])|pieces(z[1]) if V.is_app(z) else set())
    n=0;hits=0
    for t,p in product(targets,patterns):
        labels=sorted(V.tvars(p));expected=[]
        for row in product(pieces(t),repeat=len(labels)):
            env=dict(zip(labels,row))
            if V.subst(p,env)==t:expected.append(env)
        actual=instance(p,t)
        need(([] if actual is None else [actual])==expected,"substitution census")
        n+=1;hits+=int(actual is not None)
    alg=SimpleNamespace(m=Machine({"id_pair":[]},(0,1)),values=(L.K,L.S),sl=1000,sr=1000)
    need(certify(alg,((0,X),y),X) and certify(alg,((0,y),X),y),"K projections")
    wrong=denied(lambda:certify(alg,((0,y),X),X))
    alg.sl=1;need(not certify(alg,((0,y),X),y),"unverified generality counted")
    keys=["(1,v0)==v0","(v0,v0)==v0","v0==(5,v0)","(v0,v1)==v0","v0==v0","((2,0),v0)==v0"]
    need([literal(k) is not None for k in keys]==[True,False,False,False,False,True],"one-hole filter")
    return {"tested":n,"matched":hits,"wrong_free_name_rejected":wrong,"one_hole_checks":len(keys)}


def controls():
    p=plan_for("pilot");bank=sealed_bank(p);r,z=bank["results"]
    q=json.loads((ROOT/"results/pilot_routing.json").read_bytes())[1]
    need(validate(z,q) and not z["scores"]["H1"] and z["scores"]["counts"]["all_spellings_families"]==16,"pilot calibration")
    tamper=0
    for op in ["held_out","remove","wrong_substitution","same_outcome","wrong_active"]:
        data=deepcopy(z);first=data["families"]["all_spellings"][0]
        if op=="held_out":data["cases"][0]["excluded"]=True
        if op=="remove":data["cases"].pop()
        if op=="wrong_substitution":
            row=data["cases"][first["row_indices"][0]]["all_spellings"][first["rule"]];row["substitution"]={}
        if op=="same_outcome":first["first_distinction"][2][3]=first["first_distinction"][2][2]
        if op=="wrong_active":data["book"]["recorded_rules"][first["rule"]]["active"]=False
        tamper+=denied(lambda:readback(data,None))
    for op in ("remove","priority","swapped_inputs"):
        item=deepcopy(q)
        if op=="remove":item["trials"].pop()
        if op=="priority":item["trials"][0]["selected"]=False
        if op=="swapped_inputs":item["trials"][0]["decisions"].reverse()
        tamper+=denied(lambda:validate(z,item))
    for j in range(7):
        rows=[{"seed":i,"scores":{"counts":{"active_families":int(i<j),"all_spellings_families":int(i<5)}}} for i in range(6)]
        need((adjudicate(rows,3,"H1")[1]=="SUPPORTED")==(j>=3) and adjudicate(rows,3,"H2")[1]=="SUPPORTED","threshold")
    return {"substitutions":substitutions(),"tamper_rejections":tamper,"threshold_checks":7}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z);print(z)
