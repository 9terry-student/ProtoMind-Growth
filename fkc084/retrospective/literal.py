"""Exploratory only; new algebraic implications of earlier pilot identities."""
from fkc084.source import operational
from fkc084.run import plan_for
from fkc084.future import sealed_bank
from fkc077.space import Algebra,X,free
from fkc077.retrospective.splits import enter,reverse
from fkc079.graph import extract
from fkc079.checks import census
from fkc047.observe import digest
from fkc045 import verify as V
from collections import Counter
from functools import lru_cache
import json
def passive(v):
 if v[0] in ("F","B"):return True
 return (not (v[0]=="A" and v[1]==("F",0))) and all(passive(y) for y in v[1:])
def type_of(x):
 if x is None:return "bound"
 if not free(x):return "constant"
 if x==("F",0):return "identity"
 if passive(x):return "passive"
 return "neutral" if x[0]=="A" else "other"
def run():
 p=plan_for("pilot");out=[]
 for r in sealed_bank(p)["results"]:
  cp,h=operational(p,r["seed"]);a=Algebra(p,cp["final_checkpoint"],cp["final_checkpoint"]);terms={};edges={};counts=Counter()
  for k,d,e in extract(r["active_red"]+r["balanced"]):
   t=a.symbol(d);u=a.symbol(e)
   if t is None or u is None:counts["unknown_pair"]+=1;continue
   if (d,e) in edges:continue
   if reverse(a,d,e)[0]!="PROPER":continue
   edges[d,e]=k;terms[d]=d;terms[e]=e
  _,_,triples=census(set(edges));forms={};evidence=[]
  for (b,v),context in sorted(triples.items(),key=lambda x:(V.skey(x[0][0]),V.skey(x[0][1]))):
   h0=enter(terms[b],terms[v]);value=a.symbol(h0);kind=type_of(value);counts[kind]+=1
   if value is None:continue
   if value in forms:continue
   forms[value]=kind
   if kind in ("passive","neutral") and sum(row["kind"]==kind for row in evidence)<2:
    u,g=min(context,key=lambda pair:(V.skey(pair[0]),V.skey(pair[1])))
    evidence.append({"kind":kind,"links":[edges[g,u],edges[g,v],edges[b,u]],"gap":V.J(h0),"form":value})
  out.append(dict(seed=r["seed"],edges=len(edges),gaps=len(triples),counts=dict(counts),distinct=dict(Counter(forms.values())),examples=evidence))
 return out
if __name__=="__main__":print(json.dumps(run(),separators=(",",":")))
