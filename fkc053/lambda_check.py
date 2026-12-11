"""Frozen independent pure-lambda referee reused from FKC-052, without its CLI or acquisition. S/K decoding, beta/eta normalization and literal checks."""
from collections import Counter
import argparse
from pathlib import Path
import gzip, json, hashlib, os, re, ast
from functools import lru_cache
K=("L",("L",("B",1)))
S=("L",("L",("L",("A",("A",("B",2),("B",0)),("A",("B",1),("B",0))))))
def shift(t,n,cut=0):
 tag=t[0]
 if tag=="B" and t[1]>=cut:return "B",t[1]+n
 if tag=="L":return "L",shift(t[1],n,cut+1)
 if tag=="A":return "A",shift(t[1],n,cut),shift(t[2],n,cut)
 return t
def plug(t,s,depth=0):
 tag=t[0]
 if tag=="B":
  if t[1]==depth:return shift(s,depth)
  if t[1]>depth:return "B",t[1]-1
 if tag=="L":return "L",plug(t[1],s,depth+1)
 if tag=="A":return "A",plug(t[1],s,depth),plug(t[2],s,depth)
 return t
def appears(t,k=0):
 tag=t[0]
 if tag=="B":return t[1]==k
 if tag=="L":return appears(t[1],k+1)
 if tag=="A":return appears(t[1],k) or appears(t[2],k)
 return False
def norm(t):
 budget=6000
 def tick():
  nonlocal budget
  assert budget>0,"independent lambda bound reached"
  budget-=1
 def head(x):
  if x[0]!="A":return x
  l=head(x[1])
  if l[0]=="L":
   tick()
   return head(plug(l[1],x[2]))
  return "A",l,x[2]
 def normal(x):
  x=head(x)
  if x[0]=="A":
   return "A",normal(x[1]),normal(x[2])
  if x[0]=="L":
   y=normal(x[1])
   if y[0]=="A" and y[2]==("B",0) and not appears(y[1]):
    tick()
    return shift(y[1],-1)
   return "L",y
  return x
 return normal(t)
def tool_terms(cp,tools):
 @lru_cache(None)
 def expansion(i):
  if i==0:return K
  if i==1:return S
  a,b=cp["id_pair"][i]
  assert 0<=a<i and 0<=b<i
  return norm(("A",expansion(a),expansion(b)))
 return tuple(expansion(t) for t in tools)
def lower(t,values):
 t=tree(t)
 if type(t) is int:
  assert t>=0
  return values[t]
 if var(t):return "F",t[1]
 return "A",lower(t[0],values),lower(t[1],values)
def meanings_key(e,tool_keys):
 def fld(t,evars):
  t=tree(t)
  if type(t) is int:return ["tool",tool_keys[t]]
  if var(t):return ["v",evars.setdefault(t[1],len(evars))]
  return [fld(t[0],evars),fld(t[1],evars)]
 def one(a,b):
  env={}
  return compact([fld(a,env),fld(b,env)])
 return min(one(*e),one(*e[::-1]))
def parse_eq(s):
 def tx(v):
  if type(v) is int:return v
  if v[0]=="V":return list(v)
  return [tx(v[0]),tx(v[1])]
 return tuple(tx(ast.literal_eval(re.sub(r"\bv([0-9]+)",r"('V',\1)",a))) for a in s.split("=="))
def opens(e,values):
 a,b=map(lambda x:norm(lower(x,values)),e)
 return a==b

def tree(t):
 if type(t) is int:return t
 if t[0]=="V":
  assert len(t)==2 and type(t[1]) is int
  return ("V",t[1])
 assert len(t)==2
 return tree(t[0]),tree(t[1])
def var(t): return isinstance(t,tuple) and t[0]=="V"
def app(t): return isinstance(t,tuple) and t[0]!="V"
