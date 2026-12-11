"""Separate FKC-052 evidence review (read-only, standard library only).

Run with the confirmatory archive directory as the positional argument, and the
paths to the locked registry and completed report. No learner module is imported
and no acquisition, search, or experiment is rerun.
"""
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

cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument("archives",type=Path)
cli.add_argument("--registry",type=Path,default=Path("fkc052/registry/CONFIRMATORY.json"))
cli.add_argument("--report",type=Path,required=True)
args=cli.parse_args()
base=args.archives
plan=json.loads(args.registry.read_bytes())
def load(p): return json.loads(gzip.decompress(p.read_bytes()))
def compact(x): return json.dumps(x, sort_keys=True, separators=(",",":")).encode()
def d(x): return hashlib.sha256(compact(x)).hexdigest()
def stripwall(val):
 if type(val) is list:return [stripwall(v) for v in val]
 if type(val) is dict:return {k:stripwall(v) for k,v in val.items() if "wall" not in k}
 return val
def tree(t):
 if type(t) is int:return t
 if t[0]=="V":
  assert len(t)==2 and type(t[1]) is int
  return ("V",t[1])
 assert len(t)==2
 return tree(t[0]),tree(t[1])
def var(t): return isinstance(t,tuple) and t[0]=="V"
def app(t): return isinstance(t,tuple) and t[0]!="V"
def fmt(t):
 if type(t) is int:return str(t)
 if t[0]=="V":return f"v{t[1]}"
 return f"({fmt(t[0])},{fmt(t[1])})"
def eq(l,r):return f"{fmt(l)}=={fmt(r)}"
def vn(t):
 if var(t):return {t[1]}
 if app(t):return vn(t[0])|vn(t[1])
 return set()
def sz(t):
 if app(t):return 1+sz(t[0])+sz(t[1])
 return 1
def order(t):
 if type(t) is int:return (0,t)
 if var(t):return (1,t[1])
 return (2,order(t[0]),order(t[1]))
def normalize(l,r):
 ren={}
 def visit(t):
  if var(t):return ("V",ren.setdefault(t[1],len(ren)))
  if app(t):return visit(t[0]),visit(t[1])
  return t
 return visit(tree(l)),visit(tree(r))
def canon(l,r):return min(eq(*normalize(l,r)),eq(*normalize(r,l)))
def orient(l,r):
 l,r=tree(l),tree(r)
 if l==r:return None
 a,b=sz(l),sz(r)
 if a>b and vn(r)<=vn(l): return normalize(l,r)
 if b>a and vn(l)<=vn(r): return normalize(r,l)
 if a==b and vn(l)==vn(r): return normalize(l,r) if order(l)>order(r) else normalize(r,l)
 return None
def subst(t,m):
 if var(t):return m[t[1]]
 if app(t):return subst(t[0],m),subst(t[1],m)
 return t
def get(t,p):
 for i in p:
  assert app(t)
  t=t[i]
 return t
def put(t,p,x):
 if not p:return x
 assert app(t)
 return (put(t[0],p[1:],x),t[1]) if p[0]==0 else (t[0],put(t[1],p[1:],x))
def replay(source,target,trace):
 source=tuple(map(tree,source)); l,r=map(tree,target)
 for path,direction,values in trace:
  assert type(direction) is int and direction in (0,1) and all(type(k) is int and k in (0,1) for k in path)
  m={a:tree(b) for a,b in values}
  a,b=source if direction==0 else source[::-1]
  assert len(m)==len(values) and set(m)==vn(a)|vn(b) and get(l,path)==subst(a,m)
  l=put(l,path,subst(b,m))
 assert l==r
def matches(pattern,t,env):
 if var(pattern):
  return env.setdefault(pattern[1],t)==t
 if app(pattern):
  return app(t) and matches(pattern[0],t[0],env) and matches(pattern[1],t[1],env)
 return pattern==t
def instance(a,b):
 a=tuple(map(tree,a));b=tuple(map(tree,b))
 for x in (b,b[::-1]):
  e={}
  if all(matches(p,t,e) for p,t in zip(a,x)):return True
 return False
def projected(a,b,asgn):
 flip,payload=asgn
 env={k:tree(v) for k,v in payload}
 assert len(env)==len(payload)
 if flip: a=[(p,1-direction,values) for p,direction,values in a[::-1]]
 assert len(a)==len(b)
 for (path,i,values),(prior_path,j,prior_values) in zip(a,b):
  assert path==prior_path and i==j and len(values)==len(prior_values)
  assert all(ki==kj and matches(tree(val),tree(prior),env) for (ki,val),(kj,prior) in zip(values,prior_values))
def keys(laws):return {eq(q["lhs"],q["rhs"]) for q in laws}
def rows(laws):return [(q["lhs"],q["rhs"]) for q in laws]
def branch(s,arm,r,prefix):
 assert r["setup"]["delta"]=={} and r["seed"]==int(s) and r["arm"]==arm
 assert r["begin"]==prefix["state_digest"]
 assert r["setup"]["pre"]==d(prefix["final_checkpoint"])
 prev=prefix["final_checkpoint"]["online_theory"]
 active=set(keys(prev["active_red"]+prev["active_bal"]))
 dormant=set(keys(prev["dormant_red"]+prev["dormant_bal"]))
 proc=set(prev["processed_keys"])
 c=Counter()
 admitted_hist=set()
 assert bool(r["interface"])==(arm!="native")
 for p in sorted(r["calls"],key=int):
  cy=r["audit"][p]["cycle"]; call=r["calls"][p]
  assert set(cy["carried_in_keys"])==active and set(cy["dormant_in_keys"])==dormant
  assert {"==".join(t) for t in call["context"]["kwargs"]["delta_processed_keys"]}==proc
  assert call["call"].startswith(f"{s}/{arm}/{p}/return/")
  for n,e in enumerate(call["events"],1):assert e["call"]==call["call"] and e["ordinal"]==n
  if arm!="native":
   j=r["interface"][p]; pr=j["proposal"]; before=j["pre_theory"]
   assert keys(before["active_red"]+before["active_bal"])==active
   assert keys(before["dormant_red"]+before["dormant_bal"])==dormant
   assert set(before["processed_keys"])==proc
   assert pr["tools"]==cy["tool_eids"]==call["context"]["tools"] and pr["period"]==int(p)
   cp=j["pre_checkpoint"]
   assert d(stripwall(cp))==j["pre_digest"]
   assert cp["completed_periods"]==int(p)-1 and cp["online_endo_state"]["proved"]==j["proved"]
   assert [eid for eid in cp["actions"] if eid>=2]==pr["tools"]
   assert d(cp["app_cache"])==r["scopes"][p]["cache_order_sha256"]
   assert {k:v for k,v in cp["online_theory"].items() if k!="ledger"}==before
   assert r["final_checkpoint"]["id_key"][:len(cp["id_key"])]==cp["id_key"]
   meaning=tool_terms(cp,pr["tools"])
   bank={}; origins={}
   def catalog(pair,tag):
    a,b=pair; sym=canon(a,b)
    bank[sym]=pair; origins.setdefault(sym,set()).add(tag)
   for n in ("active","dormant"):
    for pair in rows(before[n+"_red"]+before[n+"_bal"]):catalog(pair,n)
   for l,r0,*_ in j["proved"]:catalog((l,r0),"endogenous")
   assert set(bank)==set(pr["bank"]) and {k:sorted(v) for k,v in origins.items()}==pr["origins"]
   for k,e in pr["bank"].items():assert canon(*e)==k==eq(*e)
   direct={(a,b):row for a,b,row in pr["relations"]}
   assert len(direct)==len(pr["relations"])
   for (a,b),row in direct.items():
    assert a!=b and row["period"]==int(p)
    replay(pr["bank"][a],pr["bank"][b],row["trace"])
    c["unary_tapes"]+=1
   for k,row in pr["acquired"].items():
    assert canon(*row["pair"])==k and k not in bank
    a=row["source"]
    replay(pr["bank"][a],row["pair"],row["trace"])
    assert len(set(b for b,_ in row["parents"]))==2
    for (b,g),qid,asgn in zip(row["parents"],row["parent_proofs"],row["instances"],strict=True):
     w=direct[(a,b)]
     assert w["period"]==g and qid==d(w["trace"])
     al,ar=map(tree,row["pair"]); bl,br=map(tree,pr["bank"][b])
     flip,vals=asgn; e={q:tree(t) for q,t in vals}
     assert type(flip) is int and flip in (0,1) and set(e)==vn(al)|vn(ar)
     assert (subst(al,e),subst(ar,e))==((bl,br) if flip==0 else (br,bl))
     assert not instance(pr["bank"][b],row["pair"])
     projected(row["trace"],w["trace"],asgn)
    assert row["source"] in bank
    assert opens(row["pair"],meaning) and opens(pr["bank"][a],meaning)
    c["lambda_checks"]+=2
    c["acquired"]+=1
    c["source_instances"]+=instance(pr["bank"][a],row["pair"]) and not instance(row["pair"],pr["bank"][a])
   groups=[list(g) for g in j["ordinary"]]
   accepted=[]
   if arm=="integrated":
    assert j["integrated"] and sorted(pr["candidates"])==j["submitted"]
    for k,q in sorted(pr["candidates"].items()):
     assert canon(q["lhs"],q["rhs"])==k and k in pr["acquired"] and q["source"]=="relation_lift"
     assert tuple(map(tree,(q["lhs"],q["rhs"])))==orient(*pr["acquired"][k]["pair"])
     groups[0 if q["lhs_size"]>q["rhs_size"] else 1].append([q["lhs"],q["rhs"]])
    c["submitted"]+=len(pr["candidates"])
   else:
    assert not j["integrated"] and not j["submitted"]
   gates={eq(q["lhs"],q["rhs"]):q["class"] for q in cy["base_gate"]}
   assert {eq(l,r0) for l,r0 in groups[0]+groups[1]}==set(cy["base_keys"])
   seen=set(); expected=[]
   for h,part in enumerate(groups):
    actual=[]
    for l,r0 in part:
     k=eq(l,r0)
     assert (k in active and k not in gates) or (k not in active and k in gates)
     if k in active or gates[k] in ("L","NONE","U"):
      actual.append([l,r0]);seen.add(k)
    for law in before["active_red" if h==0 else "active_bal"]:
     k=eq(law["lhs"],law["rhs"])
     if k not in seen:
      actual.append([law["lhs"],law["rhs"]]);seen.add(k)
    expected.append(actual)
   assert expected==[call["context"]["red"],call["context"]["bal"]]
   for k in j["submitted"]:
    q=pr["candidates"][k]; x=eq(q["lhs"],q["rhs"]);c["gate_"+gates[x]]+=1
    if x in seen:
     admitted_hist.add(x)
     c["entered"]+=1
     c["passed_to_revision"]+=x in cy["revision_input_keys"]
     c["active_after"]+=x in cy["active_out_keys"]
     c["same_refresh_children"]+=sum(x in {eq(*y) for y in item["parent_laws"]} for item in call["raw"].values())
     if x not in cy["revision_input_keys"]:
      a=pr["acquired"][k]["source"]
      c["source_already_input"]+=any(canon(*v)==a for g in expected for v in g)
      print("transient",s,p,x,"source",a)
   c["all_children"]+=sum(bool({eq(*y) for y in item["parent_laws"]}&admitted_hist) for item in call["raw"].values())
   c["relationship_work"]+=pr["work"]["attempts"]
   c["relation_match_attempts"]+=pr["match_work"]["match_attempts"]
   c["revision_"+r["linked"][p]["stop"]]+=1
  active=set(cy["active_out_keys"]);dormant=set(cy["dormant_out_keys"]);proc=set(cy["processed_keys_out"])
 end=r["final_checkpoint"]["online_theory"]
 assert active==keys(end["active_red"]+end["active_bal"]) and dormant==keys(end["dormant_red"]+end["dormant_bal"]) and proc==set(end["processed_keys"])
 return c
totals={}
verdict_inputs={}
for pth in sorted(base.glob("*")):
 if not all((pth/(arm+".json.gz")).is_file() for arm in ("prefix","shadow","integrated","native")): continue
 s=pth.name
 prefix=load(pth/"prefix.json.gz")
 assert prefix["seed"]==int(s) and prefix["cohort"]==plan["cohort"] and prefix["plan_digest"]==d(plan)
 assert prefix["state_digest"]==d(stripwall(prefix["final_checkpoint"]))
 sh=load(pth/"shadow.json.gz"); ig=load(pth/"integrated.json.gz");na=load(pth/"native.json.gz")
 for arm,r in (("native",na),("shadow",sh),("integrated",ig)):
  assert r["cohort"]==plan["cohort"] and r["plan_digest"]==d(plan)
  assert r["state_digest"]==d(stripwall(r["final_checkpoint"]))
  c=branch(s,arm,r,prefix)
  totals.setdefault(arm,Counter()).update(c)
  print(s,arm,c)
 a,b=sh["interface"]["12"],ig["interface"]["12"]
 assert all(a[k]==b[k] for k in ("pre_theory","proved","ordinary","pre_digest"))
 assert {k:v for k,v in a["proposal"].items() if k!="timing"}=={k:v for k,v in b["proposal"].items() if k!="timing"}
 kcompare=("id_key","id_pair","discovered","app_cache","policy_state","rng_state","online_endo_state")
 mathematical_equal={k:sh["final_checkpoint"][k]==ig["final_checkpoint"][k] for k in kcompare}
 print(s,"mathematical",mathematical_equal)
 ppre=Counter()
 for p in ig["calls"]:
  r1,r2=ig["calls"][p],sh["calls"][p]
  c1,c2=ig["audit"][p]["cycle"],sh["audit"][p]["cycle"]
  cx1,cx2=(tuple(r["final_checkpoint"]["id_key"][i] for i in q["context"]["tools"]) for r,q in ((ig,r1),(sh,r2)))
  def raw_forms(call,keys):
   return {meanings_key((q["lhs"],q["rhs"]),keys) for q in call["raw"].values()}
  def state_forms(cy,keys,pool):
   return {meanings_key(parse_eq(k),keys) for k in cy[pool+"_out_keys"]}
  ppre["raw_diff"]+=raw_forms(r1,cx1)!=raw_forms(r2,cx2)
  ppre["active_diff"]+=state_forms(c1,cx1,"active")!=state_forms(c2,cx2,"active")
  ppre["dormant_diff"]+=state_forms(c1,cx1,"dormant")!=state_forms(c2,cx2,"dormant")
  basis={meanings_key(e,cx2) for e in r2["context"]["red"]+r2["context"]["bal"]}
  given=ig["interface"][p]["proposal"]
  gate1={eq(q["lhs"],q["rhs"]):q["class"] for q in c1["base_gate"]}
  for key,offer in given["candidates"].items():
   if gate1[eq(offer["lhs"],offer["rhs"])] not in ("NONE","L","U"): continue
   o=given["acquired"][key]
   prior=given["bank"][o["source"]]
   ppre["admitted"]+=1
   ppre["shadow_source"]+=meanings_key(prior,cx1) in basis
   ppre["strict"]+=instance(prior,o["pair"]) and not instance(o["pair"],prior)
   ppre["excluded_before_rev"]+=eq(offer["lhs"],offer["rhs"]) not in c1["revision_input_keys"]
 print(s,"comparison",ppre)
 verdict_inputs[int(s)]=ppre
print("TOTALS",totals)
if plan["cohort"]=="confirmatory":
 assert sorted(verdict_inputs)==sorted(plan["seeds"]),"missing or unexpected seed"
 if sorted(verdict_inputs)==sorted(plan["seeds"]):
  hh=[k for k in plan["seeds"] if verdict_inputs[k]["admitted"]]
  enough=len(hh)>=plan["minimum_lineages"]
  t1="SUPPORTED" if enough else "NOT_SUPPORTED"
  t2="INSUFFICIENT_OPPORTUNITY"
  if enough:
   sterile=all(v["admitted"]==v["shadow_source"]==v["strict"]==v["excluded_before_rev"] and not any(v[typ+"_diff"] for typ in ("raw","active","dormant")) for v in verdict_inputs.values())
   t2="SUPPORTED" if sterile else "NOT_SUPPORTED"
  print("INDEPENDENT CONFIRMATORY",hh,t1,t2)
  rp=args.report
  locked_bytes=rp.read_bytes()
  if locked_bytes:
   locked=json.loads(locked_bytes)
   assert locked["integrity"]=="PASSED"
   v=locked["registered"]
   assert v["H1_native_admission"]=={"seeds":hh,"verdict":t1}
   assert v["H2_transient_representations"]=={"admitted":sum(x["admitted"] for x in verdict_inputs.values()),"verdict":t2}
   for row in locked["lineages"]:
    ref=verdict_inputs[row["seed"]]
    routes=row["reports"]["integrated"]["routes"]
    route=[x for candidates in routes.values() for x in candidates.values() if x["expansion"]]
    assert len(route)==ref["admitted"]
    assert ref["strict"]==sum(x["strict_source_instance"] for x in route)
    assert ref["shadow_source"]==sum(x["source_in_shadow_expansion"] for x in route)
    assert ref["excluded_before_rev"]==sum(not x["revision"] for x in route)
    for t in ("raw","active","dormant"):
     assert ref[t+"_diff"]==sum(not q[t] for q in row["output_parity"].values())
   print("AGREES WITH LOCKED REPORT",hashlib.sha256(locked_bytes).hexdigest())
