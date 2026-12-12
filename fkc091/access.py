"""Follow actual first formations; retain a shortest available receipt tree at the instant of formation."""
from collections import defaultdict,deque
from functools import lru_cache
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc070.bank import closed_values
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc089.judge import meaning
from fkc089.decoder import compact
from .catalogue import H
from .witness import threshold,check_tree


class Closure:
    def __init__(self,names):
        self.routes={v:(1,v) for v in names}
        self.edges=defaultdict(list)

    def size(self,v):
        return self.routes.get(v,(None,None))[0]

    def add(self,j,a,b,y):
        if y is None:return
        work=deque()
        def offer(edge):
            row,f,g,target=edge
            if f not in self.routes or g not in self.routes:return
            m,l=self.routes[f];n,r=self.routes[g]
            if m+n>H or target in self.routes and self.size(target)<=m+n:return
            self.routes[target]=(m+n,[row,l,r]);work.append(target)
        e=(j,a,b,y)
        self.edges[a].append(e)
        if a!=b:self.edges[b].append(e)
        offer(e)
        while work:
            for edge in self.edges[work.popleft()]:offer(edge)


def allocations(p,log,begin,end):
    out={};cut=begin
    for period in range(p["boundary"]+1,p["periods"]+1):
        x,y=log["law_provenance"]["periods"][str(period)]["app"]
        need(x==cut<=y,"missing native range")
        out.update(dict.fromkeys(range(x,y),period));cut=y
    need(cut==end,"incomplete application range");return out


def follow_values(p,r,before,after,ld,log):
    rows=ld.rows;cut=len(before["app_cache"]);old=len(before["id_key"])
    previous={compact(meaning(k)) for k in before["id_key"]}
    names=[0,1]+r["tool_eids"]
    need(names==before["actions"]==after["actions"] and r["prefix"]==cut and old==r["prior_ids"]
         and len(previous)==r["prior_values"] and digest(sorted(previous))==r["prior_sha256"]
         and before["config"]["horizon"]==after["config"]["horizon"]==2*H-1,"changed language")
    when=allocations(p,log,cut,len(rows));distance=threshold(rows,names);prefix=Closure(names)
    held=closed_values(after);raw=Machine(after,range(len(after["id_key"])))
    cache=defaultdict(list);first={}
    for j in range(cut,len(rows)):
        a,b,y=rows[j]
        if y is not None and y>=old:first.setdefault(y,j)
        for x in {a,b}:
            if x>=old:cache[x].append(j)
    need(set(first)==set(range(old,len(after["id_key"]))),"incomplete first formations")
    @lru_cache(None)
    def check(i):
        x=meaning(after["id_key"][i])
        need(x==held(i)==raw.normal(i,budget=p["symbolic_limits"][0]),"different actual value")
        return x
    def confirm(tree):
        if type(tree) is int:return tree,check(tree)
        j,left,right=tree
        a,f=confirm(left);b,g=confirm(right);v=rows[j][2]
        need((a,b)==rows[j][:2] and v is not None,"bad proof edge")
        y=Referee(p["symbolic_limits"][1]).full(("A",f,g))
        need(y==check(v),"different actual application result")
        return v,y
    def row_proof(j):
        a,b,y=rows[j]
        try:
            need(Referee(p["symbolic_limits"][1]).full(("A",check(a),check(b)))==check(y),"invalid later application")
        except (Censored,Bound,RecursionError,AssertionError):return False
        return True
    data=[]
    for j,(a,b,y) in enumerate(rows):
        if j>=cut and y in first and first[y]==j:
            need(a<y and b<y and [a,b]==after["id_pair"][y] and when[j]==after["id_period"][y] and
                 prefix.size(y) is None and min(cache[y],default=len(rows))>j,"wrong birth chronology")
            m,n=prefix.size(a),prefix.size(b)
            need(m==distance(j,a) and n==distance(j,b),"not the best available route")
            leaves=m+n if m and n and m+n<=H else None
            case={"row":j,"period":when[j],"receipt":[a,b,y],"leaves":leaves,"operand_costs":[m,n],
                  "tree":None,"value":None,"status":"NO_SHORT_TREE"}
            if leaves:
                tree=[j,prefix.routes[a][1],prefix.routes[b][1]]
                case["tree"]=tree
                try:
                    need(check_tree(ld,names,tree[1],j,held)==(a,m) and check_tree(ld,names,tree[2],j,held)==(b,n),
                         "invalid earlier certificate")
                    target,v=confirm(tree);need(target==y,"wrong entry")
                    code=compact(v);case.update(value=code,status="OLD_MEANING" if code in previous else "NEW_VALUE")
                except (Censored,Bound,RecursionError,AssertionError):case["status"]="LIMIT"
            later=[k for k in cache[y] if when[k]>when[j]]
            uses=[k for k in later if rows[k][2] is not None]
            verified=[k for k in uses if row_proof(k)]
            case.update(later_attempts=later,later_successes=uses,corroborated=verified,
                        subsequent_period=when[j]<p["periods"])
            data.append(case)
        prefix.add(j,a,b,y)
    for z in data:
        eid=z["receipt"][2]
        z["terminal_cost"]=prefix.size(eid)
        need(z["terminal_cost"]==distance(len(rows),eid),"end-of-horizon distance mismatch")
    return {"seed":r["seed"],"inventory":r["seal"],"new_ids":len(first),"births":data,
            "before":old,"after":len(after["id_key"]),"raw_start":cut,"raw_end":len(rows)}
