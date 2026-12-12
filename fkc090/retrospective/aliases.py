"""Exploratory pilot controls only; distinct single-name swaps among existing denotations."""
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc088.sampling import symbols
from fkc090.source import ROOT,operational
from fkc090.run import plan_for
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc089.decoder import compact
from collections import defaultdict,Counter
from pathlib import Path
from functools import lru_cache
import json
from time import process_time

def scout(rec):
    s=rec["seed"];cp=operational(plan_for("pilot"),s)[0]["final_checkpoint"];ids=rec["tool_eids"]
    norms=L.tool_terms(cp,ids);n=len(norms);led=defaultdict(list)
    for k in sorted(rec["active_red"]+rec["balanced"],key=lambda k:(len(k),k)):
        for i in sorted(symbols(V.parse_key(k))):led[i].append(k)
    @lru_cache(50000)
    def eval_side(term,f,g):
        table=list(norms);table[f]=norms[g]
        try:return Referee(3500).full(L.lower(term,table))
        except (Censored,RecursionError):return None
    c=Counter();on=set(rec["online"]);cases=[]
    for f in range(n):
        for g in range(n):
            if norms[f]==norms[g]:continue
            chosen=[];status=[]
            for ks in (on,set(led[f])-on):
                proof=None;uncertain=0
                for k in led[f]:
                    if k not in ks:continue
                    a,b=(eval_side(t,f,g) for t in V.parse_key(k))
                    if a is None or b is None:uncertain+=1
                    elif a!=b:proof=k;break
                chosen.append(proof or ("?" if uncertain else "valid"))
                status.append("refuted" if proof else ("?" if uncertain else "valid"))
                if proof:break
            c[tuple(status)]+=1
            if status[0]=="valid":cases.append([f,g,chosen])
    print(s,c,len(cases),cases[:10],flush=True)
if __name__=='__main__':
 for row in json.loads((ROOT/"results"/"pilot_access.json").read_bytes())["results"]:scout(row)
 print(process_time())
