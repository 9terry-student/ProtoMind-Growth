# Additional calibration-only screens

One early profile of the old 54001 pilot presentation tried to distinguish the five new statements without a proof in U by varying the interpretation of a single name. This did not give a separation certificate and **is not a mature endpoint**. It was tried once on the disjoint exploratory world only. To prevent misinterpretation, the abandoned screen and all its outcomes are recorded here. The same-investigator prototype below uses the investigator's detached S/K and de Bruijn evaluators; it is neither a learning change nor a source of new assumptions for either registered vote.

Only names occurring in the five unresolved new equations were candidates. For each candidate, try replacing that name everywhere by one extra free label, any other previously named tool, or either primitive (38 attempts per name). Start with short old equations involving the candidate. Stop each attempt on the first demonstrated failure or censoring. An unaffected equation is outside this early screen. A successful screen would still need full interpretation checks before a countermodel could be claimed. No candidate passed the screen: 347 attempts already broke an earlier equality and 71 stopped on a bound. This is not evidence that an interpretation satisfying the old but not the new theory does not exist.

| name | old equations mentioning it | mismatch | censored |
|---:|---:|---:|---:|
|0|305|25|13|
|2|276|25|13|
|4|577|31|7|
|6|187|38|0|
|7|278|31|7|
|15|926|38|0|
|18|169|36|2|
|24|105|31|7|
|27|212|31|7|
|28|1066|38|0|
|31|166|23|15|

The executable expression below differs from the exploration only in reading the collected first pilot assessment instead of its identical individual report. Use only as a description of the exploratory methodology; the primary procedure never calls it.

```python
import json,itertools
from fkc045 import verify as V
from fkc084.source import operational
from fkc084.run import plan_for
from fkc084.future import sealed_bank
from fkc077.space import Algebra
from fkc081.access import Assay,visit
from collections import Counter
p=plan_for("pilot");s=54001;r=sealed_bank(p)["results"][0];q,h=operational(p,s);a=q['final_checkpoint'];ax=Assay(r,a,Algebra(p,a,a))
data=json.load(open('fkc084/results/pilot_verification.json'))["lineages"][0]["future"]["trial"]
unresolved=[k for k,z in data["gained"]["claims"].items() if not z["derivations"]["all"]]
def atoms(k):return {i for u in V.parse_key(k) for p,i in visit(u) if type(i) is int}
old=r["active_red"]+r["balanced"];keys=sorted(set().union(*(atoms(k) for k in unresolved)))
for j in keys:
 pri=sorted([q for q in old if j in atoms(q)],key=lambda q:(len(q),q));tar=[k for k in unresolved if j in atoms(k)];total=Counter();hits=[]
 for name in [("V",19)]+list(range(38)):
  if name==j:continue
  def rep(t):
   if type(t) is int:return name if j==t else t
   if V.is_var(t):return t
   return rep(t[0]),rep(t[1])
  def test(k):
   a,b=[ax.form(rep(t)) for t in V.parse_key(k)]
   return "UNKNOWN" if a is None or b is None else "MATCH" if a==b else "DIFF"
  for k in pri:
   result=test(k)
   if result!="MATCH":
    total[result]+=1;break
  else:
   total["kept"]+=1
   for k in tar:
    if test(k)=="DIFF":hits.append([name,k])
 print(j,len(pri),dict(total),hits[:2],flush=True)
```
