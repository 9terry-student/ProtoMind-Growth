"""Disjoint calibration controls only; none of these synthetic labels go to the learner."""
from copy import deepcopy
from itertools import product
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from .algebra import classify,occurrences,size,signature,recover,HOLE
from .checks import syntax,readout,validate,score
from .future import sealed_bank
from .verify import adjudicate
from .run import plan_for
from .source import ROOT


def controls():
    p=plan_for("pilot");f=HOLE;b=("B",0);I=("L",b)
    examples=[(None,"UNKNOWN"),(f,"IDENTITY"),(I,"CONSTANT"),(("L",f),"CLOSED_GROWTH"),
              (("A",f,f),"OPEN_GROWTH"),(("L",("A",f,f)),"UNRESOLVED"),
              (("L",("A",("A",b,f),f)),"CLOSED_GROWTH")]
    for tree,tag in examples:
        need(classify(tree)==tag and (tree is None or syntax(tree)==(tag,occurrences(tree),size(tree))),"form")
    words={};count=0
    for n in range(11):
        for letters in product("PQ",repeat=n):
            w="".join(letters);z=signature(w);count+=1
            reduced="".join(q for j,q in enumerate(letters) if not j or letters[j-1]!=q)
            need(z==readout(w) and recover(z)==reduced and words.setdefault(tuple(z),reduced)==reduced,"transducer")
    need(count==2047 and len(words)==21 and signature("PQ")!=signature("QP"),"word multiplicity")
    rows=sealed_bank(p)["results"]
    ex=next(r for r in rows if r["assessment"]["verified"])
    G=ex["network"];item=deepcopy(G["tests"][ex["assessment"]["verified"][0]])
    i,j,b,v=item["indices"];N={(i,j),(i,v),(b,j)}
    edges=[deepcopy(u) for u in G["edges"] if tuple(u[:2]) in N]
    gap=next(q for q in G["gaps"] if q[:2]==[b,v]);code=gap[4];form=G["forms"][code]
    need(len(edges)==len(set(item["keys"]))==3 and form[1]=="CLOSED_GROWTH","pilot skeleton")
    # A real pilot triple with one *stipulated* first occurrence. Its purpose is
    # to exercise cohort roles, not to infer an actual developmental event.
    old={item["keys"][0],item["keys"][2]};added=item["keys"][1];new=old|{added}
    memory={"forms":{q[4]:None for q in edges if q[2] in old},"unresolved":[]}
    for e in edges:
        if e[2]==added:e[3]="first";e[5]="distinct"
    g={"terms":G["terms"],"edges":edges,"gaps":[[b,v,1,"CLOSED_GROWTH",code,[i,j],1,1,[i,j]]],
       "counts":{"edges":3,"missing_corners":1,"open_corner_paths":1,"closed_triples":1,
                 "emerging_closed_triples":1,"distinct_emerging_closed_triples":1},
       "forms":{code:form},"tests":[item]}
    def check(v):return validate(v,new,old,old,memory,ex["probe"],p,False)
    a=check(g);need(a["vote"] and a["eligible"]==1 and ex["assessment"]["vote"],"role control")
    # Exercise both aggregate directions using structural counts only.
    row={"active_red":list(old),"balanced":[],"network":G,"assessment":ex["assessment"],"memory":memory}
    trial={"terminal":{"active_red":list(new),"balanced":[]},"fresh_edges":{added:{"key":added}},"assessment":a,"network":g}
    both=score(row,trial);need(both["H1"] and both["H2"],"positive control")
    incomplete=deepcopy(g);incomplete["tests"][0]["checks"]={"status":"UNKNOWN"}
    need(not check(incomplete)["vote"] and check(incomplete)["unknown"]==1,"unknown vote")
    prior=deepcopy(memory);prior["unresolved"]=["stipulated"]
    for condition in ["unknown","represented"]:
        data=deepcopy(g);mem=deepcopy(prior if condition=="unknown" else memory)
        for e in data["edges"]:
            if e[2]==added:
                e[5]=condition
                if condition=="represented":mem["forms"][e[4]]=None
        data["gaps"][0][-2:]=[0,None];data["counts"]["distinct_emerging_closed_triples"]=0;data["tests"]=[]
        need(not validate(data,new,old,old,mem,ex["probe"],p,False)["vote"],"invalid novelty")
    bad=[]
    for kind in range(10):
        case=deepcopy(g);t=case["tests"][0];c=t["checks"]
        if kind==0:case["edges"][0][2]="v0==v0"
        if kind==1:case["edges"][0][3]="returned"
        if kind==2:case["edges"][0][5]="unknown"
        if kind==3:case["gaps"][0][3]="OPEN_GROWTH"
        if kind==4:case["forms"][code][2]+=1
        if kind==5:t["cost"]+=1
        if kind==6:t["keys"].reverse()
        if kind==7:c["finite_tests"][-1][1][1]+=1
        if kind==8:c["power_sizes"][-1]+=2
        if kind==9:c["Q"]=c["P"]
        try:check(case)
        except ValueError:bad.append(kind)
    need(bad==list(range(10)),"accepted damaged claim")
    for yes in range(7):
        trials=[{"seed":k,"scores":{"H1":k<yes,"H2":k<yes}} for k in range(6)]
        for field in ("H1","H2"):
            hit,status=adjudicate(trials,field,2)
            need(len(hit)==yes and (status=="SUPPORTED")== (yes>=2),"decision")
    return {"rejected":len(bad),"word_count":count,"coordinates":len(words),"both_votes":True,
            "classification_controls":len(examples),"thresholds":7,"example_seed":ex["seed"],
            "pilot_triple":item["keys"],"synthetic_roles_only":True,"negative_controls":["unknown_witness","unknown_prior","already_known"]}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z)
    print("controls",z["rejected"],z["word_count"],z["both_votes"])
