"""Pilot-only scout, not direct instrumentation or an additional FKC-091 test."""
import json
from functools import cache
from collections import Counter
from zipfile import ZipFile
from fkc053.verify import need
from fkc058.run import write
from fkc091.source import ROOT,operational,member
from fkc091.run import plan_for
from fkc091.access import Closure
from fkc091.witness import threshold
from .episodes import policy_events


def observe(d,log,events):
    start=min(map(int,log["law_provenance"]["periods"]));base=start-1
    names=set(d["actions"]);ledger=d["app_cache"];prev=[i for i,z in enumerate(d["id_period"]) if z<=base];cut=len(prev)
    lookup={(a,b):(i,r) for i,(a,b,r) in enumerate(ledger)}
    j=log["law_provenance"]["periods"][str(start)]["app"][0]
    c=Closure(names)
    for m,(a,b,y) in enumerate(ledger[:j]):c.add(m,a,b,y)
    @cache
    def original(i):
        if i in names:return 1
        a,b=d["id_pair"][i];return original(a)+original(b)
    @cache
    def walk(t):
        if type(t) is int:return t,1
        a,n=walk(t[0]);b,k=walk(t[1])
        return lookup[a,b][1],n+k
    @cache
    def tree(t):
        if type(t) is int:return True
        a=walk(t[0])[0];b=walk(t[1])[0]
        return lookup[a,b][0]<j and tree(t[0]) and tree(t[1])
    @cache
    def chosen(t):
        if type(t) is int:return True
        a=walk(t[0])[0];b=walk(t[1])[0]
        r=lookup[a,b][1]
        return d["id_pair"][r]==[a,b] and r not in names and chosen(t[0]) and chosen(t[1])
    reach=threshold(ledger[:j],names)
    initial={};changed={};perm=Counter()
    for m,(a,b,y) in enumerate(ledger[:j]):
        if y is not None and d["id_period"][y]>9 and y not in initial:
            initial[y]=reach(m+1,y)
    seen=set();res=Counter()
    def last(t):
        if type(t)==int:return -1
        return max(lookup[walk(t[0])[0],walk(t[1])[0]][0],last(t[0]),last(t[1]))
    def root(t):return lookup[walk(t[0])[0],walk(t[1])[0]][0]
    first_period={};last_period={}
    for r,(f,g,q) in enumerate(ledger[:j]):
        if q is not None and q>=2:first_period.setdefault(d["id_period"][q],r)
    for r in first_period:
        last_period[r]=first_period.get(r+1,j)
    frontier={int(k):v["app"][0] for k,v in log["law_provenance"]["periods"].items()}
    for k,(p,e,l,i,a,b,y,u,v,height) in enumerate(events):
        nextrow=frontier[p];frontier[p]=max(i+1,nextrow)
        if i!=nextrow:continue
        if y is None or y<cut or d["id_pair"][y]!=[a,b] or d["id_period"][y]!=p or y in seen:continue
        seen.add(y);res["samepair_period"]+=1
        if a>=cut or b>=cut:continue
        res["both_prior"]+=1
        if not (tree(u) and tree(v)):continue
        res["both_earlier_edges"]+=1
        if all(i in names or d["id_period"][i]<=9 for i in [a,b]):continue
        res["has_late"]+=1
        if chosen(u) and chosen(v):continue
        res["alternate"]+=1
        if original(a)+original(b)<=5:continue
        res["initial_too_long"]+=1
        if any(i not in names and d["id_period"][i]>9 and original(i)>walk(t)[1] and not chosen(t) for i,t in [(a,u),(b,v)]):
            res["shorter_late"]+=1
        for ix,t,other,other_t in ((a,u,b,v),(b,v,a,u)):
            if ix not in initial or not initial[ix]:continue
            birth=initial[ix];now=walk(t)[1];sib=c.size(other)
            if birth<=now:continue
            perm["genuinely_shorter"]+=1
            if birth+sib>5:
                end_birth=last_period[d["id_period"][ix]]
                perm["still_absent_after_period"]+=int(reach(end_birth,ix)+sib>5)
                perm["last_row_after_birth_period"]+=int(last(t)>=end_birth)
                perm["last_is_internal"]+=int(last(t)>root(t))
                perm["new_root_pair"]+=int(root(t)>=end_birth)
                perm["shorter_than_four"]+=int(now<4)
                perm["birth_was_five"]+=int(birth>=5)
                perm["zero_height"]+=int(height==0)
                perm["too_long_before"]+=1
                follow=[dict(step=z[2],inputs=[z[4],z[5]],result=z[6],
                             new_pair=z[6] is not None and d["id_period"][z[6]]==p and
                             d["id_pair"][z[6]]==list(z[4:6]),height=z[-1]) for z in events[k+1:k+5] if z[1]==e]
                changed.setdefault(y,[]).append(dict(episode=e,step=l,period=p,prefix=i,inputs=[a,b],terms=[u,v],
                        reused=ix,first_available=birth,actual=now,sibling=other,cheapest_sibling=sib,
                        born=d["id_period"][ix],follow=follow))
    groups=[]
    for low,high in [(1,9),(10,280),(281,312),(313,316),(317,320),(321,324)]:
        cohort={x for x,i in enumerate(d["id_period"]) if low<=i<=high}-names
        used={i for p,e,l,j,a,b,y,*_ in events for i in (a,b) if i in cohort and d["id_period"][i]<p}
        returned={y for p,e,l,j,a,b,y,*_ in events if y in cohort and d["id_period"][y]<p}
        groups.append([low,high,len(cohort),len(used),len(returned)])
    return dict(episode_applications=len(events),formation_counts=res,prefix_counts=perm,changes=changed,
                later_use=groups,columns=["from","to","nonactions","strictly_later_operand","strictly_later_return"])


def main():
    p=plan_for("pilot");d=ROOT/"results";out=[]
    for item in json.loads((d/"pilot_archive_receipts.json").read_bytes()):
        seed,=item["seeds"];need(seed in p["seeds"],"not a pilot")
        before=operational(p,seed)[0]["final_checkpoint"]
        with ZipFile(d/item["name"]) as z:
            def read(k):return member(z,item,f"{seed}/shared-P324.{k}.json.gz")[0]
            after=read("checkpoint")["final_checkpoint"];log=read("trace")
        steps=[];events=policy_events(before,after,log,steps)
        result=observe(after,log,events);print(seed,len(steps),len(events),result["prefix_counts"])
        out.append(dict(seed=seed,steps=len(steps),**result))
    write(d/"posthoc_pilot_opportunity.json",out)


if __name__=="__main__":main()
