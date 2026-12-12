"""Descriptive sensitivity only, proposed after reading 92143's primary report.
No new normalization, additional trial, selection effect or endpoint vote.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from fkc053.verify import need
from ..source import ROOT

def compare(q):
    menu=q["alternatives"]
    heads={x["head"]:x for x in menu}
    need(len(heads)==len(menu),"duplicate head")
    # The stored order is already the exact blinded order. max() preserves
    # it for ties. All eligibility tests, including no known objection,
    # apply to every estimate; this is not a blind ungated alternative.
    wide=max(menu,key=lambda k:k["observed_outputs"])
    r=max(menu,key=lambda k:k["covered"]);b=menu[0]
    need(q["R"]==r["head"] and q["B"]==b["head"],"changed order or score")
    eligible=[k for k in menu if k["result"]=="TRUE"]
    total=len(menu);unknown=[k for k in menu if k["result"]=="UNKNOWN"]
    known_false=sum(v["result"]=="FALSE"for v in menu)
    direct=Counter(k["result"] for k in menu)
    return dict(seed=q["seed"],t=q["t"],slot=q["slot"],parent=q["parent"],docket=q["docket"],
        actor=q["arm"],first=q["first"],actual=q["outcome"],eligible_heads=total,
        true_heads=len(eligible),unknown=len(unknown),false_heads=known_false,verdicts=dict(direct),
        any_varied_shown=any(x["answers"]>1 for x in menu),
        true_with_slot=[x["head"]for x in eligible if x["free"]],
        true_varied=[x["head"]for x in eligible if x["answers"]>=2],
        R=r["head"],B=b["head"],W=wide["head"],
        ranking={name:dict(head=x["head"],matches=x["covered"],distinct=x["observed_outputs"],
                            result=x["result"],answers=x["answers"],term=x.get("key"))
                 for name,x in (("R",r),("W",wide),("B",b))},
        guide_leads=r["covered"]>wide["covered"],
        guide_also_widest=r["observed_outputs"]==wide["observed_outputs"],
        common_uniform_true_lower=len(eligible)/total,common_uniform_true_upper=(len(eligible)+len(unknown))/total)

def summary(rows):
    different=[x for x in rows if x["R"]!=x["W"]]
    return dict(menus=len(rows),same_guide_wide=len(rows)-len(different),
        same_guide_blind=sum(x["R"]==x["B"] for x in rows),
        guide_among_widest=sum(x["guide_also_widest"]for x in rows),
        guide_strict_coverage_advantage=sum(x["guide_leads"]for x in rows),
        first_proofs=sum(x["first"] for x in rows),
        first_matches_W=sum(x["first"]and x["R"]==x["W"]for x in rows),
        first_not_W=sum(x["first"]and x["R"]!=x["W"]for x in rows),
        viable=sum(x["true_heads"]>0 for x in rows),
        selected_true=sum(x["ranking"]["R"]["result"]=="TRUE" for x in rows),
        selected_true_received=dict(Counter(x["actual"] for x in rows if x["ranking"]["R"]["result"]=="TRUE")),
        selected_true_never_first=sum(not x["first"] and x["ranking"]["R"]["result"]=="TRUE" for x in rows),
        viable_but_false_pick=sum(x["true_heads"]>0 and x["ranking"]["R"]["result"]=="FALSE" for x in rows),
        viable_but_not_established_pick=sum(x["true_heads"]>0 and x["ranking"]["R"]["result"] not in ("TRUE","FALSE") for x in rows),
        viable_but_no_varied_oracle=sum(x["true_heads"]>0 and not x["true_varied"] for x in rows),
        viable_but_no_argument_sum=sum(x["true_heads"]>0 and not x["true_with_slot"] for x in rows),
        first_requiring_argument=sum(x["first"]and x["R"]in x["true_with_slot"] for x in rows),
        oracle_no_positive_eligible=sum(not x["true_heads"] and x["false_heads"]==x["eligible_heads"] for x in rows),
        zero_true_no_unknown_including_unorientable=sum(x["true_heads"]+x["unknown"]==0 for x in rows),
        no_oriented_menu=sum(x["verdicts"].get("NOT_ORIENTED",0)==x["eligible_heads"]for x in rows),
        empty_unresolved=sum(x["true_heads"]==0 and x["unknown"]>0 for x in rows),
        varied=sum(x["any_varied_shown"]for x in rows),viable_with_varied=sum(bool(x["true_varied"])for x in rows),
        viable_normal_free_slot=sum(bool(x["true_with_slot"])for x in rows),
        oracle={n:dict(Counter(x["ranking"][n]["result"]for x in rows))for n in ("R","W","B")},
        difference=dict(Counter(x["ranking"]["R"]["result"]+"/"+x["ranking"]["W"]["result"]for x in different)),
        uniform_expected_true_count_interval=[sum(x["common_uniform_true_"+q]for x in rows)for q in ("lower","upper")])

def main():
    base=ROOT/"retrospective";source=(base/"availability.json").read_bytes();d=json.loads(source)
    need(d["policy"]=="NONVOTING_ACTOR_MENU_ONLY","unavailable sensitivity")
    seen={(q["seed"],q["arm"],q["t"],q["slot"]):q for q in d["records"]}
    common=[]
    for (s,m,t,i),q in sorted(seen.items()):
        if m!="R"or t!=164:continue
        other=seen[(s,"B",t,i)]
        need(q["docket"]==other["docket"]and q["alternatives"]==other["alternatives"],"not actually matched")
        common.append(compare(q))
    by_seed={s:summary([q for q in common if q["seed"]==s])for s in sorted(set(k[0]for k in seen))}
    guide=[compare(x)for x in d["records"]if x["arm"]=="R"]
    return dict(status="POSTHOC_DESCRIPTIVE_ONLY",availability_sha=sha256(source).hexdigest(),
            first_matched_summary=summary(common),first_by_seed=by_seed,R_trajectory_all=summary(guide),
            first_matched=common,all_R=guide)
if __name__=="__main__":
    start=process_time();w=perf_counter()
    item=main()
    item.update(cpu_s=process_time()-start,wall_s=perf_counter()-w,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    print(json.dumps(item,separators=(",",":"),sort_keys=True))
