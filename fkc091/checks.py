"""Access bounds are cardinality arguments. A missing result is never assumed impossible."""
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import need
from .catalogue import H,domain,bound
from .witness import validate_catalogue


def extent(tree,alphabet,cut):
    if type(tree) is int:
        need(tree in alphabet,"not a primitive or promoted leaf")
        return [tree]
    j,l,r=tree
    need(0<=j<cut,"missing earlier computation")
    return extent(l,alphabet,cut)+extent(r,alphabet,cut)


def values(trial,n,again=False):
    return {r["value"] for r in trial["births"] if r["status"]=="NEW_VALUE" and r["leaves"]<=n
            and (not again or r["corroborated"])}


def score(r,t):
    b=r["catalogue"];alphabet={0,1,*r["tool_eids"]}
    need(t["seed"]==r["seed"] and t["inventory"]==digest(b)==r["seal"] and validate_catalogue(b)
         and t["raw_start"]==r["prefix"] and r["prior_ids"]==t["before"] and
         t["new_ids"]==len(t["births"])==t["after"]-t["before"] and
         [z["receipt"][2] for z in t["births"]]==list(range(t["before"],t["after"])),"incomplete inventory")
    c=Counter();c["new_ids"]=t["new_ids"];prev=t["raw_start"]-1
    for z in t["births"]:
        j=z["row"];a,g,y=z["receipt"];m,n=z["operand_costs"]
        size=m+n if m and n and m+n<=H else None;end=z["terminal_cost"];p=z["period"];status=z["status"]
        need(prev<j<t["raw_end"] and r["period"]<p<=r["period"]+4 and z["subsequent_period"]==(p<r["period"]+4)
             and size==z["leaves"] and a<y and g<y and
             (not size or 1<end<=size) and (z["tree"] is None)==(size is None)
             and (status=="NO_SHORT_TREE")== (size is None)
             and status in ("NEW_VALUE","OLD_MEANING","LIMIT","NO_SHORT_TREE")
             and (z["value"] is not None)==(status in ("NEW_VALUE","OLD_MEANING")),"changed event")
        prev=j;c[status]+=1
        if size:
            row,left,right=z["tree"];aa=extent(left,alphabet,j);bb=extent(right,alphabet,j)
            need(row==j and (len(aa),len(bb))==(m,n),"witness length")
        tries=z["later_attempts"];works=z["later_successes"];proved=z["corroborated"]
        need(set(proved)<=set(works)<=set(tries) and tries==sorted(set(tries)) and
             all(j<k<t["raw_end"] for k in tries) and (not tries or z["subsequent_period"]),"invalid later use")
        if status!="NEW_VALUE":continue
        c["certified_"+str(size)]+=1;c["reduced_leaf_cost"]+=int(end<size)
        c["multiple_name_slots"]+=int(sum(v>1 for v in aa+bb)>=2)
        c["multiple_distinct_names"]+=int(len(set(aa+bb)-{0,1})>=2)
        for label in ["all",("room" if size<H else "full")]:
            c[label+"_with_followup"]+=int(z["subsequent_period"])
            c[label+"_attempted"]+=bool(tries);c[label+"_later_success"]+=bool(works)
            c[label+"_later_checked"]+=bool(proved)
    summaries={str(k):bound(values(t,k),b,k) for k in (3,4,5)}
    three=values(t,3);good,uncertain=domain(b,3)
    individual=sorted(three-good) if not uncertain else []
    for limit in (3,4,5):
        summary=summaries[str(limit)]
        yes=set();unknown=set()
        for q in b["parts"]:
            if not q["charge"] or q["leaves"]<=limit:
                yes.update(v for v,flag,k in q["terms"] if flag)
                unknown.update(v for v,flag,k in q["terms"] if not flag)
        actual=values(t,limit)
        need(summary["values"]==len(actual) and summary["not_in_resolved"]==sum(x not in yes for x in actual)
             and summary["lower_bound"]==max(0,len(actual)-len(actual&yes)-len(unknown)),"wrong bound")
    c["distinct_new_values"]=len(values(t,H));c["identified_at_three"]=len(individual)
    return {"H1":summaries["4"]["lower_bound"]>0,"counts":dict(c),"limits":summaries,
            "specific_three":individual,"later_room_bound":bound(values(t,4,True),b,4)}


def combined(rows,pool):
    complete=set(pool["resolved"]);unpaid=set(pool["residuals"])
    actual={x["seed"]:values(x["trial"],H) for x in rows}
    def assess(seeds):
        new=set().union(*(actual[s] for s in seeds));outside=new-complete
        return {"values":len(new),"unmatched":len(outside),"lower_bound":max(0,len(outside)-len(unpaid)),
                "digest":digest(sorted(outside))}
    all_cases=assess(actual)
    alternatives={str(s):assess(actual.keys()-{s}) for s in actual}
    # This check does not infer the identities of unresolved programs.
    unmatched=set().union(*(v-complete for v in actual.values()))
    arrivals=Counter(v for group in actual.values() for v in group-complete)
    need(set(arrivals)==unmatched,"domain disagreement")
    for s,cases in actual.items():
        alone=sum(arrivals[v]==1 for v in cases-complete)
        need(alternatives[str(s)]["lower_bound"]==max(0,len(unmatched)-alone-len(unpaid)),"omission bound disagreement")
    yes=bool(all_cases["lower_bound"] and all(x["lower_bound"] for x in alternatives.values()))
    return {"H2":yes,"pooled":all_cases,"leaving_out":alternatives,"names":pool["size"],
            "syntax":pool["trees"],"resolved":len(complete),"unresolved":len(unpaid)}
