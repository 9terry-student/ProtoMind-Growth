"""Observe actual novel native proof ancestry, not synthetic learner targets."""
from collections import Counter

from fkc046.run import blob
from fkc053.verify import kpair,need
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning


def reviews(traces):
    last=-1
    for trace in traces:
        for t,line in sorted(trace["relations"].items(),key=lambda item:int(item[0])):
            tick=int(t)
            need(tick>last,"not one continuous chronology")
            last=tick
            yield tick,line,trace["calls"].get(t),trace["audit"].get(t,{}).get("cycle")


def observed_old(traces,cp,keys,first):
    fingerprint=lambda k:meaning(k,keys)
    known={}
    def remember(k,t,label,origin):
        known.setdefault(fingerprint(k),{"key":k,"period":t,"lane":label,"source":origin,
                                         "actual_historic_construction":label in ("extract","expand","revision")})
    for t,r,call,cyc in reviews(traces):
        need(t<=first,"future evidence entered historical novelty")
        for e in r["events"]:remember(e["child"],t,e["lane"],e["source"])
        if call:
            for k in call["raw"]:remember(k,t,"recorded_raw","untyped")
        if cyc:
            for category in ("carried_in_keys","active_out_keys","dormant_out_keys","expansion_input_keys"):
                for k in cyc[category]:remember(k,t,"inventory",category)
    for box in ("active_red","active_bal","dormant_red","dormant_bal"):
        for e in cp["online_theory"][box]:remember(row_key(e),first,"inventory",box)
    return known


def trace_growth(traces,origin,keys,previous,p):
    boundary=p["boundary"];wanted=p["required_future_links"]
    old=observed_old(previous,origin,keys,boundary)
    known=old.copy();chains={};steps={};active={};first_witness={};hist=Counter();candidate=[]
    term=lambda k:meaning(k,keys)
    for tick,rg,call,cy in reviews(traces):
        need(tick in p["blocks"] and call is not None and cy is not None,"unrecorded expected native review")
        tally=Counter();steps[tick]=tally
        retained=set(cy["carried_in_keys"])
        exposed={kpair(x) for group in ("red","bal") for x in call["context"][group]}
        usable=retained&exposed
        after={term(k) for k in cy["active_out_keys"]};active[tick]=after
        def pre(k,label):
            known.setdefault(term(k),{"key":k,"period":tick,"lane":label,"actual_historic_construction":False})
        for e in rg["events"]:
            if e["lane"]=="extract":
                t=term(e["child"])
                if t not in known:tally["first_endogenous_extractions"]+=1
                pre(e["child"],"extract")
        for w in exposed:pre(w,"previously_available_input")
        for e in call["events"]:
            k=e["key"];x=term(k)
            if x in known:
                tally["repeated_or_preknown_native_expansions"]+=1
                continue
            parents=[kpair(y) for y in e["evidence"].get("parent_laws",[])]
            allowed=[]
            for i,y in enumerate(parents):
                if y not in usable:continue
                m=term(y);b=known.get(m)
                if b is None or b["period"]>=tick:continue
                if m in old and old[m]["actual_historic_construction"]:
                    q={"root":old[m],"links":[]}
                elif m in chains:
                    q=chains[m]
                else:continue
                child={"key":k,"period":tick,"ordinal":e["ordinal"],"source":e["source"],
                        "parent":y,"parent_role_index":i,"ordered_parents":parents}
                allowed.append({"root":q["root"],"links":[*q["links"],child]})
            if allowed:
                z=min(allowed,key=lambda q:(-len(q["links"]),blob(q)))
                chains[x]=z
                d=len(z["links"]);hist[d]+=1
                tally[f"first_new_depth_{d}"]+=1
            tally["first_native_expansions"]+=1
            tally["first_native_expansions_active_at_birth"]+=int(x in after)
            first_witness[x]={"key":k,"period":tick,"ordinal":e["ordinal"]}
            known[x]={"key":k,"period":tick,"lane":"expand","actual_historic_construction":False}
        for k in call["raw"]:pre(k,"native_raw")
        for e in rg["events"]:
            if e["lane"]!="expand":pre(e["child"],"native_"+e["lane"])
        for branch in ("active_out_keys","dormant_out_keys"):
            for k in cy[branch]:pre(k,branch)
        tally["actual_active_laws"]=len(after)
    for x,z in sorted(chains.items(),key=lambda kv:(kv[1]["links"][-1]["period"],kv[1]["links"][-1]["key"])):
        if len(z["links"])<wanted:continue
        birth=first_witness[x]["period"]
        trajectory=[[t,x in active[t]] for t in sorted(active) if t>=birth]
        candidate.append({"proof":z,"active_trajectory":trajectory,
                          "qualifying":len(trajectory)>=2 and all(w for _,w in trajectory)})
    return {"historical_forms":len(old),"historical_actual_receipt_forms":sum(x["actual_historic_construction"] for x in old.values()),
            "first_new_depth_counts":{str(x):n for x,n in sorted(hist.items())},
            "review_census":{str(t):n for t,n in sorted(steps.items())},"deep_chains":candidate,
            "persistent_deep_chains":sum(x["qualifying"] for x in candidate)}
