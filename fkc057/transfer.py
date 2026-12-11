"""Compare detached same-foundation law transfer against a paired self-library supply."""
from collections import Counter

from fkc045 import verify as V
from fkc046.run import blob
from fkc047.verify import finite_key
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc056.counterfactual import check_full,shadow,show


def tools(cp,ids):
    return [cp["id_key"][i] for i in ids]


def meaning(k,ks):
    return finite_key(equation(k),ks)


def history(logs,ks):
    return {meaning(z["child"],ks) for x in logs for t in x["relations"].values() for z in t["events"]}


def normalize(l,r):
    a=V.orient(V.T(l),V.T(r))
    if a is None:return None
    l,r,n=a
    ls,rs=V.size(l),V.size(r)
    return {"lhs":V.J(l),"rhs":V.J(r),"nvars":n,"lhs_size":ls,"rhs_size":rs,
            "status":"PROVED","tier":"unified_reducing" if ls>rs else "unified_balanced",
            "source":"fkc057_verified_supply","all_vars_retained":V.tvars(l)==V.tvars(r)}


def traits(row):
    return (row["lhs_size"]>row["rhs_size"],row["nvars"],row["lhs_size"],row["rhs_size"])


def structural_map(src_cp,src_tools,rcp,dst_tools):
    a,b=tools(src_cp,src_tools),tools(rcp,dst_tools)
    by={}
    for i,v in enumerate(b):
        by.setdefault(blob(v),i)
    out={i:by[blob(k)] for i,k in enumerate(a) if blob(k) in by}
    donor_values=L.tool_terms(src_cp,src_tools)
    recv_values=L.tool_terms(rcp,dst_tools)
    need(all(donor_values[i]==recv_values[j] for i,j in out.items()),
         "normalized key alignment is not extensional tool identity")
    return out,donor_values,recv_values


def mapped_pair(l,r,correspond):
    used=set()
    def go(t):
        if type(t) is int:
            used.add(t)
            return correspond[t]
        if t[0]=="V":
            return t
        return [go(t[0]),go(t[1])]
    try:
        row=normalize(go(l),go(r))
    except KeyError:
        return None,used
    return row,used


def raw_index(observed,ks):
    return {finite_key([r["lhs"],r["rhs"]],ks) for r in observed["red"]+observed["bal"]}


def select(receiver_anchor,donor_anchor,receiver_cp,observation,seen,maximum):
    recv,donor=receiver_anchor["final_checkpoint"], donor_anchor["final_checkpoint"]
    receiver_tools=observation["tools"]
    rk=tools(receiver_cp,receiver_tools)
    active=raw_index(observation,rk)
    from_donor=donor["online_theory"]["teids"]
    dmap,dvalues,rvalues=structural_map(donor,from_donor,receiver_cp,receiver_tools)
    old_recv=recv["online_endo_state"]["tool_eids"]
    smap,_,_=structural_map(recv,old_recv,receiver_cp,receiver_tools)
    considered=Counter()
    donor_rows={}
    for lane in ("active_red","active_bal"):
        for orig in donor["online_theory"][lane]:
            considered["donor_considered"]+=1
            row,used=mapped_pair(orig["lhs"],orig["rhs"],dmap)
            if row is None:
                considered["no_exact_vocabulary_or_orientation"]+=1
                continue
            d=finite_key([row["lhs"],row["rhs"]],rk)
            if d in active or d in seen:
                considered["already_known_by_recipient"]+=1
                continue
            source_eq=[orig["lhs"],orig["rhs"]]
            need(L.opens(source_eq,dvalues) and L.opens([row["lhs"],row["rhs"]],rvalues),
                 "failed independent donor/recipient mathematical transport proof")
            donor_rows.setdefault(d,{"key":kpair([row["lhs"],row["rhs"]]),"row":row,"donor_key":kpair(source_eq),
                                    "tool_bindings":[[i,dmap[i]] for i in sorted(used)]})
    available={}
    dormant={finite_key(equation(x),rk) for x in observation["kw"]["admission_gate_cfg"]["dormant_keys"]}
    for l,r,*_ in recv["online_endo_state"]["proved"]:
        row,_=mapped_pair(l,r,smap)
        if row is None:continue
        q=finite_key([row["lhs"],row["rhs"]],rk)
        if q in active or q not in seen or q in dormant:continue
        available.setdefault(q,{"key":kpair([row["lhs"],row["rhs"]]),"row":row,
                                "own_key":kpair([l,r])})
    matches=[]
    for _,a in sorted(donor_rows.items(),key=lambda x:(traits(x[1]["row"]),x[0])):
        p=traits(a["row"])
        choices=[]
        for k,b in available.items():
            j=traits(b["row"])
            if p[:2]==j[:2]:
                dist=(abs(p[2]-j[2]),abs(p[3]-j[3]))
                choices.append((sum(dist),dist,k))
        if not choices:
            considered["no_shape_lane_control"]+=1
            continue
        _,ds,k=min(choices); b=available.pop(k)
        need(L.opens([b["row"]["lhs"],b["row"]["rhs"]],rvalues),"receiver self-library proof failed")
        matches.append({"donor":a,"self":b,"size_distance":list(ds)})
        if len(matches)==maximum:break
    return matches, {"shared_tools":len(dmap),"donor_tools":len(from_donor),"receiver_tools":len(receiver_tools),
             "novel_aligned_donor_rules":len(donor_rows),"matches":len(matches),**considered}


def augment(obs,rows):
    kw={**obs["kw"],"delta_processed_keys":[p for p in obs["kw"]["delta_processed_keys"] if "==".join(p) not in rows]}
    result={"kw":kw,"tools":list(obs["tools"]),"red":obs["red"][:],"bal":obs["bal"][:]}
    for k,x in rows.items():
        need(k not in {kpair([d["lhs"],d["rhs"]]) for d in result["red"]+result["bal"]},
             "added law duplicates actual live premise")
        result["red" if traits(x)[0] else "bal"].append(x)
    return result


def children(trace,ks,seen,supply):
    out={}
    for e in trace["events"]:
        fid=meaning(e["key"],ks)
        participants=list(map(kpair,e["evidence"].get("parent_laws",[])))
        if fid not in seen and any(x in supply for x in participants):
            out.setdefault(fid,{"child":e["key"],"source":e["source"],"ordered_parents":participants,
                                "supplied_parents":[x for x in participants if x in supply],"ordinal":e["ordinal"]})
    return out


def experiment(receiver_anchor,donor_anchor,cp,original,obs,seen,maximum,tag):
    show(obs,original)
    pairs,est=select(receiver_anchor,donor_anchor,cp,obs,seen,maximum)
    native,bmeta,bcost=shadow(cp,obs,None,tag+"/native")
    check_full(original,native)
    out={"inputs":est,"matching":pairs,"baseline_verification":bmeta,"baseline_cost":bcost,
         "baseline_raw":len(native["raw"])}
    if not pairs:
        return {**out,"status":"NO_MATCHED_SUPPLY","donor_only_supported":[],"self_only_supported":[]}
    supplies={a:{x[a]["key"]:x[a]["row"] for x in pairs} for a in ("donor","self")}
    shadow_out={}
    ks=tools(cp,obs["tools"])
    for kind,rows in supplies.items():
        r,v,t=shadow(cp,augment(obs,rows),None,tag+"/"+kind)
        shadow_out[kind]=(r,children(r,ks,seen,rows),v,t)
    nd={meaning(k,ks) for k in native["raw"]}
    for arm in ("donor","self"):
        other="self" if arm=="donor" else "donor"
        r, c, proof, cost=shadow_out[arm]
        rival={meaning(k,ks) for k in shadow_out[other][0]["raw"]}
        only=[x for k,x in c.items() if k not in nd|rival]
        out.update({arm+"_only_supported":only,arm+"_verified_outputs":len(r["raw"]),
                    arm+"_explicit_new_children":len(c),arm+"_cost":cost,arm+"_reproof":proof})
    return {**out,"status":"COMPARED"}
