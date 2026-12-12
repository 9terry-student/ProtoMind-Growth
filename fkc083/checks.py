"""A second pass determines exact set inclusion and world-level outcomes from the individual certificates."""
from collections import Counter
from fkc045 import verify as V
from fkc053.verify import need
from fkc077.space import only_named


def inclusion(rows,one=False):
    states={x["status"] for x in rows}
    if one:return "YES" if not (states-{"ONE"}) else "NO"
    if "NO" in states:return "NO"
    return "UNKNOWN" if "UNKNOWN" in states else "YES"


def relation(older,later):
    if "UNKNOWN" in (older,later):return "UNRESOLVED"
    if older=="YES" and later=="YES":return "EQUAL"
    if older=="NO" and later=="NO":return "INCOMPARABLE"
    return "STRICT_GROWTH" if older=="YES" else "STRICT_LOSS"


def score(row,trial):
    old=set(row["online"]);new=set(trial["online"])
    gone=trial["dropped"];added=trial["entered"];filtered=trial["without_N"]
    need(gone.keys()==old-new and added.keys()==new-old and len(old)==len(row["online"]) and
         len(new)==len(trial["online"]),"missing or repeated rule")
    width=len(row["tool_eids"]);N=set();prior=set(trial["earlier_terminal"]);fresh=set(trial["first"])
    need(new==prior|fresh and not prior&fresh and fresh<=added.keys(),"bad stage distinction")
    counts=Counter(common=len(old&new),before=len(old),after=len(new),dropped=len(gone),entered=len(added),first=len(fresh))
    for group,z in [("old",gone),("new",added)]:
        for k,w in z.items():
            a=w["transfer"];s=a["status"]
            need(s in {"ONE","MANY","NO","UNKNOWN"},"invalid verdict")
            counts[group+"_"+s]+=1
            if s=="NO" and len(a["closed_candidates"])==1:counts[group+"_isolated"]+=1
            if s in {"ONE","MANY"}:
                need(s==("ONE" if len(a["trace"])==1 else "MANY") and a["trace"] and
                     set(t[0] for t in a["trace"])<=(new if group=="old" else old),"unknown transfer rule")
                counts[group+"_inner_one"]+=int(s=="ONE" and bool(a["trace"][0][1]))
                counts[group+"_root_one"]+=int(s=="ONE" and not a["trace"][0][1])
            need(w["validity"] in {"DUAL","UNKNOWN"},"invalid validity label")
            if w["validity"]=="UNKNOWN":counts[group+"_semantic_unknown"]+=1
            if group=="old":continue
            before=all(only_named(t,width) for t in V.parse_key(k))
            need(before==w["old_vocabulary"] and (k in fresh)==bool(w["first_receipt"]),"fresh key metadata")
            if k in fresh:need(w["first_receipt"]["key"]==k,"wrong birth")
            if k in fresh and before and s=="NO" and w["validity"]=="DUAL":N.add(k)
    need(sorted(N)==trial["N"],"different genuinely new set")
    kept={k for k,z in gone.items() if z["transfer"]["status"] in {"ONE","MANY"}}
    need(filtered.keys()==kept,"missing exclusion probes")
    dependent=[]
    for k,z in filtered.items():
        verdict=z["status"];need(verdict in {"ONE","MANY","NO","UNKNOWN"},"invalid reduced result")
        counts["without_N_"+verdict]+=1
        used={t[0] for t in gone[k]["transfer"]["trace"]}
        if verdict in {"ONE","MANY"}:
            need(not {t[0] for t in z["trace"]} & N,"forbidden new rule in filtered proof")
        elif verdict=="NO":
            need(bool(used&N),"exclusion contradicts full trace")
            if gone[k]["validity"]=="DUAL":dependent.append(k)
    scopes={}
    for label,one in [("step",True),("finite",False)]:
        a=inclusion([z["transfer"] for z in gone.values()],one)
        b=inclusion([z["transfer"] for z in added.values()],one)
        scopes[label]={"old_leq_new":a,"new_leq_old":b,"relation":relation(a,b)}
    counts.update(genuinely_new=len(N),dependents=len(dependent))
    yes=scopes["finite"]["relation"]=="STRICT_GROWTH" and bool(N)
    return {"counts":dict(counts),"relations":scopes,"H1":yes,"H2":bool(dependent),"dependent_keys":sorted(dependent)}
