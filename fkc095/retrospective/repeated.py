"""Post-seal descriptive statistics about earlier factual objections and proof origins.
Only reconstructed earlier proposal menus; no period replay or policy training.
"""
import json,sys
from collections import Counter
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from types import SimpleNamespace as NS
from time import process_time,perf_counter
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need,raw
from protomind_core.core import PersistentEndoState
from fkc095.source import plan_for,source
from fkc095.archive import put_atomic,read
from fkc095.choice_audit import PriorEvidence,derive

def examine(p,home,s):
    old,_,state=source(p,s)
    docs,_=read(p,home,s);doc=docs["U"]
    cp=doc["state"];past=cp["app_cache"];b=p["boundary"]
    n=len(old["app_cache"]);names=old["online_theory"]["teids"]
    prior=old["online_law_snapshot"]
    need(doc["original"]==state and past[:n]==old["app_cache"] and cp["online_theory"]["teids"]==names,
         "changed initial identity")
    early={raw(t)for t in prior["laws"]}
    ext=PersistentEndoState.from_dict(old["online_endo_state"])
    excluded=set(old["inquiry"]["excluded"])
    born={r["child"] for page in old["joint_review"]["pages"] for r in page["receipts"]}
    stats=Counter();seen=set();bad={};objections=[];all_rows=[];proofs=[]
    index={(x,y,z):j for j,(x,y,z)in enumerate(past)}
    for page in cp["inquiry"]["pages"]:
        t=page["period"];cut=page["rows_before"];sel=page["search"]
        for f in sel["checks"]:stats["screen_"+f[0]]+=1
        if t<=b+4:
            cache={(a,y):z for a,y,z in past[:cut]}
            view=NS(cfg=NS(**old["config"]),actions=old["actions"],app_cache=cache,id_pair=cp["id_pair"],
                    _online_endo_state=ext,online_theory=NS(teids=names),online_law_snapshot=prior)
            menu,info=derive(view,t,born,excluded,64)
            need(digest(menu)==sel["menu"] and all(info[k]==sel[k]for k in info),"different menu")
            scan=PriorEvidence(view)
            need([scan.classify(q)for q in menu]==sel["checks"],"different screen")
            totals=Counter()
            for q,event in zip(menu,sel["checks"],strict=True):
                key=q["proposal"];prior_bad=bad.get(key)
                totals["occurrences"]+=1
                if key in seen:totals["repeat"]+=1
                seen.add(key)
                if prior_bad:totals["already_objected"]+=1
                if event[0]!="COUNTER":continue
                totals["counter"]+=1
                if prior_bad:
                    totals["repeat_objection"]+=1
                    if event==prior_bad[1]:totals["same_witness_as_first"]+=1
                else:bad[key]=(t,event)
                objections.append({"period":t,"earliest":bad[key][0],"key":key,"reason":event})
            for a,b1 in totals.items():stats["initial_"+a]+=b1
            all_rows.append({"period":t,"counts":dict(totals)})
            for row in page["trials"]:
                if row["status"]=="COUNTEREXAMPLE":excluded.add(page["plans"][row["slot"]]["proposal"])
        for entry in sel["resolved"]:
            result=entry["result"]
            if result["kind"]!="EXPLAIN":continue
            proof=result["proof"];rows=[]
            for branch in proof["branches"]:
                for ph in ("before","then"):
                    for rec in branch[ph]:
                        rows.extend(index[tuple(a)]for a in rec[-1])
            need(all(j<cut for j in rows),"future operand")
            old_ingredients=all(j<n for j in rows) and set(proof["parents"])<=early
            proofs.append({"period":t,"key":entry["question"]["proposal"],"rows":rows,
                           "parents":proof["parents"],"in_initial_snapshot":old_ingredients})
            stats["all_proofs"]+=1
            stats["old_ingredients"]+=int(old_ingredients)
    stats["initial_unique_rejections"]=len(bad)
    stats["initial_unique_questions"]=len(seen)
    return {"seed":s,"screens":all_rows,"objections":objections,"counts":dict(stats),"proofs":proofs}

def run(home,c):
    start=process_time();wall=perf_counter();p=plan_for(c)
    groups=[examine(p,home,s)for s in p["seeds"]]
    total=sum((Counter(g["counts"]) for g in groups),Counter())
    data={"cohort":c,"measure":"EXPLORATORY only. First four periods for exact recurring pending IDs. Scores unchanged.",
          "counts":dict(total),"histories":groups,"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
          "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    put_atomic(home/(c+"_repeated.json"),blob(data)+b"\n")
    print(c,dict(total),data["cpu_s"],flush=True)
if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2])
