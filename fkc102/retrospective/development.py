"""Nonvoting interpretation of actual knowledge histories. Never issue a trial."""
from collections import Counter
from io import BytesIO
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from hashlib import sha256
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from ..source import ROOT
from ..archive import logical
from ..retention import results
import gzip,json

def interpret(row):
    s=row["seed"];seals=row["binding"];c=row["cohort"]
    stream=logical(ROOT/"results"/seals["name"],seals,"raw",c,s)
    histories={};trials=[];cost=Counter()
    with ZipFile(BytesIO(stream))as z:
        for arm in ("W","M","J"):
            file=f"{s}/{arm}.json.gz";data=z.read(file)
            need(sha256(data).hexdigest()==seals["members"][file],"member pin")
            obs=json.loads(gzip.decompress(data));cp=obs["state"]
            need(obs["latest"]==row["terminal"][arm]["state_digest"],"wrong trajectory")
            raw=cp["app_cache"];keys=list(map(digest,cp["id_key"]));names=cp["online_theory"]["teids"]
            need(len(set(keys))==len(keys),"nonunique normalized identifiers")
            start=min(map(int,obs["periods"]))
            pages={e["period"]:e for e in cp["inquiry"]["pages"]if e["period"]>=start}
            pairs={(a,b):(j,k)for j,(a,b,k)in enumerate(raw)}
            tick={j:t for t in pages for j in range(*obs["periods"][str(t)][:2])}
            directed={(x,y):[t,q["proposal"]]for t,v in pages.items()for q in v["plans"]for x,y in [q["pair"]]}
            histories[arm]=(set(keys),{(keys[a],keys[b]):[i,tick.get(i),directed.get((a,b))]for (a,b),(i,r)in pairs.items() if r is not None})
            def old(term,cut):
                if type(term)is int:return names[term]
                left,right=(old(x,cut)for x in term)
                if left is None or right is None:return None
                i,answer=pairs.get((left,right),(cut,None))
                return answer if i<cut else None
            for v in row["outcome"]["details"][arm]["observed"]:
                if not v["residual"]:continue
                t,j,r=v["t"],v["j"],v["row"];w=pages[t]
                plan=w["plans"][j];b=plan["bridge"];pos=plan["side"]
                cut=w["rows_before"];ob=w["trials"][j]
                ins=V.T(plan["ground"][pos]);trial=ins;rewrite=[]
                for label,path in b["route"]:
                    u,v2=V.parse_key(label);ctx=V.get_at(trial,path);env={}
                    need(V.match(u,ctx,env),"not an actual shortening step")
                    replacement=V.subst(v2,env)
                    previous,current=old(ctx,cut),old(replacement,cut)
                    if previous is not None and current is not None:need(previous==current,"conflicting names")
                    rewrite.append([label,path,previous,current])
                    trial=V.put_at(trial,path,replacement)
                need(V.J(trial)==b["reduced"],"changed route")
                a,h,y=raw[r];need([a,h]==plan["pair"] and y==v["answer"],"physical result")
                next_uses=[]
                fresh=y>=w["bank_before"]and not any(u[-1]==y for u in raw[cut:r])
                if fresh:
                    for k in range(r+1,len(raw)):
                        x1,x2,z1=raw[k]
                        if y not in (x1,x2):continue
                        next_uses.append([k,tick[k],x1,x2,z1,k>=ob["after"],tick[k]>t])
                arr=[old(q,cut)for q in ins]
                let=next(([i,k["resolution_kind"]]for i,k in enumerate(obs["feedback"].get(str(t),[]))
                          if k["fi"]==a and k["ai"]==h),None)
                candidates=[q for q in cp["joint_review"]["pages"]if q["period"]>=t]
                native=[(q["period"],i,e["child"])for q in candidates for i,e in enumerate(q["receipts"])
                        if e["child"]==plan["proposal"]]
                trials.append(dict(arm=arm,t=t,slot=j,row=r,input_key=[keys[a],keys[h]],answer_key=keys[y],key=plan["proposal"],
                            early=arr,changes=rewrite,hidden_subterm=any(x is None for x in arr),
                            new_input_by_plan=fresh,later=next_uses,truth=v["decision"],online=let,
                            origin=[q for q in v["first"]],later_exact_literal=native,original=plan["ground"],
                            short=b["final"],prediction=plan["prediction"],answer=y,arg=b["input"]))
            del obs,cp,raw,pairs,keys
    for u in trials:
        nm=u.pop("answer_key");pair=tuple(u.pop("input_key"))
        u["other"]={a:dict(pair=h.get(pair),same_answer_in_bank=nm in vals)for a,(vals,h)in histories.items()if a!=u["arm"]}
        u["W_only_outcome"]=u["arm"]=="W"and not any(v["same_answer_in_bank"]for v in u["other"].values())
        if u["arm"]!="W":continue
        cost["W_questions"]+=1
        cost["W_unexecuted_operand"]+=u["hidden_subterm"]
        cost["W_absent_J_pair"]+=u["other"]["J"]["pair"]is None
        cost["W_changed_unseen"]=cost["W_changed_unseen"]+any(w[2]is None and "v"in w[0]for w in u["changes"])
        cost["W_new_answer_since_commitment"]+=u["new_input_by_plan"]
        cost["W_not_found_in_either_other_bank"]+=u["W_only_outcome"]
        cost["W_later_period_input"]+=any(h[-1]for h in u["later"])
    return dict(seed=s,counts=dict(cost),trials=trials)

if __name__=="__main__":
    a=process_time();t=perf_counter()
    data=json.loads((results("confirmatory")/"confirmatory_verification.json").read_bytes())
    need(data["complete"]and data["status"]=="PASSED","no group adjudication")
    reports=[interpret(z)for z in data["lineages"]]
    print(json.dumps(dict(descriptive="Earlier known substitution vs unmeasured inner operand; actual trajectories only. No exclusive global access.",
             histories=reports,cpu_s=process_time()-a,wall_s=perf_counter()-t,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),
             sort_keys=True,separators=(",",":")))
