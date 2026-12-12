"""Detached policy interpretation for new pilot periods, not a second learner or claims about past phases."""
from collections import Counter
from itertools import accumulate
from random import Random
from fkc053.verify import need


def packed(a):return tuple(map(packed,a)) if isinstance(a,list) else a


def policy_events(before,after,log,actions=None):
    """Sample no new tasks. Rebuild the recorded survival policy's exact action choices from the two endpoints."""
    c=before["config"];q=before["policy_state"];w=after["policy_state"]
    acts=before["actions"];na=1+len(acts)
    need(c["policy_mode"]=="survival" and c["horizon"]==9 and c["flush_final_batch"] and c["policy_retain"]
         and acts==after["actions"] and q["na"]==w["na"]==na and len(q["marg"])==na
         and not any(q[k] or w[k] for k in ("full","goal","exact")),"unsupported policy")
    rng=Random(0);rng.setstate(packed(before["rng_state"]))
    cutoff=c["policy_prune_threshold"];p=c["hindsight_epsilon_explore"];gamma=c["hindsight_backoff_weights"]["stack_sig"]
    margin=q["marg"].copy()
    table={packed(u):v[:] for u,v in q["stk"]}
    lookup={(a,b):(j,y) for j,(a,b,y) in enumerate(after["app_cache"])}
    def sig(i):
        a,b=after["id_key"][i]
        return min(a,6),0 if type(b) is int else 1 if b[0]=="L" else 2,min(after["id_dl"][i]//3,7)
    def fade(d):
        nonlocal table,margin
        margin=[.5+(a-.5)*d for a in margin]
        tbl={k:[d*v for v in a] for k,a in table.items()}
        table={k:a for k,a in tbl.items() if max(a)>=cutoff}
    pending=Counter();updates=0
    def flush():
        nonlocal updates
        if not pending:return
        updates+=1;fade(c["hindsight_iter_decay"])
        # Repeated +1.0 additions, same rounding as the online stream.
        for (key,x),n in pending.items():
            vec=table.setdefault(key,[0.]*na)
            for _ in range(n):margin[x]+=1.;vec[x]+=1.
        pending.clear()
    discovered=list(before["discovered"]);seen=set(discovered)
    pushed=list(before["action_push_counts"]);total=before["total_steps"];episode=before["total_episodes"]
    events=[];b=before["completed_periods"]
    for stats in after["period_logs"][b:]:
        period=stats["period"];_,hi=log["law_provenance"]["periods"][str(period)]["app"]
        fade(c["policy_retain_decay"]);start=total
        for ep in range(1,stats["episodes_delta"]+1):
            episode+=1;stack=[];path=[];words=[];stop=False
            for step in range(9):
                rem=9-step;m=len(stack);push=m+1<=rem;apply=m>=2
                if not (push or apply):break
                legal=range(int(not apply),na if push else 1)
                state=(min(m,4),sig(stack[-1]) if m else None,sig(stack[-2]) if m>1 else None,min(rem,4))
                vec=table.get(state);explore=rng.random()<p
                if explore or len(legal)==1:x=legal[rng.randrange(len(legal))]
                else:
                    ws=[margin[j]+(gamma*vec[j] if vec else 0.) for j in legal]
                    dist=list(accumulate(ws));probe=rng.random()*dist[-1]
                    x=next((a for a,y in zip(legal,dist) if y>=probe),legal[-1])
                path.append((state,x));total+=1
                if actions is not None:actions.append([period,episode,step+1,x])
                if x:
                    pushed[x-1]+=1;stack.append(acts[x-1]);words.append(acts[x-1]);continue
                g=stack.pop();a=stack.pop();v=words.pop();u=words.pop()
                i,y=lookup.get((a,g),(hi,None))
                if i>=hi:
                    need(ep==stats["episodes_delta"] and total==stats["stack_steps_cum"],"unexpected missing row")
                    stop=True;break
                events.append((period,episode,step+1,i,a,g,y,u,v,len(stack)))
                if y is None:break
                stack.append(y);words.append((u,v))
                if len(stack)==1:
                    if y not in seen:seen.add(y);discovered.append(y)
                    pending.update(path)
            if not stop and ep%c["hindsight_update_every_eps"]==0:flush()
        flush()
        need(total==stats["stack_steps_cum"] and episode==stats["episodes_cum"] and total-start==stats["stack_steps_delta"]
             and len(discovered)==stats["discovered_unique_cum"],"wrong period totals")
    need(total==after["total_steps"] and episode==after["total_episodes"] and pushed==after["action_push_counts"]
         and after["discovered"]==discovered and rng.getstate()==packed(after["rng_state"]) and
         updates==after["policy_table_updates"]-before["policy_table_updates"] and margin==w["marg"]
         and table=={packed(k):v for k,v in w["stk"]},"detached policy record disagrees")
    return events
