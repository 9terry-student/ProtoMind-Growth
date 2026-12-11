"""Combine two previously verified truths on the same exact mathematical image."""
from collections import Counter,defaultdict,deque
from itertools import combinations

from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import equation,kpair,need
from fkc059.construct import Arena,body,checked_negative,j,tup
from fkc057.transfer import meaning,tools
from .source import BASE


def fresh_contexts(before,after,ids,limit):
    start=before["app_cache"];now=after["app_cache"]
    need(now[:len(start)]==start,"earlier action memory was altered")
    idx={eid:i for i,eid in enumerate(ids)}
    out={}
    for n,row in enumerate(now[len(start):],len(start)):
        head,arg,outcome=row
        if head in idx and outcome is not None:
            q=idx[head]
            out.setdefault(q,{"tool":q,"app_cache_ordinal":n,"row":row})
            if len(out)>=limit:break
    return list(out.values())


def guarded_graphs(world,sources,ids):
    d=defaultdict(dict);prev=[]
    for r in sources:
        o=tup(equation(r["key"]))
        for c in r["cases"]:
            known=tup(c["result_equation"])
            prev.append(c["result"])
            if c["already_observed_exact_result"]:continue
            h=tup(c["domain_action"])
            val=world.nf(h)
            need(val is not None and digest(val)==c["domain_normal_form_sha256"]
                 and world.verdict(known)=="PROVED" and world.verdict(o)=="REFUTED",
                 "old claimed scope cannot be reproduced exactly")
            g=d[c["domain_normal_form_sha256"]]
            value={"key":r["key"],"eq":o,"source_counterexample":r["base_counterexample"],"guard":h,
                   "normal":val,"support":r["support"],"previous_scope_result":c["result"]}
            g.setdefault(r["key"],value)
    return d,prev


def edges(g):
    out=defaultdict(list)
    for k,row in g.items():
        a,b=row["eq"]
        out[a].append((b,k));out[b].append((a,k))
    return out


def reach(es,a,b,skip=()):
    found={a};front=deque([a])
    while front:
        x=front.popleft()
        if x==b:return True
        for y,k in es.get(x,[]):
            if k in skip or y in found:continue
            found.add(y);front.append(y)
    return False


def joins(g):
    e=edges(g)
    found={}
    for n,links in sorted(e.items(),key=lambda q:blob(q[0])):
        for (a,ra),(b,rb) in combinations(sorted(links,key=lambda w:(blob(w[0]),w[1])),2):
            if a==b or ra==rb:continue
            if blob(a)>blob(b):a,b,ra,rb=b,a,rb,ra
            join=(a,b)
            if join not in found:found[join]={"parents":[ra,rb],"middle":n,"ends":join}
    return list(found.values())


def construct(before,after,ids,sources,seen,p):
    a=Arena(after,ids,p);ks=tools(after,ids)
    ctx=fresh_contexts(before,after,ids,p["context_limit"])
    one,previous=guarded_graphs(a,sources,ids)
    keys_seen=set(seen)|{meaning(k,ks) for k in previous}
    counts=Counter();groups=[]
    for domain,g in sorted(one.items()):
        counts["domains_with_new_source"]+=1
        if len(g)<2:continue
        counts["domains_with_multiple_sources"]+=1
        use=min([r["guard"] for r in g.values()],key=lambda h:(len(blob(h)),blob(h)))
        e=edges(g)
        scope=Counter();out=[]
        for path in joins(g):
            l,r=path["ends"];m=path["middle"];role=path["parents"]
            scope["two_edge_exact_join_candidates"]+=1
            gone=[not reach(e,l,r,(k,)) for k in role]
            if not all(gone):
                scope["shortcut_or_alternative_graph_route"]+=1
                continue
            if not reach(e,l,r):
                raise ValueError("generated join is absent in authentic context graph")
            spare=[r for name,r in sorted(g.items()) if name not in role]
            alternate=min(spare,key=lambda x:(abs(x["support"]-g[role[0]]["support"]),x["key"])) if spare else None
            third={"law":alternate["key"],"still_reached":reach(e,l,r,(alternate["key"],))} if alternate else None
            for name in role:
                law=g[name]
                need(a.verdict(body(law["eq"],use))=="PROVED","joint scope cannot transport one verified fact")
            scope["joint_necessary_joins"]+=1
            for q in ctx:
                c=q["tool"]
                ql,qr=(c,l),(c,r)
                cs=[a.verdict((l,ql)),a.verdict((r,qr))]
                scope["new_context_trials"]+=1
                if cs!=["REFUTED","REFUTED"]:
                    scope["trivial_or_unresolved_context_lift"]+=1
                    continue
                unguard=a.verdict((ql,qr));scope["without_scope_"+unguard.lower()]+=1
                if unguard!="REFUTED":continue
                w=checked_negative(a,(ql,qr))
                if w is None:
                    scope["unguarded_no_closed_witness"]+=1
                    continue
                k=body((ql,qr),use)
                need(a.verdict(k)=="PROVED","valid transitivity and context does not replay")
                name=kpair(j(k));u=meaning(name,ks)
                was=u in keys_seen
                if was:
                    scope["guarded_output_already_observed"]+=1
                else:
                    scope["previously_unobserved_guarded_output"]+=1
                out.append({"result":name,"target_equation":j(k),"unguarded_equation":j((ql,qr)),
                            "base_endpoints":j((l,r)),"shared_intermediate":j(m),"source_roles":role,
                            "withholding":[{"exact_source_removed":v,"disconnected":x} for v,x in zip(role,gone,strict=True)],
                            "nonparticipant_withdrawal":third,"context":q,"global_counterexample":w,
                            "common_normal_form_sha256":digest(a.nf(k[0])),"already_observed_exact_result":was})
        counts.update(scope)
        groups.append({"scope_sha256":domain,"canonical_guard":j(use),"sources":sorted(g),"metrics":dict(scope),"outputs":out})
    return {"scope":dict(counts),"fresh_contexts":ctx,"scoped_inputs_sources":len(sources),
            "complete_domains":len(one),"group_results":groups,"norm_resource_receipt":a.normal_stats}
