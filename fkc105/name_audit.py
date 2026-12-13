"""Observer-side hypergraph enumeration, dated abbreviations and physical programs.

Neither the nomination policy nor the actor imports this observer. The stock engine
does not grant an extra name by itself. The shadow reconstructs just that extension,
verifying the resulting complete native state against the sealed original.
"""
from collections import defaultdict,Counter
from time import perf_counter
from protomind_core.core import (check_dag_integrity,verify_sk_dag_nodes,VerifyStatus,
                                key_to_json,_strip_wall_clock)
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from .plan_audit import witness
from .scope_audit import table
from .conditional_audit import feature_rows

def barrier(names,values):
    pairs={(a,b)for a in names for b in names}
    absent=len(pairs-set(values))
    low=set(names)|{v for key,v in values.items()if key in pairs and v is not None}
    return absent,low

def audit(c,facts,links,store,when,arm):
    need(len(c.actions)==len(set(c.actions))==38 and
         when==facts["cut"]+4 and when%4==0,"unexpected promotion clock")
    missing,low=barrier(c.actions,c.app_cache)
    rows,_,relation,_=table(c)
    symbols=witness(c,store,rows)
    traces={v:relation(k)[None]for v,k in symbols.items()}
    need(all(r[0]==v for v,r in traces.items()),"incorrect recipe application")
    probes=feature_rows(rows,store.ids)
    bank=set(c.discovered)
    counts=Counter();requests=defaultdict(list)
    def at(index,v):return index.get(None,index.get(v))
    for i,q in enumerate(facts["cases"]):
        g,=q["models"]
        addr,cell,_,signs,_=g["E"]
        if missing or len(set(signs))<2:continue
        term=V.parse_key(q["key"])
        labelled=set(u[0] for u in q["observed"])
        labelled.update(z["bridge"]["input"]for _,z,_ in links.get(q["key"],()))
        first=probes[addr];blind=probes[g["B"][0]]
        joint=(set(first)&set(blind)&set(symbols))-labelled
        counts["exposures"]+=len(joint)
        if not joint:continue
        sides=[relation(z) for z in term]
        parts=[[relation(z) for z in y]if V.is_app(y)else None for y in term]
        for x in sorted(joint):
            done=[at(d,x)for d in sides]
            if done.count(None)!=1:continue
            j=done.index(None)
            if parts[j]is None:continue
            left,right=[at(d,x)for d in parts[j]]
            if not left or not right:continue
            a,b=pair=(left[0],right[0])
            if pair in c.app_cache or a not in symbols or b not in symbols:continue
            counts["openings"]+=1
            if a in low or b in low:continue
            counts["blocked"]+=1
            before=set(done[1-j][1]+left[1]+right[1]+traces[x][1]+traces[a][1]+traces[b][1])
            er,y=first[x];br=blind[x][0]
            if not before.isdisjoint((er,br)):
                counts["conflicts"]+=1;continue
            for side in (0,1):
                v=pair[side];cost=V.size(symbols[pair[1-side]])
                if v not in bank or not c.id_rel[v]or cost>7 or side and a==b:continue
                need(v>=2 and v not in c.actions and 5<=cost<=7 and V.size(symbols[v])>=5,
                     "name would not change access")
                requests[v].append([i,x,j,a,b,done[1-j][0],side,cost,er,br,signs[int(y==cell)],sorted(before)])
    menu=[]
    for v,reasons in sorted(requests.items()):
        score=Counter(row[0]for row in reasons)
        opportunities=Counter(tuple(row[3:5])for row in reasons)
        label=digest(["abbreviation",c.cfg.seed,when,v])
        menu.append([v,len(score),len(opportunities),label,digest(reasons)])
    ranked=sorted(menu,key=lambda row:row[3])
    blind=ranked[0]if ranked else None
    needful=max(ranked,key=lambda z:z[1:3])if ranked else None
    chosen={"A":None,"Q":needful,"H":blind}[arm]
    v=None if chosen is None else chosen[0]
    return dict(period=when,before=len(c.app_cache),bank=len(c.id_key),current=len(c.actions),
                direct_missing=missing,direct_size=len(low),questions=digest(facts),
                exposures=counts["exposures"],openings=counts["openings"],blocked=counts["blocked"],
                conflicts=counts["conflicts"],menu=menu,Q=needful,H=blind,selected=v,reasons=requests.get(v,[]))

def install(c,when,v):
    need(c.cfg.expand and c.cfg.extract_mode=="compact_rel"and v in c.discovered and
         v not in c.actions and c.id_rel[v]and v>=2,"unsupported or already named")
    good,errors=check_dag_integrity(c.id_pair,c.id_rules,[v])
    if not good:
        c.dangling_or_cyclic_errors+=len(errors);return []
    dag=c.export_minimal_dag([v])
    stats=dict(calls=0,db_steps=0,db_ops=0)
    start=perf_counter()
    ids,contradict,invalid,unknown=verify_sk_dag_nodes(dag,max_steps=8000,max_ops=8000000,stats=stats)
    c.verify_wall_sec+=perf_counter()-start
    c.verify_dag_calls+=1;c.verify_dag_db_steps+=int(stats["db_steps"])
    c.verify_dag_db_ops+=int(stats["db_ops"])
    if v not in ids or any((contradict,invalid,unknown)):return []
    k=len(c.promoted_meta)
    need(k==36 and c.actions[2:]==c.promoted_tool_eids,"unexpected alphabet")
    meta=dict(eid=v,period_added=when,tool_idx=k,label=f"L{k}",dl=c.id_dl[v],
              relevant=bool(c.id_rel[v]),prim_leaves=c.id_leaves[v],reuse_depth=c.id_depth[v],
              key=key_to_json(c.id_key[v]),verify_status=VerifyStatus.PROVED.value)
    c.actions.append(v);c.action_depth.append(c.id_depth[v]+1)
    c.action_push_counts.append(0);c.promoted_meta.append(meta)
    return [meta]

class Access:
    def __init__(self,origin):
        self.at=origin["completed_periods"]+4;self.offer=None
        self.missing,self.low=barrier(origin["actions"],{(a,b):v for a,b,v in origin["app_cache"]})
        self.exposure=[];self.direct=[];self.admission=None;self.presses=Counter()
        self.outside={};self.edges={};self.cursor=len(origin["app_cache"])
    def promote(self,c,t,amount):
        need(amount==0,"ordinary late names present")
        if t!=self.at:return c._promote_tools(t,amount)
        need(self.offer is not None and self.admission is None,"missing or repeated offer")
        v=self.offer["selected"]
        prior=digest(_strip_wall_clock(c.checkpoint()))
        installed=install(c,t,v)if v is not None else c._promote_tools(t,amount)
        self.admission=dict(before=prior,n=len(c.app_cache),bank=len(c.id_key),installed=installed)
        return installed
    def start(self):
        self.prefix=[]
    def touch(self,c,t,ep,num,act,stack,planned):
        need(len(self.prefix)==num and num<9,"wrong action counter")
        self.prefix.append(act)
        if act==39:
            need(len(c.actions)==39 and t>self.at,"unavailable instruction")
            self.presses["planned"if planned else "spontaneous"]+=1
        if act:return
        a,b=pair=tuple(stack[-2:])
        if pair in c.app_cache:return
        # Retain the actual postfix subprogram making this application, not
        # unused stack entries. No reason to infer a particular plan here.
        required=1
        for i in range(num,-1,-1):
            required+=1 if self.prefix[i]==0 else -1
            if required==0:break
        need(required==0,"missing operand")
        self.edges[pair]=[t,ep,num,len(c.app_cache),len(c.id_key),self.prefix[i:],planned]
    def finish(self,c,t):
        for row,((a,b),v)in enumerate(c.app_cache.items()):
            if row<self.cursor:continue
            note=self.edges.get((a,b))
            if note is not None:
                when,ep,num,count,n,code,paid=note
                need(when==t and count<=row,"precomputed call")
                if a not in self.low and b not in self.low:
                    need(self.missing or (t>self.at and 39 in code),"physical bound violated")
                    self.direct.append(dict(period=when,episode=ep,step=num,row=row,bank=n,start=count,
                        program=code,planned=paid,application=[a,b,v]))
            if a not in self.low and b not in self.low:
                need(self.missing or (t>self.at and self.admission["installed"]),"unguarded blocked call")
                self.outside[row]=[t,a,b,v,note is not None]
        self.cursor=len(c.app_cache);self.edges.clear()
    def pressure(self,c,t,ordered,chosen):
        if t<=self.at or self.offer is None:return
        # A read-only slice of the fully reconstructed actual ordinary list;
        # never generate a hypothetical slate during an instrumental period.
        reasons=self.offer["reasons"]
        pairs={tuple(row[3:5])for row in reasons}
        wanted={(self.literal[i],x,a,b)for i,x,j,a,b,*_ in reasons}
        visible=[]
        for ix,y in enumerate(ordered):
            pair=tuple(y["pair"])
            if pair not in pairs:continue
            q=y["conditional"]
            precise=(y["proposal"],q["value"],*pair)in wanted
            visible.append([ix,*pair,int(precise),int(ix in chosen),int(q["base"]!=q["E"][-1])])
        self.exposure.append(dict(period=t,already=sum(x in c.app_cache for x in pairs),total=len(ordered),
              roots=len({(z[1],z[2])for z in visible}),specific=len({(z[1],z[2])for z in visible if z[3]}),
              selected=sum(z[4]for z in visible),slots=visible))
    def records(self):
        return dict(menu=self.offer,admission=self.admission,charged=dict(self.presses),
                    missing=self.missing,low=len(self.low),all_blocked=self.outside,direct=self.direct,ordinary_exposure=self.exposure)
