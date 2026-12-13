"""Independent reconstructor: relational joins on a prefix and commitment selection.
No import from the candidate. The observed answer never enters the ex ante menu.
"""
from collections import defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from .conditional_audit import census,feature_rows
from .scope_audit import table
from .plan_audit import witness

def call(adr,x,ids):
    l,r=ids[adr>>1],x
    return (r,l) if adr&1 else (l,r)

def response(a,b,y):
    def bit(selector):
        cell,bits,ordinary=selector
        predicted=bits[1] if y==cell else bits[0]
        return predicted,predicted^ordinary
    (pa,u),(pb,v)=bit(a),bit(b)
    return [pa,pb],(1 if v>u else 0)

def prepare(c,t,a,prior):
    from .choice_audit import flatten,work
    history,_,join,signed=table(c)
    lookup=feature_rows(history,prior.ids)
    fit=a.fit=census(c,a,history,signed,lookup)
    recipes=witness(c,prior,history)
    price={eid:V.size(r) for eid,r in recipes.items()}
    unknowns={};group=defaultdict(dict);evidence={}
    count={k:0 for k in ("variable","unmeasured","single_unknown","reachable","cheaper",
                          "paired","distinct","switch","strict")}
    def on(tr,x):return tr.get(x,tr.get(None))
    for index,item in enumerate(fit["cases"]):
        key=item["key"];test=item["models"][0];addr,r,_,labels,_=test["E"]
        if len(set(labels))==1:continue
        count["variable"]+=1
        if addr not in unknowns:
            unknowns[addr]={x for x,z in price.items() if z<=5 and call(addr,x,prior.ids)not in c.app_cache}
        support={z[0]for z in item["observed"]}|{q["bridge"]["input"]for _,q,_ in a.links.get(key,())}
        unseen=unknowns[addr]-support
        count["unmeasured"]+=len(unseen)
        signed_cases=[lookup[addr][x]for x,_,_ in test["hits"]]
        need([z[0]for z in signed_cases]==[i for _,i,_ in test["hits"]],"wrong condition witnesses")
        evidence[index]=([r,labels,test["baseline"]],{v for _,v in signed_cases})
        terms=V.parse_key(key)
        for side in (0,1):
            if not V.is_app(terms[side]):continue
            # A complete opposite derivation and exactly one missing final address.
            other=join(terms[1-side])
            left,right=map(join,terms[side])
            for x in unseen:
                target=on(other,x);l=on(left,x);r=on(right,x)
                if target is None or l is None or r is None:continue
                uv=l[0],r[0]
                if uv in c.app_cache or uv==call(addr,x,prior.ids):continue
                count["single_unknown"]+=1
                cost=1+sum(price.get(v,10)for v in uv)
                if cost>9:continue
                count["reachable"]+=1
                if 2+price[x]<cost:
                    count["cheaper"]+=1
                    key2=addr,x,cost
                    need(index not in group[key2],"two incompatible assignments")
                    group[key2][index]=[index,side,*uv,target[0]]
    ranked=[]
    for (addr,x,cost),complete in group.items():
        if len(complete)<2:continue
        count["paired"]+=1
        tags=sorted((digest([c.cfg.seed,t,addr,x,cost,p]),p)for p in complete.values())
        for i,(_,tail)in enumerate(tags):
            for _,head in tags[:i]:
                if head[2:4]==tail[2:4]:continue
                count["distinct"]+=1
                (h,y0),(j,y1)=evidence[head[0]],evidence[tail[0]]
                alt=sorted(y0|y1);profile=[[y,*response(h,j,y)]for y in alt]
                contrast={(u^h[-1],v^j[-1])for _,(u,v),_ in profile}
                strong={(1,0),(0,1)}<=contrast
                movement=(0,1)in contrast and len(contrast)>1
                count["strict"]+=strong;count["switch"]+=movement
                tier=2-int(movement)-int(strong)
                code=[addr,x,cost,head,tail]
                ranked.append((tier,digest([c.cfg.seed,t,code]),code,profile))
    ranked.sort()
    wanted=[];batch=[];used=set()
    for index,(tier,_,spec,profile)in enumerate(ranked):
        addr,x,cost,one,two=spec
        pair=call(addr,x,prior.ids)
        physical=[pair,tuple(one[2:4]),tuple(two[2:4])]
        if used.intersection(physical):continue
        used.update(physical)
        need(len(set(physical))==3,"overlap within plan")
        rv=recipes[x];r,assignment=join(rv)[None];need(r==x,"wrong argument")
        inquiry=[]
        for k,side,l,r,pred in (one,two):
            key=fit["cases"][k]["key"];terms=V.parse_key(key);target=terms[side]
            occ,opposite=on(join(terms[1-side]),x)
            (u,lpath),(v,rpath)=[on(join(z),x)for z in target]
            fp,ap=recipes[l],recipes[r]
            (u2,a1),(v2,a2)=join(fp)[None],join(ap)[None]
            direct=flatten((fp,ap))
            need((u2,v2)==(l,r)==(u,v)and occ==pred and len(direct)==cost and
                 work(direct,c)==("new",[l,r]),"inaccessible target")
            task=dict(cut=c.completed_periods,question=k,value=x,address=addr,rule=evidence[k][0],
                      binding=assignment,opposite=opposite,operands=lpath+rpath,recipe=V.J((fp,ap)),
                      execution=a1+a2)
            inquiry.append(dict(proposal=key,assignment=[V.J(rv)],ground=[V.J(V.subst(z,{0:rv}))for z in terms],
                                side=side,pair=[l,r],prediction=pred,actions=direct,task=task))
        recipe=tuple(recipes[v]for v in pair)
        code=flatten(recipe)
        need(work(code,c)==("new",list(pair))and len(code)<cost,"unavailable probe")
        batch.append(dict(pair=list(pair),actions=code,probe=dict(cut=c.completed_periods,index=index,
                          tier=tier,address=addr,value=x,recipe=V.J(recipe),binding=assignment,
                          profiles=profile,alternatives=inquiry)))
        wanted.append(index)
        if len(batch)>=4:break
    return batch,dict(counts=count,digest=digest([z[2]for z in ranked]),slots=wanted)

def dispatch(c,t,a,prior):
    offset=t%4;batch=[];issued=[]
    if offset==1:batch,issued=prepare(c,t,a,prior)
    elif offset in (2,3):
        then=t-offset+1;page=a.pages[then]
        keys=list(c.app_cache)
        for e in page["trials"]:
            if e["status"]!="PROBE_OBSERVATION":continue
            i=e["slot"];request=page["plans"][i];pair=tuple(request["pair"])
            index=keys.index(pair)
            need(e["before"]<=index<e["after"]<=len(keys)and request["probe"]["cut"]==then-1,
                 "untimely probe or foreign response")
            y=c.app_cache[pair]
            need(e["answer"]==y and y is not None,"changed observed result")
            branch=request["probe"]["alternatives"]
            signs,policy=response(*(u["task"]["rule"]for u in branch),y)
            initial=policy if a.arm=="A"else 0
            if offset==3:
                done=[v for v in a.pages[t-1]["plans"]if v.get("link",{}).get("slot")==i]
                if not done:continue
                need(len(done)==1 and done[0]["link"]["signs"]==signs and
                     done[0]["link"]["choice"]==initial,"reassigned crossover")
            planned=initial^(offset-2)
            free=[tuple(p["pair"])not in c.app_cache for p in branch]
            info=dict(period=then,slot=i,source=page["commitment"],stage=offset-1,
                      row=index,answer=y,signs=signs,adaptive=policy,choice=planned,available=free)
            issued.append(info)
            if free[planned]and(offset==3 or free[1-planned]):batch.append({**branch[planned],"link":info})
    meta=dict(step=offset,fit=digest(a.fit),work=issued,instrumental=bool(batch))
    if offset==1:meta["review"]=a.fit
    return batch,meta
