"""Literal identities only. No semantic gluing of different factors to make a triple."""
from collections import Counter,defaultdict
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import X,only_named
from fkc077.retrospective.splits import enter,reverse
from fkc079.graph import extract
from .algebra import classify,witness,occurrences,size
from .checks import independently_link


def earlier_reverses(a,known):
    # Cover every earlier one-hole cut, not only currently paired or active maps.
    book={};unknown=[];count=0
    for k,d,e in extract(known):
        need(only_named(d,a.k) and only_named(e,a.k),'prior vocabulary mismatch')
        count+=1;v=a.symbol(enter(e,d))
        if v is None:unknown.append([k,V.J(d),V.J(e)]);continue
        h=digest(v)
        if h not in book:book[h]=[v,k,V.J(d),V.J(e)]
        else:need(book[h][0]==v,"reverse hash collision")
    return {"total":count,"forms":book,"unresolved":unknown}


def graph(a,active,initial,prior,history,cap,length,probe,earlier):
    labels=Counter();edge={};support={};termset=set()
    for k,d,e in extract(active):
        if not (only_named(d,a.k) and only_named(e,a.k)):
            labels['outside_earlier_vocabulary']+=1;continue
        de=enter(d,e);de_form=a.symbol(de)
        if de_form is None:labels["censored_identity"]+=1;continue
        need(de_form==a.symbol(X),"invalid observed cut")
        kind,diff=reverse(a,d,e);labels["cut_"+kind]+=1
        if kind!="PROPER":continue
        tag="carried" if k in initial else "returned" if k in prior else "first"
        vv=a.symbol(enter(e,d));u=digest(vv)
        need(vv is not None and vv!=a.symbol(X) and (u not in history["forms"] or json.dumps(history["forms"][u][0])==json.dumps(vv)),
             "invalid reverse witness")
        novelty="represented" if u in history["forms"] else "unknown" if history["unresolved"] else "distinct"
        if k in prior:need(novelty!="distinct","known projection missing from inventory")
        item=[k,tag,u,novelty,diff]
        if (d,e) not in support or k<support[d,e][0]:support[d,e]=item
        termset.update([d,e])
    T=sorted(termset,key=lambda t:(V.size(t),V.skey(t)))
    index={t:i for i,t in enumerate(T)}
    for (d,e),v in support.items():edge[index[d],index[e]]=v
    by_d=defaultdict(set);by_e=defaultdict(set)
    for i,j in edge:by_d[i].add(j);by_e[j].add(i)
    total=sum((len(by_d[i])-1)*(len(by_e[j])-1) for i,j in edge)
    need(total<=2000000,"two-million path assessment limit")
    contexts=defaultdict(list)
    for i,j in edge:
        for b in by_e[j]-{i}:
            for v in by_d[i]-{j}:
                if (b,v) not in edge:contexts[b,v].append((i,j))
    independent=independently_link(edge)
    need(contexts.keys()==independent.keys() and all(sorted(z)==independent[q] for q,z in contexts.items()),"literal triples")
    labels.update(edges=len(edge),missing_corners=len(contexts),all_three_link_paths=total,open_corner_paths=sum(map(len,contexts.values())))
    forms={};rows=[];candidates=[];new=[]
    for (b,v),links in sorted(contexts.items()):
        h=a.symbol(enter(T[b],T[v]));category=classify(h);code=None
        labels["corner_"+category]+=1
        if h is not None:
            code=digest(h)
            if code in forms:need(forms[code][0]==h,"gap digest collision")
            else:forms[code]=[h,category,occurrences(h),size(h)]
        emerged=[];semantic=[]
        for i,j in sorted(links):
            sa,sb,sc=(edge[i,j],edge[i,v],edge[b,j])
            if sa[1]=="carried" and {sb[1],sc[1]}=={"carried","first"}:
                added=sb if sb[1]=="first" else sc
                emerged.append((i,j))
                if added[3]=="distinct":semantic.append((i,j))
            if category=="CLOSED_GROWTH":
                # Sort by the size of the actual three source laws, then by literal indices.
                cost=sum(V.size(T[z]) for z in (i,j,i,v,b,j))
                token=(cost,i,j,b,v)
                candidates.append(token)
                if semantic and semantic[-1]==(i,j):new.append(token)
        rows.append([b,v,len(links),category,code,list(min(links)),len(emerged),len(semantic),
                    list(semantic[0]) if semantic else None])
        if emerged:labels["emerging_corners"]+=1
        if semantic:labels["distinct_emerging_corners"]+=1
        if category=="CLOSED_GROWTH":
            labels["emerging_closed_triples"]+=len(emerged)
            labels["distinct_emerging_closed_triples"]+=len(semantic)
    labels["closed_triples"]=len(candidates)
    labels["different_gap_forms"]=len(forms)
    labels["different_closed_gap_forms"]=sum(x[1]=="CLOSED_GROWTH" for x in forms.values())
    tests=[];eligible=candidates if earlier else new
    for cost,i,j,b,v in sorted(eligible)[:cap]:
        value=witness(a,T[i],T[j],T[b],T[v],probe,length)
        tests.append({"indices":[i,j,b,v],"keys":[edge[i,j][0],edge[i,v][0],edge[b,j][0]],"cost":cost,"checks":value})
    return {"terms":list(map(V.J,T)),"edges":[[i,j,*edge[i,j]] for i,j in sorted(edge)],
            "counts":dict(labels),"forms":forms,"gaps":rows,"tests":tests}
