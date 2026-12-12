"""New endpoint of a literal compatibility graph; no request reaches acquisition."""
from collections import Counter,defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import only_named
from fkc077.retrospective.splits import enter,reverse
from fkc079.graph import extract
from fkc085.algebra import classify,occurrences,size
from fkc085.checks import syntax,independently_link


def network(a,active,p):
    stats=Counter();proof={};terms=set()
    for k,d,e in extract(active):
        if not (only_named(d,a.k) and only_named(e,a.k)):
            stats["outside_vocabulary"]+=1;continue
        label,case=reverse(a,d,e);stats["cut_"+label]+=1
        if label!="PROPER":continue
        need(k in active and case and case[1]!=case[2] and (d,e) not in proof,"unsupported duplicate")
        proof[d,e]=(k,case);terms.update([d,e])
    T=sorted(terms,key=lambda t:(V.size(t),V.skey(t)));ids={t:i for i,t in enumerate(T)}
    edges={(ids[d],ids[e]):q for (d,e),q in proof.items()}
    D=defaultdict(set);E=defaultdict(set)
    for i,j in edges:D[i].add(j);E[j].add(i)
    total=sum((len(D[i])-1)*(len(E[j])-1) for i,j in edges)
    need(total<=p["triple_cap"],"assembly resource limit")
    counts=Counter((b,v) for i,j in edges for b in E[j]-{i} for v in D[i]-{j} if (b,v) not in edges)
    pairs=independently_link(edges)
    need({r:len(items) for r,items in pairs.items()}==dict(counts),"support count mismatch")
    stats.update(edges=len(edges),missing_corners=len(pairs),all_three_link_paths=total,
                 open_corner_paths=sum(counts.values()),closed_triples=0)
    gaps=[];forms={}
    for (b,v),n in sorted(counts.items()):
        h=a.symbol(enter(T[b],T[v]));tag=classify(h);stats["corner_"+tag]+=1
        code=None
        if h is not None:
            code=digest(h);row=[h,tag,occurrences(h),size(h)]
            need(tuple(row[1:])==syntax(h) and forms.setdefault(code,row)==row,"syntax or digest disagreement")
        if tag=="CLOSED_GROWTH":stats["closed_triples"]+=n
        gaps.append([b,v,n,tag,code])
    return {"terms":list(map(V.J,T)),"edges":[[i,j,*edges[i,j]] for i,j in sorted(edges)],
            "counts":dict(stats),"gaps":gaps,"forms":forms}
