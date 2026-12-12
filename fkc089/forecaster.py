"""Old receipt rows identify the *inputs* of each missing application, never its output."""
from collections import deque,defaultdict
from fkc047.observe import digest
from fkc053.verify import need
from .decoder import reduce,compact


def reachable(rows,direct):
    # Least fixed point on the complete finite earlier graph, not a size-bounded search.
    back=defaultdict(list);seen=set(direct);queue=deque(sorted(seen))
    for f,a,r in rows:
        if r is None:continue
        back[f].append((a,r));back[a].append((f,r))
    while queue:
        x=queue.popleft()
        for y,r in back[x]:
            if y in seen and r not in seen:seen.add(r);queue.append(r)
    return seen


def matrix(names,rows,meanings,direct,cap):
    cells={(f,a):(j,r) for j,(f,a,r) in enumerate(rows)}
    need(len(cells)==len(rows) and len(set(names))==len(names),"earlier chronology")
    single={names[i]:i for i in sorted(meanings)};double={}
    for f in sorted(single):
        for a in sorted(single):
            j,v=cells.get((f,a),(None,None))
            if v is None or v in single:continue
            if v not in double or j<double[v][0]:double[v]=[j,single[f],single[a]]
    baseline=reachable(rows,[names[i] for i in direct])
    domain={};witness=[];unresolved=0
    for v,(j,x,y) in sorted(double.items()):
        h=("A",meanings[x],meanings[y]);witness.append([v,j,x,y])
        for eid,i in single.items():
            for (f,a),body in [((v,eid),("A",h,meanings[i])),((eid,v),("A",meanings[i],h))]:
                if (f,a) in cells:continue
                z=reduce(body,cap);unresolved+=int(z is None)
                domain[f,a]=[f,a,compact(z),f not in baseline or a not in baseline]
    table=[domain[k] for k in sorted(domain)]
    return {"rows":len(rows),"input_digest":digest(rows),"double":witness,
            "direct_reached":len(baseline),"direct_digest":digest(sorted(baseline)),"root_count":len(table),
            "unresolved":unresolved,"outside_direct":sum(r[3] for r in table),
            "single_pairs_untried":sum((a,b) not in cells for a in single for b in single),
            "forecasts":table,"table_digest":digest(table)}
