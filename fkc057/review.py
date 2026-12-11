"""Narrow isolated-vertex correctness repair; no other revision/coverage policy change."""
from collections import defaultdict,deque
from types import SimpleNamespace

from fkc054 import policy as P
from fkc055.coverage import SharedScheduled,rebind


def component(edges,roots,domain,held):
    inc=defaultdict(list)
    for c,ps in P.edge_view(edges,domain):
        hop=(c,*ps)
        for n in set(hop):
            inc[n].append(hop)
    front=deque(roots);seen=set(roots)
    while front:
        n=front.popleft()
        for e in inc.get(n,()):
            for a in e:
                if a not in seen:
                    seen.add(a);front.append(a)
    return sorted(n for n in seen if n in held and inc.get(n))


class Repaired(SharedScheduled):
    def __call__(self,sr,bal,**kw):
        relink=SimpleNamespace(classify=P.classify,Scheduled=SimpleNamespace(
            __call__=rebind(P.Scheduled.__call__,component=component)))
        return rebind(SharedScheduled.__call__,P=relink)(self,sr,bal,**kw)
