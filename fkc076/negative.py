"""Tiny non-learner relation tables test both access and failure directions."""
from types import SimpleNamespace
from fkc053.verify import need
from .evidence import G,bank_rows
from .root import build,alternate,directions,direct


def synthetic():
    support=[(18,20,40),(19,40,41),(5,21,42),(20,42,43)]
    def toy(rows):
        return SimpleNamespace(tools=tuple(range(36)),rows=list(rows),pairs={(f,a):(i,r) for i,(f,a,r) in enumerate(rows)})
    total=0
    for rows,expected in [(support,1),(support+[(41,21,43)],0),(support+[(41,21,None)],0),
            (support+[(18,22,40),(22,42,43)],1),(support+[(5,25,42)],2),
            ([(18,0,40),(19,40,41),(5,21,42),(0,42,43)],0),
            ([(18,20,40),(19,40,41),(5,16,42),(20,42,43)],0),
            *[(support[:i]+support[i+1:],0) for i in range(4)]]:
        choices,n=bank_rows(toy(rows),16)
        need(len(choices)==n["distinct_unattempted_roots"]==expected,"bad join or prior-attempt denial")
        total+=1
    ld=toy(support+[(5,25,42)]);c,den=bank_rows(ld,1)
    need(den["distinct_unattempted_roots"]==2 and len(c)==1 and c[0][2]==21,"nonprospective root cap")
    g,tab,lib=build(ld.tools,ld.rows,set())
    q=next(k for k in directions(G,g,tab) if k.side==0)
    target=((41,21),43);direct(q,g,tab,target,5000,{0:20,1:21})
    need(alternate(lib,g,tab,target,5000)["status"]=="NO_ALTERNATIVE" and
         alternate([*lib,q],g,tab,target,5000)["status"]=="ALTERNATIVE","target-only positive control")
    rev="(v0,(5,v1))==((19,(18,v0)),v1)"
    seq=list(directions(rev,g,tab));found=alternate(seq,g,tab,target,5000)
    need(found["status"]=="ALTERNATIVE" and found["side"]==1,"reverse presentation was ignored")
    return {"join_examples":total,"truncation":1,"direct_presence_and_absence":2,"reversed_equation":1}


if __name__=="__main__":print(synthetic())
