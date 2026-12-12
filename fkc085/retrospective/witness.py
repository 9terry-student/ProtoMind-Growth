"""Ground one marker and decode every binary choice through a single fixed entry."""
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import X
from fkc085.algebra import chain,insert,size
from .factor import factor,marker,commute,combined,contains,reverse_order
from .second import pack,run,noncommuting


def witness(a,T,item,probes,p):
    _,i,j,b,v,d,w,probe=item
    A,U,B,Vv,D,W=(T[t] for t in (i,j,b,v,d,w))
    # The two choices may share one of their side links. No fourth identity needed.
    roots=[(B,Vv),(D,W)];modes=[];forms=[];premises=[]
    for i,u in enumerate([chain(A,U),chain(A,Vv),chain(B,U),chain(A,W),chain(D,U)]):
        q=a.symbol(u)
        if q is None:return {"status":"UNKNOWN","at":["link",i]}
        need(q==a.symbol(X),"not an identity")
        premises.append(digest(q))
    for i,(b,v) in enumerate(roots):
        P,Q,H=chain(v,A),chain(U,b),chain(b,v)
        for proj in [P,Q]:
            y,z=a.symbol(proj),a.symbol(chain(proj,proj))
            if y is None or z is None:return {"status":"UNKNOWN","at":["projection",i]}
            need(y==z and y!=a.symbol(X),"not a stable proper map")
        modes.append(chain(Q,P));forms.append(a.symbol(H))
    h,j=forms;terms=[factor(h),factor(j)]
    need(not commute(*terms) and noncommuting(*terms) and marker(probes,h,j)==probe,"wrong experiment")
    ground=a.symbol(probe);words=[];open_set=set();closed_set=set()
    for n in range(p["short_bits"]+1):
        for bits in product((0,1),repeat=n):
            eq=chain(A,*(modes[k] for k in bits),U);q=a.symbol(eq);s=a.symbol(chain(eq,probe))
            if q is None or s is None:return {"status":"UNKNOWN","at":["evaluation",bits],"prefix":words}
            atom_seq=tuple(c for k in bits for c in terms[k])
            if size(q)>p["formula_node_cap"] or size(s)>p["formula_node_cap"]:
                return {"status":"UNKNOWN","at":["term_bound",bits],"prefix":words}
            need(q==combined(atom_seq) and factor(q)==atom_seq and s==insert(q,ground)
                 and reverse_order(s,ground)==q,"math or marker mismatch")
            expected=("x",)
            for k in reversed(bits):expected=run(pack(forms[k]),expected)
            need(expected==pack(q) and run(expected,pack(ground))==pack(s),"alternative word construction")
            need(q not in open_set and s not in closed_set,"unexpected collision")
            open_set.add(q);closed_set.add(s)
            words.append(["".join(map(str,bits)),digest(q),digest(s),size(q),size(s)])
    return {"status":"VERIFIED","ground_marker":probe,"ground_form":ground,"entry":V.J(chain(U,probe)),
            "alphabet":list(map(V.J,modes)),"H":forms,"atoms":[list(map(digest,t)) for t in terms],
            "readouts":words,"premises":premises}
