"""Build an actual earlier four-source derivation when possible."""
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc087.retrospective.basis import inventory,choose,witness,normal,GOALS,replace,K,S
from .second import literal,disjoint,verify_translation


def study(a,proofs,active,online):
    need(online<=active<=proofs.keys(),"unproven roles")
    levels={};actual=None;cert=None
    groups=inventory(proofs,proofs);check=literal(proofs,proofs)
    need(groups==check,"different source census")
    for level,keys in [("history",proofs.keys()),("active",active),("online",online)]:
        g=[[z for z in part if z[2] in keys] for part in groups]
        selected=choose(g)
        need(selected==disjoint(g),"different disjoint choice")
        levels[level]={"counts":list(map(len,g)),"candidates":[[row[2] for row in c] for c in g],
                       "first":[min((v[1] for v in col),default=None) for col in g],
                       "choice":[z[2] for z in selected] if selected else []}
        if level=="active":actual=selected
    status="NO_ACTIVE_MATCH"
    if actual:
        env={j:z[-1] for j,z in enumerate(actual)}
        heads=[env[K],replace(S,env)]
        targets=[v for z in actual for v in V.parse_key(z[2])]+[replace(t,env) for pair in GOALS for t in pair]+heads
        if any(normal(a,t) is None for t in targets):status="UNKNOWN_INTERPRETATION"
        else:
            cert=witness(a,actual)
            ok=verify_translation(a,actual,cert)
            status="PROVED" if ok else "WITHOUT_ALL_OMISSION_MODELS"
    return {"status":status,"vote":status=="PROVED","levels":levels,"certificate":cert,"digest":digest([levels,cert])}
