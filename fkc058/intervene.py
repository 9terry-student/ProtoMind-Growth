"""Exactly one exposed theorem-pool pulse and explicitly bounded washout."""
from hashlib import sha256
from fkc047.observe import digest
from fkc053.verify import need
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning,tools
from protomind_core.core import _strip_wall_clock

ARMS=("native","donor","self")
POOLS=("active_red","active_bal","dormant_red","dormant_bal")


def dictionary(pairs,arm):
    need(arm in ARMS,"unknown pulse arm")
    return {} if arm=="native" else {e[arm]["key"]:e[arm]["row"] for e in pairs}


def annotate(cp,native,side=None):
    side=cp["side_checkpoint"] if side is None else side
    return {**cp,"final_checkpoint":native,"state_digest":digest(_strip_wall_clock(native)),
            "side_checkpoint":side,"side_digest":digest(side)}


def install(cp,supply):
    base=cp["final_checkpoint"];th=base["online_theory"]
    env=tools(base,th["teids"])
    active={meaning(row_key(x),env) for q in POOLS for x in th[q]}
    need(not (active & {meaning(k,env) for k in supply}),"pulse is already retained")
    need(all(k==row_key(x) and x["status"]=="PROVED" and x["lhs_size"]>=x["rhs_size"]
             for k,x in supply.items()),"malformed supplied native row")
    res=dict(th)
    for key,reduce in (("active_red",True),("active_bal",False)):
        res[key]=th[key]+[x for x in supply.values() if (x["lhs_size"]>x["rhs_size"])==reduce]
    return annotate(cp,{**base,"online_theory":res})


def withdraw(cp,supply):
    base=cp["final_checkpoint"];th=base["online_theory"]
    env=tools(base,th["teids"])
    supplied={meaning(k,env) for k in supply}
    if not supplied:
        return cp,{"removed_held":[],"removed_executable":[]}
    blocked={row_key(x) for q in POOLS for x in th[q] if meaning(row_key(x),env) in supplied}
    blocked.update(supply)
    snap=base["online_law_snapshot"]
    dropped=[row_key(x) for x in snap["laws"] if meaning(row_key(x),env) in supplied]
    blocked.update(dropped)
    res={**th,**{q:[x for x in th[q] if row_key(x) not in blocked] for q in POOLS}}
    for q in ("processed_keys","examined_keys"):
        res[q]=[k for k in th[q] if k not in blocked]
    snapshot={**snap,"laws":[x for x in snap["laws"] if row_key(x) not in blocked],
              "carried_laws_out_count":len(res["active_red"])+len(res["active_bal"]),
              "carried_laws_out_red_count":len(res["active_red"]),"carried_laws_out_bal_count":len(res["active_bal"]),
              "dormant_laws_out_count":len(res["dormant_red"])+len(res["dormant_bal"])}
    side=cp["side_checkpoint"]
    edges=sorted({(c,rs) for c,ps in side["edges"] if c not in blocked
                  and (rs:=tuple(x for x in ps if x not in blocked))})
    after={**side,"edges":[[c,list(ps)] for c,ps in edges],
           "debt":[k for k in side["debt"] if k not in blocked],
           "uncertain":{k:v for k,v in side["uncertain"].items() if k not in blocked}}
    hits={k:v for k,v in base["online_law_hit_counts"].items() if k not in blocked}
    removed=sorted({row_key(x) for q in POOLS for x in th[q]}&blocked)
    result={**base,"online_theory":res,"online_law_snapshot":snapshot,"online_law_hit_counts":hits}
    return annotate(cp,result,after),{"removed_held":removed,"removed_executable":sorted(dropped)}
