"""Post-lock *diagnostic only*: isolate an actual unlinked self-queue; do not amend preregistration."""
import argparse
from pathlib import Path
from fkc046.run import blob
from fkc047.observe import digest
from fkc047.run import load
from fkc053.verify import need
from fkc054.policy import component
from fkc054.run import checksum
from fkc054.verify import vertex_closure
from fkc055.verify import check,source_roles
from .run import plan_for
from .source import operational,extend


def diagnose(root):
    p=plan_for("confirmatory")
    seed=54121;d=root/str(seed)
    cp,h=operational(p,seed);prev=extend(cp,p)
    ident={"cohort":"confirmatory","seed":seed,"plan_digest":digest(p),"fkc055_checkpoint_sha256":h}
    p88,_,tape,_,_=check(d,ident,p,"shared",88,prev,source_roles(cp))
    try:
        check(d,ident,p,"shared",96,p88,tape)
    except ValueError as e:
        need("54121/relational/P96" in str(e) and "wrong terminal scope, wave propagation" in str(e),
             "unexpected integrity issue, this diagnosis does not apply")
        original=str(e)
    else:
        raise ValueError("frozen verifier no longer exhibits the recorded scope failure")
    fn=d/"shared-P96.trace.json.gz"
    t=load(fn)["relations"]["96"]
    a,wave=t["waves"]
    name,=wave["changed"]
    edges={(c,tuple(ps)) for c,ps in t["entry_edges"]}
    for z in t["events"]:
        if z["source"]=="FOCUSED_MODIFY":
            edges.add((z["child"],tuple(z["parents"])))
    domain=set(t["domain"]);held=set().union(*t["held_out"])
    links=[(c,ps) for c,ps in edges if c in domain and (set(ps)&domain) and name in ({c}|(set(ps)&domain))]
    actual=component(edges,[name],domain,held)
    expected=vertex_closure(edges,[name],domain,held)
    need(not links and name in held and actual==wave["eligible"]==[name] and expected==[],
         "did not isolate a single unlinked reconsideration")
    after=wave["after"]
    result={"original_integrity_gate":"WITHHELD","original_error":original,"seed":seed,"phase":96,
            "last_fully_verified_predecessor_checkpoint":88,"last_verified_state_digest":p88["state_digest"],
            "trace_sha256":checksum(fn),"isolated_law":name,"verified_incident_links":len(links),
            "confirmed_action":t["visits"][after-1]["action"],"action_visit":after,
            "native_component_return":actual,"independent_hyperedge_fixed_point":expected,
            "deferred_due_to_unlinked_requeue":name in t["last_debt"],
            "visited_again_after_wave":any(v["target"]==name for v in t["visits"][after:]),
            "synthetic_isolated_endpoint_production":component(set(),[name],{name},{name}),
            "synthetic_isolated_endpoint_verifier":vertex_closure(set(),[name],{name},{name}),
            "cause":"Defaultdict adjacency lookup on an isolated root inserts an empty entry, and the production final predicate checks membership rather than nonempty incidence.",
            "consequence":"Identity and soundness of already inspected mathematical witnesses do not certify the invalid target scope. Original locked gate stays failed. No predecessor or acquisition data changed."}
    return result


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("directory",type=Path);a.add_argument("result",type=Path);p=a.parse_args()
    result=diagnose(p.directory)
    with p.result.open("xb") as f:f.write(blob(result)+b"\n")
    print(result,flush=True)
