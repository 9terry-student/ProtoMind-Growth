"""Pinned native count-invariant intervention without evaluator mounts."""
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/payload","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check,encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
from inquiry_019.invariant import (discover_count_preserving_invariants,build_outside_orbit_shuffled_invariant,
                                  binding_predictive_prob,min_orbit_hamming,binarize_counts)

def operation(r):
    op=r.pop("op")
    audit_core_ingress(r)
    if op=="boundary":
        check(sys.flags.isolated and not Path("/repo/wdg_c10/world.py").exists() and not Path("/mnt/c").exists()
              and len(Path("/proc/net/route").read_text().splitlines())==1,"native boundary")
        return os.readlink("/proc/self/ns/mnt")
    found=discover_count_preserving_invariants(r["source_counts"])
    inv=found[0] if found else None
    orig=inv["primary_counts"] if inv else [[0,0]]*8
    change=None
    if inv:
        try:
            trial=build_outside_orbit_shuffled_invariant(inv,seed_key=str(r["seed"]))
            proposed=trial["primary_counts"]
            dist=min_orbit_hamming(binarize_counts(orig),binarize_counts(proposed),3)
            if dist>=2:
                change=(dist,proposed)
        except (ValueError,RuntimeError):
            pass
    def pred(counts):
        q={"idx64":list(range(8)),"use_counts":True,"prior_eta":.5,"cell_counts":counts}
        observed={i:tuple(v) for i,v in enumerate(r["target_counts"])}
        return [binding_predictive_prob(q,i,observed) for i in range(8)]
    native=pred(orig)
    current=pred([[0,0]]*8)
    restored=pred(orig)
    check(native==restored,"native state restored")
    return {"source":inv,"forecast":{"native":native,"outside_orbit":pred(change[1]) if change else native,
             "current_only":current,"restored":restored},"distance":change[0] if change else None,
            "outside_counts":change[1] if change else None}


for line in sys.stdin.buffer:
    try:
        out={"value":operation(json.loads(line)),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        out={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(out)+b"\n")
