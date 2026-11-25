"""Apply a count-preserving, nonequivalent concept intervention in an isolated worker."""
from hashlib import sha256
import json
from pathlib import Path
import pickle
from random import Random
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/payload","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check,encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
from inquiry_017.policy import table_grid_vecs


def fit(request):
    audit_core_ingress(request)
    check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/repo/wdg_c10/world.py").exists(),
          "isolation")
    raw=Path("/state/input.json").read_bytes()
    check(sha256(raw).hexdigest()==request["state_sha"],"checkpoint")
    track,state=pickle.loads(raw)
    check(track=="q017","wrong state")
    first,second=[state["store"].concept_vector(cid) for cid in state["ids"]]
    new=list(second)
    Random(request["seed"]).shuffle(new)
    check(sum(new)==sum(second) and new not in (second,[1-v for v in second]),"ineffective permutation")
    out=[]
    for row in state["phases"]:
        original=table_grid_vecs(row["rows"],[first,second])[0]
        check(original==row["forecasts"]["composition"],"stored state predicts differently")
        out.append([original,table_grid_vecs(row["rows"],[first,new])[0]])
    return out


for line in sys.stdin.buffer:
    try:
        out={"value":fit(json.loads(line)),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        out={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(out)+b"\n")
