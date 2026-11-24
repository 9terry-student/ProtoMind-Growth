"""Role process reusing the WDG IPC and ingress controls."""
import json
import resource
import sys
from time import process_time

sys.path[:0] = ["/repo","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import encode
from wdg_multicore.contract import audit_core_ingress

role = sys.argv[1]
if role == "learner":
    from wdg_c3.tb_learner import PanelLearner
    actions = {"observe","boundary","pin_a","direct","measures","provenance_attestation"}
else:
    from wdg_c3.tb_eval import RelationPanel
    actions = {"score","data","private_audit"}

for line in sys.stdin.buffer:
    try:
        x = json.loads(line)
        op = x.pop("operation")
        if role == "learner":
            audit_core_ingress(x)
        if op == "init":
            main = PanelLearner(**x) if role == "learner" else RelationPanel(**x)
            data = main.report() if role == "learner" else main.opening()
        elif op in actions:
            data = getattr(main,op)(**x)
        else:
            raise ValueError("unsupported operation")
        r = {"result": data, "cpu": process_time(),
             "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        r = {"error": type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(r)+b"\n")
