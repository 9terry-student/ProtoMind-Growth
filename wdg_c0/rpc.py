"""Role entry point with explicit operations and CPU/RSS receipts."""
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

sys.path.insert(0,"/runtime/venv/lib/python3.13/site-packages")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wdg01a.common import encode
from wdg_multicore.contract import audit_core_ingress

role = sys.argv[1]
controller = None
if role == "learner":
    from wdg_c0.learner import LearnerRole
elif role == "evaluator":
    from wdg_c0.evaluator import Evaluation
else:
    raise ValueError("unknown role")

for line in sys.stdin.buffer:
    try:
        call = json.loads(line)
        operation = call.pop("operation")
        if role == "learner":
            audit_core_ingress(call)
        if operation=="init":
            controller=(LearnerRole if role=="learner" else Evaluation)(**call)
            body=controller.report() if role=="learner" else controller.metadata()
        else:
            allowed = {"observe","checkpoint","probe_restore","forecast","boundary","report"} if role=="learner" else {"data","score"}
            if operation not in allowed:
                raise ValueError("unknown operation")
            body=getattr(controller,operation)(**call)
        response={"result":body,"cpu_seconds":process_time(),
                  "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        response={"error_type":type(exc).__name__,"error":str(exc)}
    sys.stdout.buffer.write(encode(response)+b"\n")
    sys.stdout.buffer.flush()
