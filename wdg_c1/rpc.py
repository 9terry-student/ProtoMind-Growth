import json
from pathlib import Path
import resource
import sys
from time import process_time

sys.path.insert(0,"/runtime/venv/lib/python3.13/site-packages")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wdg01a.common import encode
from wdg_multicore.contract import audit_core_ingress
role=sys.argv[1]
controller=None
if role=="learner":
    from wdg_c1.learner import CausalLearner
else:
    from wdg_c1.evaluator import Evaluator

for line in sys.stdin.buffer:
    try:
        r=json.loads(line)
        op=r.pop("operation")
        if role=="learner":
            audit_core_ingress(r)
        if op=="init":
            controller=(CausalLearner if role=="learner" else Evaluator)(**r)
            result=controller.report() if role=="learner" else controller.opening()
        else:
            allowed={"report","boundary","observe","pin_a","direct","measures","rewind_p18","update_p18",
                     "provenance_attestation"} if role=="learner" else {"data","score","private_audit"}
            if op not in allowed:
                raise ValueError("unsupported RPC")
            result=getattr(controller,op)(**r)
        record={"result":result,"cpu":process_time(),
                "rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        record={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(record)+b"\n")
