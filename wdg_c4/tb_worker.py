"""Preserve the native Track B state before the role exits."""
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check, digest, encode
from wdg_c3.tb_learner import PanelLearner
from wdg_multicore.contract import ObservationEnvelope, audit_core_ingress
import numpy as np


class ScopeLearner(PanelLearner):
    def observe(self, payload):
        audit_core_ingress(payload)
        step=self.adapter.knowledge_revision+1
        self.adapter.observe(ObservationEnvelope(step=step,payload=payload))
        return self.knowledge()

    def export(self, name):
        check(name.isascii() and name.replace("_","").isalnum(),"invalid checkpoint name")
        path=Path("/export")/(name+".pt")
        check(not path.exists(),"would overwrite checkpoint")
        data=self.adapter.save_checkpoint(path)
        return {"sha256":data["file_sha256"],"bytes":path.stat().st_size,
                "payload_sha256":data["checkpoint_sha256"],"state":self.knowledge()}

    def restore(self, sha, external=False):
        path=Path("/incoming/state.bin" if external else "/export/base.pt")
        check(sha256(path.read_bytes()).hexdigest()==sha,"checkpoint SHA mismatch")
        self.adapter=self.build()
        self.adapter.load_checkpoint(path)
        self.slots=sorted(self.adapter.learner.discovered)
        self.lineage=[self.knowledge()]
        return self.knowledge()

    def stamp(self):
        model=self.adapter.learner
        self.slots=sorted(model.discovered)
        return {"state":self.knowledge(),"slots":self.slots,
                "gate":{k:float(v) for k,v in model.slot_gate.items()},
                "event_count":len(model.events),"rng":digest(model.rng.bit_generator.state),
                "learner_update_rows":int(model.train_rows)}

    def one_step(self, x, prev, action, bypass=False):
        from track_b_origin.representation import initial, advance
        audit_core_ingress([x,prev,action])
        model=self.adapter.learner
        h=initial(np.asarray(x,dtype=np.float32))
        if prev>=0:
            h=advance(h, np.asarray(prev), np.asarray(x,dtype=np.float32))
        cached=model.slot_gate
        try:
            if bypass:
                model.slot_gate={}
            out,_=model.predict(np.asarray(h)[None],np.asarray([action]),np.asarray([-1]),planning=False)
        finally:
            model.slot_gate=cached
        return {"pred":out[0].tolist(),"state":self.knowledge()}


allowed={"observe","boundary","export","restore","stamp","measures","one_step"}
for line in sys.stdin.buffer:
    try:
        x=json.loads(line); op=x.pop("operation"); audit_core_ingress(x)
        if op=="init":
            model=ScopeLearner(**x); r=model.knowledge()
        elif op in allowed:
            r=getattr(model,op)(**x)
        else:
            raise ValueError("unsupported request")
        reply={"result":r,"cost":{"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    except Exception as exc:
        reply={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(reply)+b"\n")
