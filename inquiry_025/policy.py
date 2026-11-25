"""Apply the same fixed guard after two physical evidence schedules."""
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_024 import policy as candidate
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import prior24 as candidate

base_model = candidate.prior
SCHEDULES = ("STANDARD","MATCHED")
DEPLOY = "deployment"
BASE = "FROZEN-023"


class Session(candidate.Session):
    def __init__(self, config, guard):
        super().__init__(config,guard)
        self.judgments = {}
        self.deployed = False

    def prepare(self, scope):
        self.evidence = []
        self.selected = {}
        self.gather = False
        self.deployed = False
        result = self.reset()
        return {"scope":scope,**result}

    def weigh(self, mode):
        if mode not in SCHEDULES or mode in self.judgments:
            raise ValueError("one prospectively defined schedule per verification")
        locked = self.finish_guard()
        losses = locked["candidates"]
        options = [self.window,base_model.NULL] + ([base_model.CORE] if self.formation else [])
        terms = {k:math.exp(-self.guard["verify_steps"]*(losses[k]-min(losses[i] for i in options))) for k in options}
        total = sum(terms.values())
        result = {"hard":locked["routes"][candidate.SAFE],"soft":{k:v/total for k,v in terms.items()},**locked}
        self.judgments[mode] = result
        return result

    def activate(self):
        if set(self.judgments) != set(SCHEDULES) or self.pending:
            raise ValueError("need both frozen evidence paths")
        self.deployed = True
        return {"conditions":{k:{"hard":v["hard"],"soft":v["soft"]} for k,v in self.judgments.items()}}

    def forecast(self,o,a):
        payload = super().forecast(o,a)
        if self.deployed:
            raw = payload["predictions"]
            variants = {BASE:raw[base_model.CORE],base_model.NULL:raw[base_model.NULL],
                        base_model.SSM:raw[base_model.SSM]}
            for mode,fit in self.judgments.items():
                variants[mode+"/HARD"] = raw[fit["hard"]]
                variants[mode+"/SOFT"] = sum(raw[k]*weight for k,weight in fit["soft"].items())
            self.cost["mixture_forecasts"] += 2
            return {**payload,"applied_predictions":variants}
        return payload


def worker():
    s = None
    start = time.process_time()
    allowed = {"train","prepare","start_guard","weigh","forecast","observe","checkpoint","activate","tally"}
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds":time.process_time()-start}),flush=True)
            return
        if op == "init":
            s = Session(**args)
            result = {"state_slots":0}
        elif s is not None and op in allowed:
            result = getattr(s,op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__ == "__main__":
    worker()
