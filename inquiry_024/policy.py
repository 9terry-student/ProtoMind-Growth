"""Independent deployment guard for learned 023 candidates."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_023 import policy as prior
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import prior23 as prior


BASE, SPLIT, SAFE = "BASELINE-023", "SPLIT-WINDOW", "SPLIT-ROBUST"


def marginalized(arm, actions, sensor_p):
    out = []
    if arm.kind == "null":
        return [arm.null[0]/sum(arm.null)]*len(actions)

    if arm.kind == "window":
        w = arm.spec["W"]
        frames = {tuple((r["o"],r["a"],r["y"]) for r in arm.history):1.}
        for a in actions:
            prediction, nxt = 0., defaultdict(float)
            for frame,weight in frames.items():
                hist = [{"o":o,"a":act,"y":y} for o,act,y in frame]
                for o,mass in enumerate(sensor_p):
                    row = hist+[{"o":o,"a":a}]
                    features = prior.base.extract_window_features(row,len(hist),w)
                    p = arm.tree._pred_one(arm.tree.tree,features)
                    prediction += weight*mass*p
                    tail = (frame+((o,a,int(p>=.5)),))[-w:] if w else ()
                    nxt[tail] += weight*mass
                    arm.count["marginal_branches"] += 1
            out.append(prediction)
            frames = nxt
        return out

    for action in actions:
        prediction = 0.
        updated = [[0.]*len(b) for b in arm.beliefs]
        for o,mass in enumerate(sensor_p):
            for i,(b,e,mat,w) in enumerate(arm.latent_parts(o,action)):
                prediction += mass*w*sum(x*q for x,q in zip(b,e))
                update = prior.propagate(b,mat)
                for j,v in enumerate(update):
                    updated[i][j] += mass*v
                arm.count["marginal_branches"] += 1
        arm.beliefs = updated
        out.append(prior.dr.clamp(prediction))
    return out


class Session(prior.Session):
    def __init__(self, config, guard):
        super().__init__(config)
        self.guard = guard
        self.evidence = []
        self.gather = False
        self.selected = {}
        self.sensor_distribution = None
        self.formation = None

    def train(self,seq,lottery):
        result = super().train(seq,lottery)
        counts = Counter(r["o"] for r in seq)
        self.sensor_distribution = [(counts[o]+1)/(len(seq)+4) for o in range(4)]
        metrics = result["static_validation"]
        self.window = prior.SHORT if metrics[prior.SHORT]["val_obj"]+self.c["window_selection_margin"] < metrics[prior.MEMORYLESS]["val_obj"] else prior.MEMORYLESS
        self.formation = result["state_needed"]
        return {**result,"window_fallback":self.window,"sensor_distribution":self.sensor_distribution}

    def start_guard(self):
        if self.gather or self.selected or self.pending is not None:
            raise ValueError("new guard cannot overlap a pending message")
        self.gather = True
        return {}

    def observe(self,y):
        if self.gather:
            if self.pending is None:
                raise ValueError("verification lacks a pre-outcome forecast")
            self.evidence.append((self.pending[2],y))
        return super().observe(y)

    def finish_guard(self):
        n = self.guard["verify_steps"]
        if not self.gather or len(self.evidence) != n or self.pending is not None:
            raise ValueError("incomplete independent check")
        comparator = (prior.CORE,self.window,prior.NULL,prior.SSM)
        ll = {a:-sum(math.log(p[a] if y else 1-p[a]) for p,y in self.evidence)/n for a in comparator}
        margin = self.guard["min_guard_mean_gain"]
        ratio = n*(math.log(2)-ll[prior.CORE])
        pass_window = self.formation and ll[self.window]-ll[prior.CORE] >= margin
        pass_robust = pass_window and ll[prior.NULL]-ll[prior.CORE] >= margin and ratio >= self.guard["log_iid_evidence_min"]
        fallback = prior.NULL if ll[self.window]-ll[prior.NULL] >= self.guard["null_fallback_margin"] else self.window
        self.selected = {BASE:prior.CORE,SPLIT:prior.CORE if pass_window else self.window,
                         SAFE:prior.CORE if pass_robust else fallback}
        self.gather = False
        return {"candidates":ll,"log_iid_ratio":ratio,"routes":self.selected,"verification_steps":n}

    def action_only(self,actions):
        if len(actions) != self.guard["action_only_steps"] or any(type(a) is not int or not 0 <= a < 4 for a in actions):
            raise ValueError("only a complete list of numerical actions is accepted")
        if self.pending is not None or not self.selected:
            raise ValueError("new action-free forecast requires a frozen deployment choice")
        routes = {**self.selected,prior.NULL:prior.NULL,prior.SSM:prior.SSM,"WINDOW-FALLBACK":self.window}
        arms = {a:marginalized(prior.Predictor.decode(self.arms[a].encode(),self.cost),actions,self.sensor_distribution)
                for a in set(routes.values())}
        return {a:arms[k] for a,k in routes.items()}


def worker():
    session = None
    start = time.process_time()
    calls = ("train","start_guard","finish_guard","forecast","observe","checkpoint","action_only","tally")
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds":time.process_time()-start}),flush=True)
            return
        if op == "init":
            session = Session(**args)
            reply = {"state_slots":0}
        elif op in calls and session is not None:
            reply = getattr(session,op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(reply,allow_nan=False),flush=True)


if __name__ == "__main__":
    worker()
