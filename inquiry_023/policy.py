"""Cold-start state rather than truth labels on the learner wire."""
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from . import baselines as base, dsl_rec as dr
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baselines as base
    import dsl_rec as dr


CORE = "EXPERIENCE-STATE-DISCOVERY"
FIXED = "FIXED-STATE-LEARNER"
MEMORYLESS = "MEMORYLESS-PROGRAM"
SHORT = "FIXED-WINDOW-SHORT"
LONG = "FIXED-WINDOW-LONG"
SSM = "STRONG-RECURRENT-SSM-BASELINE"
NO_GROWTH = "ABLATE-NO-STATE-GROWTH"
MAP = "ABLATE-NO-UNCERTAINTY"
PLACEBO = "RANDOM-RECURRENT-OP"
NULL = "ADAPTIVE-NULL"


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def entropy(probs):
    return -sum(q * math.log(q) for q in probs if q > 0)


def rows_from(spec, count):
    if "A" in spec:
        return spec["A"]
    return dr.compile_transition_table(spec["trans_asts"], spec["K"], spec["slip_eta"], count)


def emission(spec, o, a):
    if "A" in spec:
        index = (o << 2) | a if spec["use_oa_emit"] else o
        return [row[index] for row in spec["B"]]
    _, mapper = dr.EMIT_FEAT_MAP[spec["feat_name"]]
    f = mapper(o, a)
    return [row[f] for row in spec["emit"]]


def propagate(belief, kernel):
    return [sum(b * row[k] for b, row in zip(belief, kernel)) for k in range(len(belief))]


def bayes(belief, q, y):
    row = [p * (r if y else 1-r) for p, r in zip(belief, q)]
    s = sum(row)
    return [v/s for v in row], s


def point_state(belief):
    index = max(range(len(belief)), key=belief.__getitem__)
    return [float(k == index) for k in range(len(belief))]


def tape_row(o, a, y=None):
    if type(o) is not int or type(a) is not int or not (0 <= o < 4 and 0 <= a < 4):
        raise ValueError("wire input inactive or out of range")
    return {"o": o, "a": a, **({"y": y} if y is not None else {})}


def check_sequence(seq, observed):
    required = {"o", "a", "y"} if observed else {"o", "a"}
    if any(set(r) != required or (observed and (type(r["y"]) is not int or r["y"] not in (0,1))) for r in seq):
        raise ValueError("wire schema prohibits private fields and unobserved future results")
    for row in seq:
        tape_row(**row)


def latent_spec(m):
    return {k:v for k,v in m.items() if k not in ("trans_table", "val_obj", "val_filt_ll", "val_open_ll")}


def ensemble(models, n, map_only=False):
    specs = [latent_spec(x) for x in models]
    weights = dr.softmax([-n*x["val_obj"] for x in models])
    return {"kind": "latent", "members": specs, "weights": weights, "map_only": map_only}


class Predictor:
    def __init__(self, spec, count, snapshot=None):
        self.spec = deepcopy(spec)
        self.kind = spec["kind"]
        self.count = count
        self.kernels = [rows_from(m, count) for m in spec.get("members", [])]
        self.beliefs = [[1/m["K"]]*m["K"] for m in spec.get("members", [])]
        self.weights = list(spec.get("weights", []))
        self.history = []
        self.null = list(spec.get("counts", []))
        self.tree = None
        if self.kind == "window":
            self.tree = base.WindowTreeModel(spec["W"])
            self.tree.tree = deepcopy(spec["tree"])
        if spec.get("map_only"):
            self.beliefs = [point_state(b) for b in self.beliefs]
        if snapshot is not None:
            self.beliefs = snapshot["beliefs"]
            self.weights = snapshot["weights"]
            self.history = snapshot["history"]
            self.null = snapshot["null"]

    def encode(self):
        return deepcopy({"model": self.spec, "beliefs": self.beliefs, "weights": self.weights,
                         "history": self.history, "null": self.null})

    @classmethod
    def decode(cls, saved, count):
        return cls(saved["model"], count, deepcopy(saved))

    def latent_parts(self, o, a, block=False):
        for member, belief, mats, weight in zip(self.spec["members"], self.beliefs, self.kernels, self.weights):
            index = (o << 2) | a if "A" not in member or member["use_oa_trans"] else a
            b = [1/len(belief)]*len(belief) if block else belief
            yield b, emission(member, o, a), mats[index], weight

    def forecast(self, o, a, block=False):
        self.count["forecasts"] += 1
        if self.kind == "window":
            row = self.history + [tape_row(o,a)]
            features = base.extract_window_features(row, len(row)-1, self.spec["W"])
            return self.tree._pred_one(self.tree.tree, features)
        if self.kind == "null":
            return self.null[0]/sum(self.null)
        return dr.clamp(sum(w*sum(x*y for x,y in zip(b,q)) for b,q,_,w in self.latent_parts(o,a,block)))

    def advance(self, o, a, y, p, block=False):
        self.count["state_steps"] += 1
        if self.kind == "window":
            w = self.spec["W"]
            if w:
                self.history = (self.history + [tape_row(o,a,int(p >= .5) if y is None else y)])[-w:]
            return
        if self.kind == "null":
            if y is not None:
                self.null[1-y] += 1
            return
        posterior_weights, states = [], []
        for b,q,mat,w in self.latent_parts(o,a,block):
            self.count["kernel_reads"] += 1
            observed, evidence = (b, 1.0) if y is None else bayes(b,q,y)
            state = propagate(observed, mat)
            states.append(point_state(state) if self.spec.get("map_only") else state)
            posterior_weights.append(w*evidence)
        self.beliefs = states
        self.weights = [w/sum(posterior_weights) for w in posterior_weights]

    def open(self, path, block=False):
        out = []
        for row in path:
            o, a = row["o"], row["a"]
            p = self.forecast(o,a,block)
            out.append(p)
            self.advance(o,a,None,p,block)
        return out

    def information_gain(self, o, a):
        if self.kind != "latent" or not self.beliefs:
            return 0.0
        coupled = [[], []]
        for b,q,mat,w in self.latent_parts(o,a):
            self.count["ig_kernel_reads"] += 1
            for y in (0,1):
                joint = [v*(p if y else 1-p) for v,p in zip(b,q)]
                coupled[y].extend(w*mass for mass in propagate(joint,mat))
        prior = [a+b for a,b in zip(*coupled)]
        conditional = 0.0
        for joint in coupled:
            mass = sum(joint)
            if mass > 0:
                conditional += mass*entropy([v/mass for v in joint])
        return max(0.,entropy(prior)-conditional)


def reverse_labels(probe):
    for i, table in enumerate(probe.kernels):
        k = len(probe.beliefs[i])
        order = list(reversed(range(k)))
        probe.kernels[i] = [[tuple(mat[j][l] for l in order) for j in order] for mat in table]
        probe.beliefs[i] = [probe.beliefs[i][j] for j in order]
        member = probe.spec["members"][i]
        member["emit"] = [member["emit"][j] for j in order]


def conjugate(left, right):
    n = len(left[0])
    return any(all(left[x][i][j] == right[x][order[i]][order[j]]
                   for x in range(16) for i in range(n) for j in range(n))
               for order in permutations(range(n)))


def substitutions(member, counter):
    k = member["K"]
    xs = [dr.ast_to_tuple(a) for a in member["trans_asts"]]
    old = rows_from(member,counter)
    for index, exp in enumerate(xs):
        for expr in (("const",0), ("const",1), ("z",index), ("not",exp), ("o",index), ("a",index)):
            ts = list(xs)
            ts[index] = expr
            next_member = {**member, "trans_asts": ts}
            new = rows_from(next_member,counter)
            counter["non_equivalence_checks"] += 1
            if not conjugate(old,new):
                yield next_member


class Session:
    def __init__(self, config):
        self.c = config
        self.specs = {}
        self.arms = {}
        self.public_history = []
        self.pending = None
        self.cost = Counter()

    def train(self, seq, lottery):
        check_sequence(seq, True)
        split = self.c["train_fit_steps"]
        if len(seq) != self.c["train_steps"] or not 0 < split < len(seq) or self.specs:
            raise ValueError("train split, sample size, or lifecycle error")
        fit, val = seq[:split], seq[split:]
        b = self.c["synth_budget"]
        stats = {}
        for name,w in ((MEMORYLESS,0),(SHORT,self.c["short_window_len"]),(LONG,self.c["long_window_len"])):
            m = base.WindowTreeModel(w).fit(fit,val,self.cost,max_splits=b["max_static_evals"])
            self.specs[name] = {"kind":"window","W":w,"tree":m.tree,"nodes":m.nodes}
            stats[name] = {"val_obj":m.val_obj,"val_filtered":m.val_ll,"val_open":m.val_open_ll}
        kept = {2:[],4:[]}
        k2 = dr.generate_transition_candidates_k2(b["max_trans_cands_k2"],self.cost)
        m2 = dr.fit_best_latent_models(fit,val,2,k2,slip_grid=b["k2_slip_grid"],counter=self.cost,retained=kept[2])
        prior = list(dict.fromkeys(m["trans_asts"][0] for m in kept[2]))[:8]
        k4 = dr.generate_transition_candidates_k4(prior,b["max_trans_cands_k4"],self.cost)
        m4 = dr.fit_best_latent_models(fit,val,4,k4,counter=self.cost,retained=kept[4])
        outcome_counts = [sum(x["y"] for x in seq)+1, sum(1-x["y"] for x in seq)+1]
        self.specs[NULL] = {"kind":"null","counts":outcome_counts}
        self.specs[NO_GROWTH] = self.specs[MEMORYLESS]
        self.specs[FIXED] = ensemble(m2,len(val))
        stat = SHORT if stats[SHORT]["val_obj"]+self.c["window_selection_margin"] < stats[MEMORYLESS]["val_obj"] else MEMORYLESS
        alternatives = {2:m2,4:m4}
        objective = {k:xs[0]["val_obj"]+self.c["latent_gate_cost"][str(k)] for k,xs in alternatives.items()}
        k = min(objective,key=objective.get)
        state_needed = objective[k] < stats[stat]["val_obj"]
        route = alternatives[k] if state_needed else []
        self.specs[CORE] = ensemble(route,len(val)) if route else self.specs[stat]
        self.specs[MAP] = {**self.specs[CORE],"map_only":True} if route else self.specs[stat]
        if route:
            first_per_transition = {}
            for model in kept[k]:
                first_per_transition.setdefault(model["trans_asts"],model)
            order = sorted(first_per_transition,key=lambda x: hashlib.sha256(packed([lottery,x])).digest())
            random_models = []
            for ast in order[:len(route)]:
                m = first_per_transition[ast]
                emit = dr._forward_backward_fit_emission(seq,m["trans_table"],k,m["feat_name"],n_iters=5,counter=self.cost)
                random_models.append({**m,"emit":emit})
            self.specs[PLACEBO] = ensemble(random_models,len(val))
        else:
            self.specs[PLACEBO] = self.specs[stat]
        learned = base.fit_strong_ssm_baseline(fit,val,str(lottery),b["ssm_em_restarts"],b["ssm_em_iters"],self.cost)
        ssm = {"K":learned.K,"A":learned.A,"B":learned.B,"use_oa_trans":learned.use_oa_trans,"use_oa_emit":learned.use_oa_emit}
        self.specs[SSM] = {"kind":"ssm","members":[ssm],"weights":[1.0]}
        self.reset()
        return {"state_needed":state_needed,"K":k if route else 1,"structure":("recurrent" if route else stat),
                "objective":objective,"static_validation":stats,"training_actions":len(seq),"fit_steps":split,
                "K2_candidates":len(k2),"K4_candidates":len(k4),"state_sources":[m["trans_asts"] for m in route],
                "prior_K2_parents":prior,"storage_bytes":{a:len(packed(p)) for a,p in self.specs.items()},
                "training_counters":dict(self.cost)}

    def reset(self, active_only=False):
        if self.pending is not None or not self.specs:
            raise ValueError("reset would discard a pending observation")
        self.arms = {key:Predictor(spec,self.cost) for key,spec in self.specs.items() if not active_only or key == CORE}
        self.public_history = []
        return {"models": sorted(self.arms)}

    def forecast(self, o, a):
        tape_row(o,a)
        if self.pending is not None:
            raise ValueError("one-step prediction is already awaiting an outcome")
        pred = {key:arm.forecast(o,a) for key,arm in self.arms.items()}
        self.pending = (o,a,pred)
        return {"predictions":pred}

    def observe(self, y):
        if self.pending is None or type(y) is not int or y not in (0,1):
            raise ValueError("observation requires locked prediction and binary outcome")
        o,a,pred = self.pending
        for key,arm in self.arms.items():
            arm.advance(o,a,y,pred[key])
        self.public_history.append(tape_row(o,a,y))
        self.pending = None
        return {}

    def checkpoint(self):
        if self.pending is not None:
            raise ValueError("cannot checkpoint an unconsumed prediction")
        cp = {"arms":{key:arm.encode() for key,arm in self.arms.items()},
              "visible_history":self.public_history,"runtime_rng":"DETERMINISTIC"}
        return {"checkpoint":cp,"sha256":hashlib.sha256(packed(cp)).hexdigest(),
                "serialized_bytes":len(packed(cp))}

    def open(self, path):
        check_sequence(path,False)
        if self.pending is not None:
            raise ValueError("open-loop cannot use a pending teacher signal")
        return {key:Predictor.decode(arm.encode(),self.cost).open(path) for key,arm in self.arms.items()}

    def interventions(self, path):
        check_sequence(path,False)
        saved = self.checkpoint()
        state = saved["checkpoint"]["arms"][CORE]
        orig = Predictor.decode(state,self.cost).open(path)
        if state["model"]["kind"] != "latent":
            return {"reference":False,"original":orig,"checkpoint":saved["sha256"]}
        block = Predictor.decode(state,self.cost).open(path,block=True)
        trial = Predictor.decode(state,self.cost)
        for b in trial.beliefs:
            low = min(range(len(b)),key=b.__getitem__)
            b[:] = [float(i == low) for i in range(len(b))]
        perturbed_start = deepcopy(trial.beliefs)
        perturbed = trial.open(path)

        sham = Predictor.decode(state,self.cost)
        for i,m in enumerate(sham.spec["members"]):
            sham.spec["members"][i] = dr.apply_sham_transition_transform(m)
        sham.kernels = [rows_from(m,self.cost) for m in sham.spec["members"]]
        sham_predictions = sham.open(path)

        relabeled = Predictor.decode(state,self.cost)
        reverse_labels(relabeled)
        relabeled_predictions = relabeled.open(path)
        replacement, replaced, best_key = None, orig, (-1,-1.)
        # Change exactly one live member; never rank candidates with panel outcomes.
        for index, member in enumerate(state["model"]["members"]):
            for sub in substitutions(member,self.cost):
                trial = Predictor.decode(state,self.cost)
                trial.spec["members"][index] = sub
                trial.kernels[index] = rows_from(sub,self.cost)
                candidate = trial.open(path)
                deltas = [abs(x-y) for x,y in zip(candidate,orig)]
                score = (sum(x >= self.c["iv_min_point_shift"] for x in deltas),sum(deltas))
                if score > best_key:
                    best_key = score
                    replaced = candidate
                    replacement = {"member":index,"asts":sub["trans_asts"],"shift_count":score[0]}
                if score[0] >= self.c["iv_min_changed_steps"]:
                    break
            if best_key[0] >= self.c["iv_min_changed_steps"]:
                break

        restored_wire = json.loads(packed(saved["checkpoint"]))
        restored = Predictor.decode(restored_wire["arms"][CORE], self.cost).open(path)
        if hashlib.sha256(packed(restored_wire)).hexdigest() != saved["sha256"]:
            raise ValueError("checkpoint changed")
        return {"reference":True,"checkpoint":saved["sha256"],"original":orig,"block":block,
                "perturb":perturbed,"perturbed_start":perturbed_start,"replace":replaced,
                "replacement":replacement,"sham":sham_predictions,
                "sham_asts":[m["trans_asts"] for m in sham.spec["members"]],
                "relabel":relabeled_predictions,
                "restored":restored,"restore_checkpoint":saved["sha256"]}

    def select(self, o, fallback):
        tape_row(o,fallback)
        if self.pending is not None:
            raise ValueError("action choice cannot follow a pending outcome")
        scores = [self.arms[CORE].information_gain(o,a) for a in range(4)]
        informative = max(scores)-min(scores) > 1e-12
        chosen = max(range(4),key=scores.__getitem__) if informative else fallback
        return {"scores":scores,"choice":chosen,"used_information":informative,"default_action":fallback}

    def tally(self):
        return {"cost":dict(self.cost)}


def worker():
    session = None
    started = time.process_time()
    allowed = {"train","reset","forecast","observe","checkpoint","open","interventions","select","tally"}
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds":time.process_time()-started}),flush=True)
            return
        if op == "init":
            session = Session(**args)
            result = {"core_states":0}
        elif op in allowed and session is not None:
            result = getattr(session,op)(**args)
        else:
            raise ValueError(f"bad request {op}")
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__ == "__main__":
    worker()
