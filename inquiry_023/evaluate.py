"""Independent world and prediction audit for the sealed 023 collection."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from inquiry_010.run import source_bytes
from world_discovery_b.record import canonical, digest, verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream

from .run import ACTIVE, BALANCED, C_ARMS, FROZEN_CORE, PASSIVE, PINS, ROOT
from .world import DynamicalWorld23


CORE = "EXPERIENCE-STATE-DISCOVERY"
ML = "MEMORYLESS-PROGRAM"
SH = "FIXED-WINDOW-SHORT"
LG = "FIXED-WINDOW-LONG"
FIX = "FIXED-STATE-LEARNER"
SSM = "STRONG-RECURRENT-SSM-BASELINE"
MAP = "ABLATE-NO-UNCERTAINTY"
RND = "RANDOM-RECURRENT-OP"
NULL = "ADAPTIVE-NULL"


def must(test, what):
    if not test:
        raise ValueError(what)


def read(path):
    return json.loads(path.read_bytes())


def loss(p,y):
    return -math.log(p if y else 1-p)


def metrics(probabilities, records):
    y = [r["y"] for r in records]
    must(len(probabilities) == len(y) and y and all(0 < p < 1 for p in probabilities), "probability domains or size")
    return {"ll":mean(loss(p,r) for p,r in zip(probabilities,y)),
            "brier":mean((p-r)**2 for p,r in zip(probabilities,y))}


def close(first,second):
    return len(first) == len(second) and all(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10) for a,b in zip(first,second))


class Replay:
    def __init__(self, world, tag):
        self.model = world
        self.z = stream(world.ident,f"di23-z0/{tag}").randrange(world.n_states)
        self.random = {k:stream(world.ident,f"di23-{k}/{tag}") for k in ("o","a","y","tr")}
        self.rows = []

    def check(self, row):
        i = len(self.rows)
        o,a = row["o"],row["a"]
        must(i == row["t"] and o == self.random["o"].randrange(4) and a in range(4), "physical input reproduction")
        z = self.z
        history = [(x["o"],x["a"]) for x in self.rows[-2:]]
        p = self.model.emit_prob(z,o,a,history)
        y = int(self.random["y"].random() < p)
        must(row == {"t":i,"o":o,"a":a,"y":y,"true_z":z,"true_p_full":p}, "private physical transition or outcome")
        q = self.model.trans_probs(z,o,a)
        u = self.random["tr"].random()
        total = 0.
        for j,v in enumerate(q):
            total += v
            if u < total:
                self.z = j
                break
        self.rows.append(row)


def ast_value(expression,z,o,a):
    op,*children = expression
    if op == "const":
        return children[0]
    if op in ("z","o","a"):
        return (dict(z=z,o=o,a=a)[op] >> children[0]) & 1
    if op == "not":
        return 1-ast_value(children[0],z,o,a)
    if op == "and":
        return min(ast_value(x,z,o,a) for x in children)
    if op == "if":
        return ast_value(children[1] if ast_value(children[0],z,o,a) else children[2],z,o,a)
    raise ValueError(op)


def kernel(spec):
    if "A" in spec:
        return spec["A"]
    k,slip = spec["K"],spec["slip_eta"]
    tail = slip/(k-1)
    matrix = []
    for o in range(4):
        for a in range(4):
            values = [sum(ast_value(rule,z,o,a) << bit for bit,rule in enumerate(spec["trans_asts"])) for z in range(k)]
            matrix.append([[1-slip if j == v else tail for j in range(k)] for v in values])
    return matrix


def emissions(spec,o,a):
    if "B" in spec:
        x = 4*o+a if spec["use_oa_emit"] else o
        return [row[x] for row in spec["B"]]
    x = {"none":0,"o0":o%2,"o1":o//2,"a0":a%2,"a1":a//2,
         "observation":o,"action":a,"observation_action":4*o+a}[spec["feat_name"]]
    return [row[x] for row in spec["emit"]]


def weighted_move(mass, transition):
    return [sum(mass[j]*row[j] for j in range(len(mass))) for row in zip(*transition)]


class Independent:
    def __init__(self, saved, cold=False):
        self.model = deepcopy(saved["model"])
        self.kind = self.model["kind"]
        self.members = self.model.get("members",[])
        self.arrays = [kernel(m) for m in self.members]
        if cold:
            self.belief = ([[1/m["K"]]*m["K"] for m in self.members] if not self.model.get("map_only")
                           else [[1.]+[0.]*(m["K"]-1) for m in self.members])
            self.weights = list(self.model.get("weights",[]))
            self.history = []
            self.counts = list(self.model.get("counts",[]))
        else:
            self.belief = deepcopy(saved["beliefs"])
            self.weights = list(saved["weights"])
            self.history = deepcopy(saved["history"])
            self.counts = list(saved["null"])

    def states(self,o,a,bypass):
        for i,m in enumerate(self.members):
            b = self.belief[i]
            if bypass:
                b = [1/len(b)]*len(b)
            x = a if "A" in m and not m["use_oa_trans"] else 4*o+a
            yield b,emissions(m,o,a),self.arrays[i][x]

    def tree_probability(self,o,a):
        f = [o%2,o//2,a%2,a//2]
        h = list(reversed(self.history))
        for i in range(self.model["W"]):
            if i >= len(h):
                f += [0]*5
            else:
                x,z,y = h[i]["o"],h[i]["a"],h[i]["y"]
                f += [x%2,x//2,z%2,z//2,y]
        tree = self.model["tree"]
        while not tree["leaf"]:
            kind,*idx = tree["spec"]
            selected = [f[j] for j in idx]
            decision = selected[0] if kind == "bit" else (sum(selected)%2 if kind == "xor" else min(selected))
            tree = tree["right"] if decision else tree["left"]
        return tree["p"]

    def step(self,o,a,y=None,bypass=False):
        if self.kind == "window":
            p = self.tree_probability(o,a)
            width = self.model["W"]
            self.history = (self.history+[{"o":o,"a":a,"y":int(p >= 0.5) if y is None else y}])[-width:] if width else []
            return p
        if self.kind == "null":
            p = self.counts[0]/sum(self.counts)
            if y is not None:
                self.counts[1-y] += 1
            return p

        predicted = 0.
        weights,beliefs = [],[]
        for w,(b,e,T) in zip(self.weights,self.states(o,a,bypass)):
            predicted += w*sum(x*q for x,q in zip(b,e))
            event = list(b) if y is None else [x*(q if y else 1-q) for x,q in zip(b,e)]
            mass = sum(event)
            next_b = weighted_move([v/mass for v in event],T)
            if self.model.get("map_only"):
                k = next_b.index(max(next_b))
                next_b = [float(i == k) for i in range(len(next_b))]
            weights.append(w*(1. if y is None else mass))
            beliefs.append(next_b)
        self.weights = [w/sum(weights) for w in weights]
        self.belief = beliefs
        return min(1-1e-6,max(1e-6,predicted))

    def no_future(self,path,bypass=False):
        return [self.step(x["o"],x["a"],bypass=bypass) for x in path]

    def verify_serialization(self, saved):
        return (close(self.weights,saved["weights"]) and len(self.belief) == len(saved["beliefs"]) and
                all(close(x,y) for x,y in zip(self.belief,saved["beliefs"])) and self.history == saved["history"]
                and self.counts == saved["null"])

    def information(self,o,a):
        if self.kind != "latent":
            return 0.
        value = 0.
        joints = []
        for w,(belief,e,T) in zip(self.weights,self.states(o,a,False)):
            j1 = weighted_move([p*q*w for p,q in zip(belief,e)],T)
            j0 = weighted_move([p*(1-q)*w for p,q in zip(belief,e)],T)
            joints.extend(zip(j0,j1))
        marginals = [sum(x) for x in zip(*joints)]
        for v in joints:
            state = sum(v)
            for obs,marginal in zip(v,marginals):
                if obs > 0.:
                    value += obs*math.log(obs/(state*marginal))
        return max(0.,value)


def verify_interventions(snapshot,path,trial,c):
    checker = Independent(snapshot)
    original = checker.no_future(path)
    must(close(original,trial["original"]),"untouched intervention arm")
    if snapshot["model"]["kind"] != "latent":
        must(not trial["reference"],"state use cannot be claimed for a stateless model")
        return {"formed":False,"reference":False}
    must(trial["reference"],"missing recurrent interventions")

    block = Independent(snapshot).no_future(path,bypass=True)
    must(close(block,trial["block"]),"state use cut")
    shifted = Independent(snapshot)
    for i,b in enumerate(shifted.belief):
        chosen = b.index(min(b))
        shifted.belief[i] = [float(j == chosen) for j in range(len(b))]
    must(shifted.belief == trial["perturbed_start"],"real initial state perturbation")
    must(close(shifted.no_future(path),trial["perturb"]),"perturbed multistep state")

    sham_state = deepcopy(snapshot)
    for original_member, member, wrapped in zip(snapshot["model"]["members"],sham_state["model"]["members"],trial["sham_asts"]):
        must(wrapped == [["not",["not",expr]] for expr in original_member["trans_asts"]],"sham syntax")
        member["trans_asts"] = wrapped
    must(close(Independent(sham_state).no_future(path),trial["sham"]),"uncached sham")

    relabel = Independent(snapshot)
    for i,member in enumerate(relabel.members):
        relabel.belief[i].reverse()
        member["emit"].reverse()
        relabel.arrays[i] = [[list(reversed(row)) for row in reversed(mat)] for mat in relabel.arrays[i]]
    must(close(relabel.no_future(path),trial["relabel"]),"state label permutation")

    replacement = trial["replacement"]
    substantive = False
    if replacement is not None:
        modified = deepcopy(snapshot)
        idx = replacement["member"]
        orig_model = snapshot["model"]["members"][idx]
        member = modified["model"]["members"][idx]
        member["trans_asts"] = replacement["asts"]
        prev,next_ = kernel(orig_model),kernel(member)
        n = member["K"]
        equal = [all(prev[i][j][k] == next_[i][p[j]][p[k]] for i in range(16) for j in range(n) for k in range(n))
                 for p in permutations(range(n))]
        must(not any(equal),"replacement equivalent under a label permutation")
        manual = Independent(modified).no_future(path)
        must(close(manual,trial["replace"]),"actual recurrent replacement execution")
        n_different = sum(abs(x-y) >= c["iv_min_point_shift"] for x,y in zip(original,manual))
        must(n_different == replacement["shift_count"],"divergent steps")
        substantive = n_different >= c["iv_min_changed_steps"]
    must(close(Independent(snapshot).no_future(path),trial["restored"]),"checkpoint forecasts restored")
    return {"formed":True,"reference":substantive,
            "perturb_shift":mean(abs(x-y) for x,y in zip(trial["perturb"],original)),
            "sham_restore_relabel_error":max(abs(o-p) for k in ("sham","restored","relabel") for o,p in zip(original,trial[k]))}
def open_oracle(world,rows,visible_until,shift=None):
    n = world.n_states
    b = [1/n]*n
    p = []
    for i,row in enumerate(rows):
        o,a,y = row["o"],row["a"],row["y"]
        model = shift if shift is not None and i >= visible_until else world
        hist = [(r["o"],r["a"]) for r in rows[max(0,i-2):i]]
        q = [model.emit_prob(z,o,a,hist) for z in range(n)]
        p.append(sum(x*v for x,v in zip(b,q)))
        if i < visible_until:
            b = [x*(v if y else 1-v) for x,v in zip(b,q)]
            b = [x/sum(b) for x in b]
        b = weighted_move(b,[model.trans_probs(z,o,a) for z in range(n)])
    return p


def private_scores(world,rows,start,stop_visible,shift=None):
    cut = rows[start:]
    oracle = open_oracle(world,rows,stop_visible,shift)
    return {"FULL-INFO-ORACLE":metrics([r["true_p_full"] for r in cut],cut),
            "LIMITED-INFO-ORACLE":metrics(oracle[start:],cut)}


def fit_and_open(points,sc,c):
    idx = c["eval_warmup_steps"]
    cp = sc["cp"]["checkpoint"]
    rows = sc["tape"].rows
    must(cp["visible_history"] == [{k:r[k] for k in ("o","a","y")} for r in rows[:idx]] and
         cp["runtime_rng"] == "DETERMINISTIC","checkpoint visible history and randomness")
    output = {"filter":{},"open":{},"long":{}}
    for arm,snapshot in cp["arms"].items():
        m = Independent(snapshot,cold=True)
        filtered = []
        for i,step in enumerate(rows[:len(points)]):
            p = m.step(step["o"],step["a"],step["y"])
            must(close([p],[points[i]["predictions"][arm]]),"independent step prediction")
            filtered.append(p)
            if i == idx-1:
                must(m.verify_serialization(snapshot),"checkpoint full conditional state")
        if len(points) > idx:
            split = len(points)-c["exp_c_eval_steps"] if sc["scope"] in C_ARMS else idx
            output["filter"][arm] = metrics(filtered[split:],rows[split:])
        if "post_probe" in sc:
            saved = sc["post_probe"]["checkpoint"]
            end = idx+c["exp_c_probe_steps"]
            must(saved["visible_history"] == [{k:r[k] for k in ("o","a","y")} for r in rows[:end]],
                 "probe history retained")
            probe = Independent(snapshot)
            for pos in range(idx,end):
                step = rows[pos]
                choice = sc["actions"][pos]
                if sc["scope"] == ACTIVE:
                    estimate = [probe.information(step["o"],a) for a in range(4)]
                    spread = max(estimate)-min(estimate)
                    must(close(estimate,choice["scores"]) and
                         (spread > 1e-12) == choice["used_information"],"expected information gain")
                    if choice["used_information"]:
                        must(estimate[choice["choice"]] >= max(estimate)-1e-10,"information-directed action")
                    else:
                        must(choice["choice"] == choice["default_action"],"information abstention")
                probe.step(step["o"],step["a"],step["y"])
            must(probe.verify_serialization(saved["arms"][arm]),"state carried to actual evaluation")
        if "open" in sc:
            op = sc["open"]
            av = Independent(snapshot).no_future(op["path"])
            must(close(av,op["predictions"][arm]),"future-free prediction and frozen program")
            result = rows[idx:]
            output["open"][arm] = metrics(av,result)
            if sc["scope"] == "primary":
                h = c["eval_short_horizon"]
                output["long"][arm] = metrics(av[h:],result[h:])
    return output


def audit_world(folder,ident,family,c,resource):
    p = folder/f"{ident}.jsonl"
    must(sha256(p.read_bytes()).hexdigest() == resource["sha256"] and p.stat().st_size == resource["bytes"],"world raw seal")
    world = DynamicalWorld23.generate(ident,family)
    roster = set(c["policies"])
    train_lock = None
    fit_seen = False
    scopes, steps, outcomes, actions, checkpoints = {}, {}, {}, {}, {}
    ended = False
    physical = Counter()
    for rec in verified_records(p):
        kind,d,seal = rec["kind"],rec["payload"],rec["sha256"]
        must(not ended,"records after resource seal")
        if kind == "init":
            must(d == {"id":ident,"family":family,"core_states":0} and train_lock is None,"cold start")
        elif kind == "train_settings_lock":
            must(train_lock is None and len(d["path"]) == c["train_steps"] and all(set(x)=={"o","a"} for x in d["path"]),
                 "locked training settings")
            train_lock = seal,d["path"]
        elif kind == "training_observed":
            must(not fit_seen and d["lock"] == train_lock[0] and len(d["observations"]) == c["train_steps"],"bootstrap source")
            boot = Replay(world,"train")
            for expected,row in zip(train_lock[1],d["observations"]):
                must(expected == {"o":row["o"],"a":row["a"]} and row["a"] == world.sample_action(boot.random["a"]),
                     "independent training action schedule")
                boot.check(row)
            fit_seen = True
            physical["train"] += len(boot.rows)
        elif kind == "learned":
            must(fit_seen and d["training_lock"] == train_lock[0] and set(d["storage_bytes"]) == roster and
                 d["fit_steps"] == c["train_fit_steps"] and d["training_actions"] == c["train_steps"] and
                 d["lottery"] == stream(ident,"di23-policy-lottery").getrandbits(64),"training provenance")
            learned = d
        elif kind == "episode":
            scope = d["scope"]
            active = scope in C_ARMS
            must(scope not in scopes and d["tag"] == ("active-shared" if active else scope) and
                 set(d["models"]) == ({CORE} if active else roster) and not (steps or outcomes),"episode reset boundary")
            scopes[scope] = {"scope":scope,"tape":Replay(world,d["tag"]),"predicted":[],"actions":{}}
        elif kind == "action_lock":
            sc = scopes[d["scope"]]
            must(d["scope"] in C_ARMS and d["t"] == len(sc["tape"].rows) and
                 c["eval_warmup_steps"] <= d["t"] < c["eval_warmup_steps"]+c["exp_c_probe_steps"] and
                 ((d["scope"] == ACTIVE and len(d["scores"]) == 4) or d["scores"] is None),"active choice before action")
            actions[seal] = d
            sc["actions"][d["t"]] = d
        elif kind == "prediction_lock":
            scope,point = d["scope"],d["t"]
            sc = scopes[scope]
            must(not steps and not outcomes and point == len(sc["tape"].rows) and
                 set(d["predictions"]) == ({CORE} if scope in C_ARMS else roster) and
                 all(0 < v < 1 for v in d["predictions"].values()),"strict one-step forecast lock")
            if d["choice_lock"] is not None:
                chosen = actions.pop(d["choice_lock"])
                must(chosen["scope"] == scope and chosen["t"] == point and chosen["o"] == d["o"] and
                     chosen["choice"] == d["a"] and d["split"] == "probe","causal action custody")
            if d["panel_lock"] is not None:
                must(d["panel_lock"] == sc["open_hash"] and sc["open"]["path"][point-c["eval_warmup_steps"]] ==
                     {"o":d["o"],"a":d["a"]} and d["split"] == "score","matched filter and open conditions")
            steps[seal] = d
            sc["predicted"].append(d)
        elif kind == "observed":
            lock = steps.pop(d["lock"])
            row = d["row"]
            scope = d["scope"]
            active = scope in C_ARMS
            must(d["returned_to_core"] and lock["scope"] == scope and lock["split"] == d["split"] and
                 (lock["t"],lock["o"],lock["a"]) == (row["t"],row["o"],row["a"]),"locked forecast before disclosure")
            sc = scopes[scope]
            default_a = world.sample_action(sc["tape"].random["a"])
            if scope == BALANCED and d["split"] == "probe":
                if "balance" not in sc:
                    rng = stream(ident,"di23-balanced")
                    schedule = []
                    for i in range(0,c["exp_c_probe_steps"],4):
                        chunk = list(range(4))
                        rng.shuffle(chunk)
                        schedule += chunk
                    sc["balance"] = schedule
                default_a = sc["balance"][row["t"]-c["eval_warmup_steps"]]
            if scope == ACTIVE and d["split"] == "probe":
                must(sc["actions"][row["t"]]["default_action"] == default_a,"common exogenous fallback")
            else:
                must(row["a"] == default_a,"physical behavior of the frozen comparison")
            sc["tape"].check(row)
            physical[scope] += 1
            outcomes[seal] = d["scope"]
        elif kind == "revealed":
            must(outcomes.pop(d["observed"]) == d["scope"],"conditional observation message")
        elif kind in ("checkpoint","post_probe_checkpoint"):
            sc = scopes[d["scope"]]
            must(not steps and not outcomes and digest(d["checkpoint"]) == d["sha256"] and
                 len(canonical(d["checkpoint"])) == d["serialized_bytes"],"checkpoint bytes")
            n = c["eval_warmup_steps"] + (c["exp_c_probe_steps"] if kind == "post_probe_checkpoint" else 0)
            must(len(sc["tape"].rows) == n,"checkpoint time")
            sc["cp" if kind == "checkpoint" else "post_probe"] = d
            checkpoints[seal] = d
        elif kind == "mechanism_changed":
            scope = scopes["shift"]
            start = c["eval_warmup_steps"]
            must(d == {"scope":"shift","at":start,"family":c["shift_target"],"reset":False} and
                 len(scope["tape"].rows) == start,"law change at fixed time without state reset")
            scope["tape"].model = DynamicalWorld23.generate(ident,c["shift_target"])
        elif kind == "open_prediction_lock":
            sc = scopes[d["scope"]]
            must(checkpoints[d["checkpoint"]] is sc["cp"] and "open" not in sc and
                 d["scope"] in ("primary","unseen","shift") and set(d["predictions"]) == roster and
                 len(sc["tape"].rows) == c["eval_warmup_steps"] and all(set(x)=={"o","a"} for x in d["path"]),
                 "public future inputs without future outcomes")
            sc["open"] = d
            sc["open_hash"] = seal
        elif kind == "sealed_observed":
            sc = scopes[d["scope"]]
            index = len(sc["tape"].rows)-c["eval_warmup_steps"]
            row = d["row"]
            must(d["scope"] in ("unseen","shift") and not d["returned_to_core"] and
                 d["lock"] == sc["open_hash"] and d["index"] == index and
                 sc["open"]["path"][index] == {"o":row["o"],"a":row["a"]},"unrevealed outcome custody")
            mode = "unseen_path" if d["scope"] == "unseen" else "train"
            must(row["a"] == world.sample_action(sc["tape"].random["a"],mode,index),"unseen path schedule")
            sc["tape"].check(row)
            physical[d["scope"]] += 1
        elif kind == "intervention_lock":
            sc = scopes["primary"]
            must(d["scope"] == "primary" and d["lock"] == sc["open_hash"] and
                 len(sc["tape"].rows) == c["eval_warmup_steps"] and d["checkpoint"] == sc["cp"]["sha256"],
                 "causal operations locked before panel observations")
            sc["interventions"] = d
        elif kind == "cost":
            must(d["physical"] == resource["physical_interactions"] == dict(physical) and
                 d["cost"] == resource["cpu_counts"] and len(steps)+len(outcomes)+len(actions) == 0 and
                 resource["tip"] == seal,"complete world resource accounting")
            ended = True
        else:
            raise ValueError(kind)
    must(ended and learned["training_counters"]["em_iters"] <= resource["cpu_counts"]["em_iters"],"world final seal")
    warm = c["eval_warmup_steps"]
    lengths = {"primary":warm+c["eval_rollout_steps"],"unseen":warm+c["eval_unseen_path_steps"]}
    if family in c["shift_families"]:
        lengths["shift"] = lengths["unseen"]
    if family in c["exp_c_families"]:
        lengths |= dict.fromkeys(C_ARMS,warm+c["exp_c_probe_steps"]+c["exp_c_eval_steps"])
    must(set(scopes) == set(lengths) and all(len(scopes[s]["tape"].rows) == n for s,n in lengths.items()),"world scope roster")
    if family in c["exp_c_families"]:
        a,b,d = [scopes[s]["tape"].rows[:warm] for s in C_ARMS]
        must(a == b == d,"identical continuous starting experiences before active choice")
    score = {}
    for name,sc in scopes.items():
        rows = sc["tape"].rows
        schema = sc["cp"]["checkpoint"]["arms"]
        must(set(schema) == ({CORE} if name in C_ARMS else roster) and
             all(len(canonical(arm["model"])) == learned["storage_bytes"][k] for k,arm in schema.items()),"fixed model storage size")
        score[name] = fit_and_open(sc["predicted"],sc,c)
        if name == "primary":
            score[name]["filter"].update(private_scores(world,rows,warm,len(rows)))
            score[name]["open"].update(private_scores(world,rows,warm,warm))
            score[name]["long"].update(private_scores(world,rows,warm+c["eval_short_horizon"],warm))
        elif name in C_ARMS:
            probe_end = warm+c["exp_c_probe_steps"]
            score[name]["filter"].update(private_scores(world,rows,probe_end,len(rows)))
            score[name]["physical_state_changes_during_probe"] = sum(r["true_z"]!=s["true_z"]
                          for r,s in zip(rows[warm:probe_end],rows[warm+1:probe_end+1]))
            score[name]["probe_actions"] = [r["a"] for r in rows[warm:probe_end]]
        else:
            score[name]["open"].update(private_scores(world,rows,warm,warm,sc["tape"].model if name == "shift" else None))

    sc = scopes["primary"]
    snapshot = sc["cp"]["checkpoint"]["arms"][CORE]
    is_recurrent = snapshot["model"]["kind"] == "latent"
    must(is_recurrent == learned["state_needed"] and
         ([m["trans_asts"] for m in snapshot["model"].get("members",[])] == learned["state_sources"]),
         "selected executable state provenance")
    trial = sc["interventions"]
    iv = verify_interventions(snapshot,sc["open"]["path"],trial,c)
    if is_recurrent:
        report = sc["tape"].rows[warm:]
        must(trial["restore_checkpoint"] == sc["cp"]["sha256"],"restored complete checkpoint digest")
        iv["block_degradation"] = metrics(trial["block"],report)["ll"]-metrics(trial["original"],report)["ll"]
        iv["replacement_degradation"] = metrics(trial["replace"],report)["ll"]-metrics(trial["original"],report)["ll"]
        iv["replaced_steps"] = trial["replacement"]["shift_count"] if trial["replacement"] else 0
    return {"state_needed":learned["state_needed"],"K":learned["K"],"structure":learned["structure"],
            "scores":score,"interventions":iv,"storage_bytes":learned["storage_bytes"],
            "learning_counts":learned["training_counters"],"resource":resource}


def comparisons(worlds,c):
    groups = c["families"]
    negative = ("memoryless_nonlinear","finite_delay_window","unidentifiable_hidden","iid_null")
    positive = [ids for name,ids in groups.items() if name not in (*negative,"regression_t02_021")]
    pos = [w for ids in positive for w in ids]
    neg = [w for name in negative for w in groups[name]]
    n4 = groups["multistate_4state_dynamics"]
    c_ids = [w for k in c["exp_c_families"] for w in groups[k]]
    checked = [w for w in pos if worlds[w]["interventions"]["reference"]]

    def avg(ids,scope,mode,arm,metric="ll"):
        return mean(worlds[w]["scores"][scope][mode][arm][metric] for w in ids)

    def lift(ids,scope,mode,control):
        return avg(ids,scope,mode,control)-avg(ids,scope,mode,CORE)

    def iv_mean(ids,name):
        return mean(worlds[w]["interventions"].get(name,0.) for w in ids) if ids else 0.

    stats = {
        "pa_min_mem_need_tpr_pos15":sum(worlds[w]["state_needed"] for w in pos)/len(pos),
        "pa_max_mem_need_fpr_neg12":sum(worlds[w]["state_needed"] for w in neg)/len(neg),
        "pa_min_1step_gain_vs_memoryless":lift(pos,"primary","filter",ML),
        "pa_min_1step_gain_vs_window_long":lift(pos,"primary","filter",LG),
        "pa_min_1step_gain_vs_random_rec":lift(pos,"primary","filter",RND),
        "pa_min_4state_gain_vs_fixed_k2":lift(n4,"primary","filter",FIX),
        "pa_max_gap_vs_strong_ssm_pos15":-lift(pos,"primary","filter",SSM),
        "pb_min_openloop_long_gain_vs_memoryless":lift(pos,"primary","long",ML),
        "pb_min_openloop_long_gain_vs_window_long":lift(pos,"primary","long",LG),
        "pb_min_openloop_long_gain_vs_no_uncertainty":lift(pos,"primary","long",MAP),
        "pb_min_unseen_action_gain_vs_window_long":lift(pos,"unseen","open",LG),
        "pb_min_iv_referenced_pos15":len(checked),
        "pb_min_iv_block_state_degradation":iv_mean(checked,"block_degradation"),
        "pb_min_iv_nonequiv_trans_degradation":iv_mean(checked,"replacement_degradation"),
        "pb_min_iv_state_perturb_shift":iv_mean(checked,"perturb_shift"),
        "pb_max_iv_restore_or_sham_err":max(w["interventions"].get("sham_restore_relabel_error",0.) for w in worlds.values()),
        "pc_min_active_ig_gain_vs_passive":avg(c_ids,PASSIVE,"filter",CORE)-avg(c_ids,ACTIVE,"filter",CORE),
        "pc_max_active_ig_reg_vs_balanced":avg(c_ids,ACTIVE,"filter",CORE)-avg(c_ids,BALANCED,"filter",CORE),
        "ps_max_memoryless_reg_vs_static":-lift(groups[negative[0]],"primary","filter",ML),
        "ps_max_finite_delay_reg_vs_window_short":-lift(groups[negative[1]],"primary","filter",SH),
        "ps_max_unidentifiable_excess_over_limited_oracle":-lift(groups[negative[2]],"primary","filter","LIMITED-INFO-ORACLE"),
        "ps_max_null_excess_over_adapt":-lift(groups[negative[3]],"primary","filter",NULL),
        "ps_max_null_false_state_rate":sum(worlds[w]["state_needed"] for w in groups[negative[3]])/len(groups[negative[3]]),
    }
    must(set(stats) == set(c["criteria"]),"exact contract numerical fields")
    passed = {key: (value >= c["criteria"][key] if key.split("_")[1]=="min" else value <= c["criteria"][key])
              for key,value in stats.items()}
    decisions = {prefix:all(v for k,v in passed.items() if k.startswith(prefix.replace("_","").lower()))
                 for prefix in ("P_A","P_B","P_C","P_S")}
    family = {}
    for name,ids in groups.items():
        axes = (("primary","filter"),("primary","open"),("primary","long"),("unseen","open"))
        family[name] = {f"{scope}/{mode}":{arm:{m:avg(ids,scope,mode,arm,m) for m in ("ll","brier")}
                         for arm in worlds[ids[0]]["scores"][scope][mode]}
                        for scope,mode in axes}
        family[name]["K"] = dict(Counter(worlds[w]["K"] for w in ids))
        if name in c["shift_families"]:
            family[name]["shift/open"] = {arm:{m:avg(ids,"shift","open",arm,m) for m in ("ll","brier")}
                         for arm in worlds[ids[0]]["scores"]["shift"]["open"]}
    public = {scope:{mode:{arm:{m:avg(pos,scope,mode,arm,m) for m in ("ll","brier")}
              for arm in worlds[pos[0]]["scores"][scope][mode]} for mode in modes}
              for scope,modes in (("primary",("filter","open","long")),("unseen",("open",)))}
    return {"metrics":stats,"checks":passed,"contract_sections":decisions,"all_conditions_met":all(decisions.values()),
            "positives":public,"families":family,"positive_K":dict(Counter(worlds[w]["K"] for w in pos)),
            "intervention_full_denominator":{k:iv_mean(pos,k) for k in ("block_degradation","replacement_degradation","perturb_shift")},
            "active":{k:{m:avg(c_ids,k,"filter",CORE,m) for m in ("ll","brier")} for k in C_ARMS}}


def evaluate(folder):
    start = time.process_time()
    manifest,collection,release = [read(folder/f) for f in ("manifest.json","collection.json","CPU_RELEASE.json")]
    must(manifest["lease"] == release["lease"] and release["status"] == "RELEASED" and
         collection["manifest_sha256"] == sha256((folder/"manifest.json").read_bytes()).hexdigest(),"collection custody")
    must(set(manifest["pinned_lf"]) == set(PINS) and manifest["pinned_lf"]["world_discovery_b/core.py"] == FROZEN_CORE,
         "source protection and complete source roster")
    for path,expected in manifest["pinned_lf"].items():
        committed = subprocess.check_output(["git","show",f"{manifest['code_commit']}:{path}"],cwd=ROOT)
        must(sha256(committed).hexdigest() == sha256(source_bytes(ROOT/path)).hexdigest() == expected,"frozen code and contract")
    c = manifest["contract"]
    worlds = {}
    for family,ids in c["families"].items():
        for ident in ids:
            rs = read(folder/f"{ident}.resource.json")
            must(rs == collection["roster"][ident],"resource receipt")
            worlds[ident] = audit_world(folder,ident,family,c,rs)
    must(len(worlds)==30 and set(worlds)==set(collection["roster"]),"verified world roster")
    results = comparisons(worlds,c)
    cost = Counter()
    for v in worlds.values():
        cost.update(v["resource"]["physical_interactions"])
    write_new(folder/"evaluation.json",{"status":"INDEPENDENTLY_VERIFIED","worlds":worlds,"sealed_leaks":0,
              "evaluator_cpu_seconds":time.process_time()-start,"cost_physical":dict(cost),**results})


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve())
