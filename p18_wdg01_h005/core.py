"""Numeric learner. A capsule contains fitted sufficient statistics, not oracle rules."""
import copy
from itertools import permutations, product

import numpy as np

from p18_open_concept_h004.wire import digest

SENSOR_CANDIDATES = np.asarray([np.eye(3)[:, order] * signs
                                for order in permutations(range(3)) for signs in product((-1, 1), repeat=3)])
ACT_CANDIDATES = np.asarray(list(permutations(range(3))))
CHAN = (0, 1)
PAIR_SENSOR = np.repeat(np.arange(len(SENSOR_CANDIDATES)), len(ACT_CANDIDATES))
PAIR_ACTION = np.tile(np.arange(len(ACT_CANDIDATES)), len(SENSOR_CANDIDATES))


class Features:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, 1.65, (3, 24))
        self.bias = rng.uniform(0, 2*np.pi, 24)

    def __call__(self, x):
        x = np.asarray(x)
        wave = np.cos(x @ self.weights + self.bias) * np.sqrt(2 / len(self.bias))
        return np.concatenate((np.ones(x.shape[:-1]+(1,)), .66*x, wave), axis=-1)

    def export(self):
        return {"weights":self.weights.tolist(),"bias":self.bias.tolist()}


class Ridge:
    def __init__(self, features):
        self.features = features
        d = 4 + len(features.bias)
        self.gram = np.broadcast_to(.075*np.eye(d), (2,3,d,d)).copy()
        self.cross = np.zeros((2,3,d))
        self.weights = np.zeros_like(self.cross)
        self.counts = np.zeros((2,3), dtype=int)
        self.solves = 0

    def observe(self, row, channels=CHAN):
        x,a,y = row
        f = self.features(x)
        for c in channels:
            self.gram[c,a] += np.outer(f,f)
            self.cross[c,a] += f * y[c]
            self.weights[c,a] = np.linalg.solve(self.gram[c,a], self.cross[c,a])
            self.counts[c,a] += 1
            self.solves += 1

    def predict(self, x):
        return np.einsum("...d,cad->...ac", self.features(x), self.weights, optimize=True)

    def export(self):
        return {k:getattr(self,k).tolist() for k in ("gram","cross","weights","counts")}


class TransferMap:
    def __init__(self, sources):
        self.sources = sources
        self.candidates = np.zeros((0, len(sources)*len(PAIR_SENSOR), 2))
        self.prob = np.full(len(sources)*len(PAIR_SENSOR), 1/(len(sources)*len(PAIR_SENSOR)))
        self.work_terms = 0

    def all(self, x):
        xs = np.asarray(x)
        mapped = np.einsum("ni,sij->snj", xs, SENSOR_CANDIDATES)
        result = []
        for m in self.sources:
            predicted = m.predict(mapped)
            self.work_terms += len(xs)*len(SENSOR_CANDIDATES)*6*m.weights.shape[-1]
            result.append(predicted[PAIR_SENSOR[:,None,None],
                                    np.arange(len(xs))[None,:,None],
                                    ACT_CANDIDATES[PAIR_ACTION,None,:], :])
        return np.concatenate(result, axis=0)

    def add(self, row):
        x,a,y = row
        preds = self.all([x])[:,0,a,:]
        self.candidates = np.concatenate((self.candidates,(preds-np.asarray(y))[None,:,:]**2))

    def fit(self, channels=CHAN):
        if not len(self.candidates) or not channels:
            return
        energy = self.candidates[:,:,list(channels)].sum(axis=(0,2))
        likelihood = np.exp(-(energy-energy.min())/.105)
        self.prob = likelihood / likelihood.sum()

    def prediction(self, x):
        arr = self.all(x)
        mu = np.einsum("m,mnac->nac",self.prob,arr)
        var = np.einsum("m,mnac->nac",self.prob,(arr-mu)**2)
        return mu, var

    def likely_channel_mse(self):
        if not len(self.candidates):
            return np.array([np.inf,np.inf])
        return self.candidates[:,self.prob.argmax(),:].mean(axis=0)

    def export(self):
        i = int(self.prob.argmax())
        k = i % len(PAIR_SENSOR)
        return {"sensor": SENSOR_CANDIDATES[PAIR_SENSOR[k]].tolist(),
                "actions": ACT_CANDIDATES[PAIR_ACTION[k]].tolist(),
                "source_index": i//len(PAIR_SENSOR),"confidence":float(self.prob[i]),
                "posterior":self.prob.tolist()}


class Core:
    def __init__(self, seed, identity, bounds):
        self.features = Features(seed)
        self.models = {}
        self.rows = {}
        self.identity = identity
        self.token = id(self)
        self.bounds = bounds
        self.capsule = None
        self.events = []

    def enter_source(self, phase):
        self.models[phase] = Ridge(self.features)
        self.rows[phase] = []

    def learn_source(self, phase, sample):
        self.rows[phase].append(sample)
        self.models[phase].observe(sample)

    def integrate(self, validation_count):
        bridge = TransferMap([self.models["A"]])
        for row in self.rows["B"][:-validation_count]:
            bridge.add(row)
        bridge.fit()
        x = [r[0] for r in self.rows["B"][-validation_count:]]
        a = [r[1] for r in self.rows["B"][-validation_count:]]
        y = np.asarray([r[2] for r in self.rows["B"][-validation_count:]])
        mapped = bridge.prediction(x)[0][np.arange(len(a)), a]
        losses = np.mean((mapped-y)**2,axis=0)
        lawful = [c for c in CHAN if losses[c] <= self.bounds["scope_mse"]]
        ref = bridge.export()
        self.capsule = copy.deepcopy(self.models["A"])
        for x,a,y in self.rows["B"]:
            mapped_x = np.asarray(x) @ np.asarray(ref["sensor"])
            self.capsule.observe([mapped_x.tolist(),ref["actions"][a],y], lawful)
        self.bridge = {"map":ref,"validation_mse":losses.tolist(),"pooled_channels":lawful}
        for c in CHAN:
            self.events.append({"stage":"B","event":"PUBLISH" if c in lawful else "RETAIN_A_ONLY",
                "knowledge":f"source:{c}","dependencies":[f"A:{c}"]+([f"B:{c}"] if c in lawful else []),
                "validation_mse":float(losses[c]),"status":"AVAILABLE"})

    def start_target(self, treatment):
        self.treatment = treatment
        self.models["C"] = Ridge(self.features)
        self.rows["C"] = []
        self.quarantine = set()
        self.residuals = {c:[] for c in CHAN}
        self.since = {c:0 for c in CHAN}
        self.source_refs = []
        if self.capsule is not None:
            source = self.capsule
            if treatment == "SHUFFLED_KNOWLEDGE":
                source = copy.deepcopy(source)
                source.weights[0] = -source.weights[0, [2,0,1]]
            self.source_refs = [self.models["A"], self.models["B"]] if treatment == "NONINTEGRATING" else [source]
        self.mapper = TransferMap(self.source_refs) if self.source_refs and treatment != "TRANSFER_BLOCK" else None

    def routing(self):
        if self.mapper is None:
            return np.array([False,False])
        if self.treatment == "FORCE_INTEGRATE":
            return np.array([True,True])
        available = [c not in self.quarantine for c in CHAN]
        evidence = self.mapper.likely_channel_mse()
        return np.asarray(available) & ((len(self.rows["C"]) < self.bounds["temporary_routing_min_samples"])
                                      | (evidence <= self.bounds["scope_mse"]))

    def alternatives(self, x):
        local = self.models["C"].predict(x)
        if self.mapper is None:
            return local, np.zeros_like(local), np.zeros_like(local)
        source, var = self.mapper.prediction(x)
        return local, source, var

    def predict(self, x, blocked=()):
        local, source, _ = self.alternatives(x)
        return self.combine(local, source, blocked)

    def combine(self, local, source, blocked=()):
        mask = self.routing()
        if blocked:
            mask[list(blocked)] = False
        n = len(self.rows["C"])
        blend = max(.64, 1-n*.017)
        return local + blend * mask * (source - local)

    def question(self, xs, rng, guided):
        local, source, var = self.alternatives(xs)
        if guided and self.mapper is not None:
            active = np.asarray([c not in self.quarantine for c in CHAN])
            scores = (var*active + .07*((source-local)**2)*active).mean(axis=2)
            if not active.any():
                scores = np.broadcast_to(1/(1+self.models["C"].counts.mean(axis=0)),(len(xs),3))
            i,a = np.unravel_index(scores.argmax(),scores.shape)
        else:
            scores = np.zeros((len(xs),3))
            i,a = rng.integers(len(xs)),rng.integers(3)
        return [int(i),int(a)], local, source, var, scores

    def learn_target(self, row, committed_source):
        n = len(self.rows["C"])
        mask_before = self.routing()
        self.rows["C"].append(row)
        self.models["C"].observe(row)
        if self.mapper is None:
            return
        newly_held = []
        if n >= 8 and self.treatment != "FORCE_INTEGRATE":
            for c in CHAN:
                residual = float(abs(committed_source[c]-row[2][c]))
                history = self.residuals[c]
                if (mask_before[c] or (history and history[-1][1])) and c not in self.quarantine:
                    history.append([n, residual >= self.bounds["challenge_residual"], residual])
                    if len(history) >= self.bounds["challenge_streak"] and all(v[1] for v in history[-2:]):
                        self.quarantine.add(c)
                        self.since[c] = history[-2][0]
                        newly_held.append(c)
                        self.events.append({"stage":"C","event":"HOLD","scope":f"C:{c}",
                                            "step":n,"witnesses":history[-2:],
                                            "affected_dependency":f"source:{c}","retained_sources":["A","B"]})
        for c in newly_held:
            clean = Ridge(self.features)
            for obs in self.rows["C"][self.since[c]:]:
                clean.observe(obs,(c,))
            model = self.models["C"]
            for key in ("weights","gram","cross","counts"):
                getattr(model,key)[c] = getattr(clean,key)[c]
            model.solves += clean.solves
        self.mapper.add(row)
        self.mapper.fit([c for c in CHAN if c not in self.quarantine])
        mask_after = self.routing()
        for c in CHAN:
            if mask_before[c] != mask_after[c]:
                self.events.append({"stage":"C","event":"ROUTE_ADMIT" if mask_after[c] else "ROUTE_FALLBACK",
                                    "scope":f"C:{c}","step":n,"source":f"source:{c}",
                                    "mapped_sample_mse":float(self.mapper.likely_channel_mse()[c])})

    def export(self):
        return {"id":self.identity,"runtime_token":self.token,"features":self.features.export(),
                "models":{k:v.export() for k,v in self.models.items()},
                "experience_sha256":{k:digest(v) for k,v in self.rows.items()},
                "source_capsule":self.capsule.export() if self.capsule is not None else None,
                "bridge":getattr(self,"bridge",None),"map":self.mapper.export() if getattr(self,"mapper",None) else None,
                "routing": self.routing().tolist() if "C" in self.rows else None,
                "held":sorted(getattr(self,"quarantine",[])), "witness_history":getattr(self,"residuals",{}),
                "events":self.events}
