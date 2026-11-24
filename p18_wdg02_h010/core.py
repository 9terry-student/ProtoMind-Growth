"""Bounded learned concept DAG. No evaluator or world metadata enters this module."""
from dataclasses import asdict, dataclass
import hashlib
import json
from itertools import combinations
import numpy as np


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


@dataclass(frozen=True)
class Concept:
    uid: str
    version: int
    parents: tuple[str, ...]
    coef: list[float]
    sigma: float
    support: list[list[float]]
    scope_radius: float

    def evaluate(self, design, values):
        return features(design, values) @ np.asarray(self.coef)


def features(base, parents):
    if not parents:
        return base
    z = np.column_stack(parents)
    channel = np.column_stack([z, z*z, z*base[:, 1:2], z*base[:, 2:3], z*base[:, 3:4]])
    if z.shape[1] == 2:
        channel = np.column_stack([channel, z[:, 0]*z[:, 1]])
    return np.column_stack([base, channel])


def fit(x, y, reg=0.16):
    return np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1]), x.T @ y)


def arrays(rows):
    return (np.asarray([r["x"] for r in rows]), np.asarray([r["a"] for r in rows]),
            np.asarray([r["y"] for r in rows]))


class Core:
    max_depth = 4
    max_nodes = 12

    def __init__(self, seed):
        self.seed = seed
        self.nodes = {}
        self.blocked = set()
        self.replacements = {}
        self.rows = {}
        self.events = []
        self.failures = []
        self.rng = np.random.default_rng(seed)
        self.w = self.rng.normal(0, 1.2, (7, 12))
        self.b = self.rng.uniform(-np.pi, np.pi, 12)
        self.transition = None

    def base(self, x, a):
        a = np.eye(3)[np.asarray(a, dtype=int)]
        x = np.asarray(x)
        joined = np.column_stack([a, x])
        return np.column_stack([np.ones(len(x)), joined, x*x, np.cos(joined @ self.w + self.b)])

    def validate(self):
        if len(self.nodes) > self.max_nodes:
            raise ValueError("Node cap")
        depths = {}
        visiting = set()
        def depth(uid):
            if uid in visiting:
                raise ValueError("Concept cycle")
            if uid not in depths:
                visiting.add(uid)
                parent_depth = max((depth(p) for p in self.nodes[uid].parents), default=-1)
                depths[uid] = parent_depth + 1
                visiting.remove(uid)
            return depths[uid]
        if max(map(depth, self.nodes), default=0) > self.max_depth:
            raise ValueError("Depth cap")
        return depths

    def _eval(self, uid, base, cache):
        if uid in cache:
            return cache[uid]
        if uid in self.blocked:
            value = np.zeros(len(base))
        else:
            node = self.replacements.get(uid, self.nodes[uid])
            parents = [self._eval(p, base, cache) for p in node.parents]
            value = node.evaluate(base, parents)
        cache[uid] = value
        return value

    def flattened(self, uid):
        """Inline a DAG into a statically expanded tree, duplicating shared subexpressions."""
        if uid in self.blocked:
            return lambda base: np.zeros(len(base))
        node = self.replacements.get(uid, self.nodes[uid])
        subexpressions = tuple(self.flattened(p) for p in node.parents)
        return lambda base: node.evaluate(base, [expr(base) for expr in subexpressions])

    def snapshot(self):
        return {"seed": self.seed, "nodes": {k: asdict(v) for k, v in self.nodes.items()},
                "blocked": sorted(self.blocked), "replacements": {k: asdict(v) for k, v in self.replacements.items()},
                "rows": self.rows, "events": self.events, "failures": self.failures,
                "rng": self.rng.bit_generator.state, "w": self.w.tolist(), "b": self.b.tolist(),
                "transition": None if self.transition is None else self.transition.tolist()}

    def seal(self):
        state = json.loads(canonical(self.snapshot()))
        return {"state": state, "sha256": digest(state)}

    @classmethod
    def restore(cls, sealed):
        s = sealed["state"]
        if digest(s) != sealed["sha256"]:
            raise ValueError("State hash mismatch")
        s = json.loads(canonical(s))
        obj = cls(s["seed"])
        for name in ("nodes", "replacements"):
            setattr(obj, name, {k: Concept(**(v | {"parents":tuple(v["parents"])})) for k,v in s[name].items()})
        obj.blocked = set(s["blocked"])
        obj.rows, obj.events, obj.failures = s["rows"], s["events"], s["failures"]
        obj.rng.bit_generator.state = s["rng"]
        obj.w, obj.b = np.asarray(s["w"]), np.asarray(s["b"])
        obj.transition = None if s["transition"] is None else np.asarray(s["transition"])
        obj.validate()
        return obj

    def _candidate(self, rows, channel, parents, flat=False):
        x, a, y = arrays(rows)
        base = self.base(x, a)
        cache = {}
        get = (lambda p: self.flattened(p)(base)) if flat else (lambda p: self._eval(p, base, cache))
        design = features(base, [get(p) for p in parents])
        truth = y[:,channel]
        folds = np.arange(len(y)) % 3
        errors = []
        for i in range(3):
            tr, te = folds != i, folds == i
            errors.extend((design[te] @ fit(design[tr], truth[tr]) - truth[te]) ** 2)
        return fit(design, truth).tolist(), float(np.mean(errors))

    def learn(self, stage, rows, mode="recursive", flat=False):
        self.rows[stage] = rows
        # Context rows and concept candidates are observed data or existing learned callables.
        if mode == "static":
            ready = []
        else:
            ready = [k for k in self.nodes if k.endswith(".0") and k not in self.blocked
                     and (mode != "atomic" or not self.nodes[k].parents)]
        ready = sorted(ready)[-4:]
        subsets = [()] + [(p,) for p in ready] + list(combinations(ready, 2))
        for channel in (0, 1):
            uid = f"{stage}.{channel}"
            candidates = subsets if channel == 0 else [()]
            scores = []
            baseline = None
            best = None
            for parents in candidates:
                coef, error = self._candidate(rows, channel, parents, flat)
                penalized = error * (1 + 0.08*len(parents))
                scores.append({"parents": parents, "cv_mse": error, "penalized": penalized})
                if baseline is None:
                    baseline = error
                    best = (parents, coef, error, error)
                elif penalized < min(baseline * 0.96, best[3]):
                    best = (parents, coef, error, penalized)
            parents, coef, error, _ = best
            x, _, _ = arrays(rows)
            distances = np.linalg.norm(x[:,None] - x[None,:], axis=2)
            np.fill_diagonal(distances, np.inf)
            radius = max(0.35, float(np.quantile(distances.min(axis=1), .90) * 1.65))
            node = Concept(uid, 1, parents, coef, error**.5, x.tolist(), radius)
            self.nodes[uid] = node
            self.events.append({"kind":"learned", "stage":stage, "uid":uid, "parents":parents,
                                "cv_mse":error, "candidates":scores})
        self.validate()
        training = [r for rs in self.rows.values() for r in rs]
        x, a, _ = arrays(training)
        self.transition = fit(self.base(x, a), np.asarray([r["x_next"] for r in training]), 0.08)

    def predict(self, stage, x, a, flat=False):
        base = self.base(x, a)
        cache = {}
        ids = [stage + ".0", stage + ".1"]
        if flat:
            return np.column_stack([self.flattened(k)(base) for k in ids])
        return np.column_stack([self._eval(k, base, cache) for k in ids])

    def step_predict(self, x, a):
        return self.base(x, a) @ self.transition

    def should_hold(self, stage, x):
        node = self.nodes[stage + ".0"]
        dist = np.linalg.norm(np.asarray(x)[:,None] - np.asarray(node.support)[None,:],axis=2).min(axis=1)
        return dist > node.scope_radius

    def replace_c(self, kind):
        from dataclasses import replace
        c = self.nodes["C.0"]
        if kind == "random":
            weights = self.rng.normal(size=len(c.coef))
            weights *= np.linalg.norm(c.coef) / max(1e-12,np.linalg.norm(weights))
            coef = weights.tolist()
        elif kind == "content":
            coef, _ = self._candidate(self.rows["C"], 1, c.parents)
        else:
            raise ValueError(kind)
        self.replacements[c.uid] = replace(c, coef=coef)

    def selective_revision(self, rows, downstream_rows, *, enabled=True):
        from dataclasses import replace
        x, a, y = arrays(rows)
        pred = self.predict("C", x, a)
        errors = ((pred-y)**2).mean(axis=0)
        changed = [name for ch, name in enumerate(("C.0","C.1"))
                   if errors[ch] > max(0.015, 2.5*self.nodes[name].sigma**2)]
        record = {"kind":"revision", "detected":changed, "validation_mse":errors.tolist(), "affected":[]}
        if enabled:
            affected = set(changed)
            for uid in sorted(self.nodes):
                if affected.intersection(self.nodes[uid].parents):
                    affected.add(uid)
            for uid in sorted(affected):
                old = self.nodes[uid]
                stage, ch = uid.split(".")
                data = rows if stage=="C" else downstream_rows
                coef, mse = self._candidate(data, int(ch), old.parents)
                self.failures.append({"node":asdict(old), "observed":rows,
                                      "reason":"challenge residual above fixed threshold" if uid in changed else "parent revision"})
                self.nodes[uid] = replace(old, version=old.version+1, coef=coef, sigma=mse**.5)
            record["affected"] = sorted(affected)
        self.events.append(record)
        return record
