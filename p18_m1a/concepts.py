"""Depth-two relation learning on the frozen Core's numerical grammar."""
from __future__ import annotations

import copy
import itertools

import numpy as np

from p18_m0_unified.core_unified import (
    _fit_1d_linear_loo,
    _fit_1d_threshold_loo,
    _fit_2d_partition_loo,
    _fit_2d_product_loo,
    digest,
    eval_model_delta,
)

from .causal import QualifiedInquiryCore


TWO_D = {"PRODUCT_2D", "PARTITION_2D"}
GRAMMAR = ["CONSTANT", "LINEAR_1D", "THRESHOLD_1D", "PARTITION_2D", "PRODUCT_2D"]
LIVE = "LIVE"
HOLD = "HOLD"


def matrices(rows, action, target):
    selected = [row for row in rows if row[1] == action]
    x = np.asarray([row[0] for row in selected], dtype=float)
    y = np.asarray([row[2][target] - row[0][target] for row in selected])
    return x, y


def predict(model, x):
    return np.asarray([eval_model_delta(model, row) for row in x])


def mse(predicted, actual):
    return float(np.mean(np.square(predicted - actual)))


def fixed_partition(x, y, prior):
    s1, s2 = model_inputs(prior)
    q = 2 * (x[:, s1] >= prior["cut1"]) + (x[:, s2] >= prior["cut2"])
    buckets = [y[q == cell] for cell in range(4)]
    counts = [len(b) for b in buckets]
    if min(counts) < 2:
        return None
    means = [float(b.mean()) for b in buckets]
    errors = [float(np.square(b - mean).sum()) for b, mean in zip(buckets, means)]
    loo = sum(err * (count / (count - 1)) ** 2 for err, count in zip(errors, counts)) / len(y)
    return {**prior, "leaves": means, "counts": counts, "train_mse": sum(errors) / len(y),
            "loo_mse": loo, "fit_strategy": "REFIT_PREVIOUS_PARTITION_CUTS"}


def fit_candidate(x, y, target, *, pairs=None, preferred=None):
    constant = {"op": "CONSTANT", "mean": float(y.mean())}
    constant["loo_mse"] = float(y.var() * (len(y) / max(1, len(y) - 1)) ** 2)
    if len(y) < 12 or y.std() < 0.10:
        return constant, constant, 1
    candidates = [constant]
    count = 1
    for fitter in (_fit_1d_threshold_loo, _fit_1d_linear_loo):
        candidate, n = fitter(x, y, target)
        count += n
        if candidate is not None:
            candidates.append(candidate)
    lower = min(candidates, key=lambda model: model["loo_mse"])
    if pairs is None:
        pairs = itertools.combinations((i for i in range(x.shape[1]) if i != target), 2)
    for s1, s2 in pairs:
        for fitter in (_fit_2d_partition_loo, _fit_2d_product_loo):
            candidate, n = fitter(x, y, s1, s2)
            count += n
            if candidate is not None:
                candidates.append(candidate)
    best = min(candidates, key=lambda model: model["loo_mse"])
    if preferred is not None and preferred["op"] == "PARTITION_2D":
        count += 1
        prior = fixed_partition(x, y, preferred)
        if prior is not None and prior["loo_mse"] <= best["loo_mse"] + 0.0015:
            best = prior
    return best, lower, count


def model_inputs(model):
    return [model[key] for key in ("s1", "s2") if key in model]


def cap_evidence(fit, probe, actual, method):
    predicted = predict(fit, probe)
    return {"count": len(actual), "mse": mse(predicted, actual), "method": method}


class ConceptInquiryCore(QualifiedInquiryCore):
    """Adds experimental representations and a shared raw/virtual candidate interface."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nodes = {}
        self.snapshots = {}
        self.hold = {}
        self.events = []
        self.next_id = 0
        self.evaluations = 0
        self.exposure = [0] * self.actions

    def experiment_action(self, rng):
        # Balanced randomized probe actions, chosen without target or environment metadata.
        least = min(self.exposure)
        eligible = [a for a, count in enumerate(self.exposure) if count == least]
        action = int(rng.choice(eligible))
        self.exposure[action] += 1
        return action

    def _allocate(self):
        self.next_id += 1
        return f"c{self.next_id:04d}"

    def checkpoint(self):
        result = super().checkpoint()
        state = {k: copy.deepcopy(getattr(self, k)) for k in
                 ("nodes", "snapshots", "hold", "events", "next_id", "evaluations", "exposure")}
        result["m1a_concepts"] = {"state": state, "sha256": digest(state)}
        return result

    @classmethod
    def restore(cls, checkpoint):
        packet = checkpoint["m1a_concepts"]
        if packet["sha256"] != digest(packet["state"]):
            raise ValueError("concept checkpoint digest mismatch")
        core = super().restore(checkpoint)
        for key, value in packet["state"].items():
            setattr(core, key, copy.deepcopy(value))
        core._assert_graph()
        return core

    def _node(self, key, model, *, inputs, evidence, context, kind):
        previous = self.nodes.get(key)
        if previous is not None:
            self.snapshots.setdefault(key, []).append(copy.deepcopy(previous))
        candidate = {
            "concept_id": self._allocate() if previous is None else previous["concept_id"],
            "revision_id": 1 if previous is None else previous["revision_id"] + 1,
            "status": LIVE, "epistemic_class": "PREDICTIVE_ONLY", "kind": kind,
            "provenance": "PROTOMIND_CORE_GENERATED", "context": context,
            "model": copy.deepcopy(model), "evidence": copy.deepcopy(evidence), "inputs": copy.deepcopy(inputs),
            "depends_on": [item for item in inputs if item["kind"] == "CONCEPT"], "reuse_log": [],
        }
        self.hold[key] = candidate
        return candidate

    def _dependencies_live(self, node):
        return all(self.nodes.get(ref["key"], {}).get("status") == LIVE
                   and self.nodes[ref["key"]]["revision_id"] == ref["revision_id"]
                   for ref in node["depends_on"])

    def _assert_graph(self):
        for key, node in self.nodes.items():
            if node["kind"] == "CONCEPT" and node["depends_on"]:
                raise ValueError("depth-two leaf concepts cannot depend on another concept")
            if node["status"] == LIVE and not self._dependencies_live(node):
                raise ValueError(f"invalid live dependency at {key}")

    def _publish(self, key):
        node = self.hold[key]
        if not self._dependencies_live(node):
            raise ValueError("cannot publish with contested or mismatched dependencies")
        old = self.nodes.get(key)
        if old is not None:
            self._contest_dependents(key, old["revision_id"])
        self.nodes[key] = self.hold.pop(key)
        self.events.append({"key": key, "concept_id": node["concept_id"], "revision_id": node["revision_id"],
                            "event": "PROMOTED" if old is None else "REVALIDATED_REVISION",
                            "depends_on": node["depends_on"], "context": node["context"], "evidence": node["evidence"]})
        self._assert_graph()

    def _contest_dependents(self, key, revision):
        for user, node in self.nodes.items():
            if node["status"] == LIVE and any(ref["key"] == key and ref["revision_id"] == revision
                                               for ref in node["depends_on"]):
                node["status"] = HOLD
                self.events.append({"event": "DEPENDENCY_HOLD", "key": user, "source": key,
                                    "source_revision": revision, "revision_id": node["revision_id"]})

    def raw_relations(self, train, validation):
        raw = {}
        for action, target in itertools.product(range(self.actions), range(self.width)):
            x, y = matrices(train, action, target)
            probe, actual = matrices(validation, action, target)
            prior = self.nodes.get(f"relation:{action}:{target}", {})
            preferred = None if prior.get("depends_on") else prior.get("model")
            model, lower, cost = fit_candidate(x, y, target, preferred=preferred)
            self.evaluations += cost
            evidence = cap_evidence(model, probe, actual, "LOCKED_RANDOM_PROBE_VALIDATION")
            evidence["lower_mse"] = mse(predict(lower, probe), actual)
            evidence["constant_mse"] = mse(np.full(len(actual), y.mean()), actual)
            evidence["fit_mse"] = model.get("train_mse", float(y.var()))
            evidence["fit_count"] = len(y)
            evidence["fit_data_hash"] = digest([x.tolist(), y.tolist()])
            evidence["validation_data_hash"] = digest([probe.tolist(), actual.tolist()])
            raw[(action, target)] = {"model": model, "evidence": evidence}
        return raw

    def promote_concepts(self, raw, context):
        for (action, target), fit in raw.items():
            model, evidence = fit["model"], fit["evidence"]
            if model["op"] not in TWO_D or evidence["mse"] >= min(0.04, 0.45 * evidence["lower_mse"]):
                continue
            key = f"concept:{action}:{target}"
            if self.nodes.get(key, {}).get("status") == LIVE:
                continue
            inputs = [{"kind": "OBSERVED_SENSOR", "index": i} for i in model_inputs(model)]
            node = self._node(key, model, inputs=inputs, evidence=evidence, context=context, kind="CONCEPT")
            node["source_claim"] = [action, target]
            self._publish(key)

    def monitor(self, rows, context):
        for key, node in list(self.nodes.items()):
            if node["status"] != LIVE:
                continue
            a, target = node["source_claim"]
            x, y = matrices(rows, a, target)
            result = self.forecast_node(node, x)
            error = mse(result, y)
            if error > max(0.06, 8 * node["evidence"]["mse"]):
                node["status"] = HOLD
                self.events.append({"event": "COUNTEREXAMPLE_HOLD", "key": key, "context": context,
                                    "revision_id": node["revision_id"], "monitor_mse": error, "n": len(y),
                                    "monitor_data_hash": digest([x.tolist(), y.tolist()])})
                self._contest_dependents(key, node["revision_id"])

    def withdraw_held(self, context):
        for key, node in self.nodes.items():
            if node["status"] == HOLD:
                node["status"] = "RETRACTED"
                self.events.append({"event": "RETRACTED", "key": key, "context": context,
                                    "revision_id": node["revision_id"]})

    def rollback(self, key, rows, context):
        """Require fresh predictive validation and publish a new revision of the snapshot."""
        old = self.snapshots[key][-1]
        if not self._dependencies_live(old):
            return False
        action, target = old["source_claim"]
        x, y = matrices(rows, action, target)
        error = mse(self.forecast_node(old, x), y)
        if error >= min(0.04, 2 * old["evidence"]["mse"] + 0.003):
            return False
        evidence = {"mse": error, "count": len(y), "method": "SNAPSHOT_REVALIDATION",
                    "validation_data_hash": digest([x.tolist(), y.tolist()])}
        node = self._node(key, old["model"], inputs=old["inputs"], evidence=evidence,
                          context=context, kind=old["kind"])
        node["source_claim"] = old["source_claim"]
        node["rollback_of"] = old["revision_id"]
        self._publish(key)
        return True

    def features(self, x, action, target, mode, rng):
        if mode in ("NO_REIFICATION", "NO_CONCEPT_REUSE"):
            return x, []
        values, refs = [], []
        for key, node in self.nodes.items():
            if node["kind"] != "CONCEPT" or node["status"] != LIVE or node["source_claim"] == [action, target]:
                continue
            if mode == "STALE_CONCEPT":
                history = self.snapshots.get(key, [])
                if not history:
                    continue
                node = history[0]
            column = predict(node["model"], x)
            if mode == "SHUFFLED_CONCEPT":
                column = rng.permutation(column)
            refs.append({"kind": "CONCEPT", "key": key, "concept_id": node["concept_id"],
                         "revision_id": node["revision_id"]})
            values.append(column)
        return (np.column_stack((x, *values)) if values else x), refs

    def _map_old_slots(self, previous, refs):
        if not previous.get("depends_on") or previous["model"]["op"] != "PARTITION_2D":
            return None
        slots = {ref["key"]: self.width + i for i, ref in enumerate(refs)}
        model = dict(previous["model"])
        for field, ref in zip(("s1", "s2"), previous["inputs"]):
            if ref["kind"] == "CONCEPT":
                if ref["key"] not in slots:
                    return None
                model[field] = slots[ref["key"]]
        return model

    def discover_upper(self, train, validation, raw, context, *, mode, seed):
        rng = np.random.default_rng(seed)
        found = {}
        for (action, target), fit in raw.items():
            x, y = matrices(train, action, target)
            probe, actual = matrices(validation, action, target)
            x_aug, refs = self.features(x, action, target, mode, rng)
            p_aug, _ = self.features(probe, action, target, mode, rng)
            model, evidence = fit["model"], copy.deepcopy(fit["evidence"])
            entry = {"model": model, "evidence": evidence, "refs": refs, "uses_concept": False}
            if refs:
                pairs = [(i, j) for i in range(self.width) if i != target
                         for j in range(self.width, x_aug.shape[1])]
                previous = self.nodes.get(f"relation:{action}:{target}", {})
                preferred = self._map_old_slots(previous, refs)
                candidate, _, evaluated = fit_candidate(x_aug, y, target, pairs=pairs, preferred=preferred)
                self.evaluations += evaluated
                used = [i for i in model_inputs(candidate) if i >= self.width]
                if used:
                    augmented = cap_evidence(candidate, p_aug, actual, "LOCKED_RANDOM_PROBE_VALIDATION")
                    augmented["raw_mse"] = evidence["mse"]
                    augmented["constant_mse"] = evidence["constant_mse"]
                    augmented["fit_data_hash"] = digest([x_aug.tolist(), y.tolist()])
                    augmented["validation_data_hash"] = digest([p_aug.tolist(), actual.tolist()])
                    if augmented["mse"] < min(0.04, 0.65 * evidence["mse"]):
                        entry.update(model=candidate, evidence=augmented, uses_concept=True)
            found[(action, target)] = entry
            if mode not in ("M1_FULL", "NO_REIFICATION", "NO_CONCEPT_REUSE"):
                continue
            key = f"relation:{action}:{target}"
            if self.nodes.get(key, {}).get("status") == LIVE:
                continue
            evidence = entry["evidence"]
            if evidence["mse"] < min(0.04, 0.55 * evidence["constant_mse"]):
                inputs = [{"kind": "OBSERVED_SENSOR", "index": i} if i < self.width else refs[i - self.width]
                          for i in model_inputs(entry["model"])]
                node = self._node(key, entry["model"], inputs=inputs, evidence=evidence,
                                  context=context, kind="RELATION")
                # Preserve the chosen slot indices. Unused virtual slots need no dependencies.
                node["source_claim"] = [action, target]
                self._publish(key)
        return found

    @staticmethod
    def select_goal_action(scores):
        return int(np.argmax(scores))

    def forecast_node(self, node, x, *, record=None, override=None, substitute=None):
        if not self._dependencies_live(node):
            raise ValueError("forecast requires live dependencies pinned by revision")
        slots = model_inputs(node["model"])
        out = x
        for slot, ref in zip(slots, node["inputs"]):
            if ref["kind"] != "CONCEPT":
                continue
            parent = self.nodes[ref["key"]]
            encoder = parent["model"] if substitute is None else substitute.get(ref["key"], parent["model"])
            column = predict(encoder, x)
            if override is not None:
                column = override(column)
            if slot >= out.shape[1]:
                out = np.pad(out, ((0, 0), (0, slot + 1 - out.shape[1])))
            out[:, slot] = column
            if record is not None:
                parent["reuse_log"].append({"via": node["concept_id"], "revision": node["revision_id"],
                                            "context": record, "rows": len(x)})
        return predict(node["model"], out)

    def live_relation(self, action, target):
        node = self.nodes.get(f"relation:{action}:{target}")
        return node if node is not None and node["status"] == LIVE and self._dependencies_live(node) else None
