"""Seedless Research 006 preparation CLI. Only built-in deterministic fixtures."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from math import exp, isfinite, sqrt
from pathlib import Path

POOL = ("o_last", "zero", "BL1", "K1", "K2", "Mix")
AUC = (0.10, 0.20, 0.20, 0.30, 0.20)
METHODS = 25
ALPHA = 0.05 / METHODS


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def budget(environments):
    lanes = environments * 3 * 16
    probe = lanes * 128
    model_views = 8 * 5 * probe
    return {
        "evaluation_environments": environments,
        "frozen_models_per_family": 8,
        "training_or_optimizer_steps": 0,
        "new_seed_access_in_preparation": 0,
        "model_environment_pairs": environments * 8,
        "support_facts": lanes * 24,
        "query_prefix_facts": probe * 4,
        "update_final_facts": lanes * 32,
        "decision_final_facts": lanes * 32,
        "test_final_facts": lanes * 64,
        "all_factual_transitions": lanes * 24 + probe * 5,
        "query_initializations": probe,
        "support_initializations": lanes,
        "model_t_final_probe_views": model_views,
        "level_pool_scalar_views": model_views * len(POOL),
        "internal_candidate_effect_node_values": model_views * 3 * 32,
        "per_model_environment_adapt_calls": 3 * 5,
        "all_batched_model_adapt_calls": 3 * 5 * environments * 8,
        "test_exact_level_action_nodes": lanes * 64 * 32,
        "shared_counterfactual_branch_ceiling_if_E1_separately_approved": probe,
    }


def power():
    from scipy.stats import nct, t

    rows = []
    for n in (16, 120, 240, 480):
        min_per_family = n // 2
        df = min_per_family - 1
        q = t.isf(ALPHA, df)
        for d in (.20, .25, .30, .40, .50):
            marginal = float(nct.sf(q, df, sqrt(n) * d))
            rows.append({"environments": n, "conservative_df": df, "standardized_gap": d,
                         "marginal": marginal, "joint_union_lower_bound": max(0, 1 - METHODS * (1 - marginal))})
    return {"comparisons": METHODS, "alpha_one_sided": ALPHA, "rows": rows}


@dataclass(frozen=True)
class View:
    levels: tuple
    effect_grid_commitment: str


def validate_public(payload):
    if set(payload) != {"levels", "effect_grid_commitment"}:
        raise ValueError("prediction allow-list")
    raw = payload["levels"]
    commitment = payload["effect_grid_commitment"]
    if len(raw) != 6 or any(type(x) not in (int, float) or not isfinite(x) for x in raw):
        raise ValueError("invalid pre-action levels")
    if type(commitment) is not str or len(commitment) != 64 or any(c not in "0123456789abcdef" for c in commitment):
        raise ValueError("invalid action-grid commitment")
    return View(tuple(raw), commitment)


class Selector:
    def __init__(self, threshold, beta):
        self.threshold = threshold
        self.prior = beta
        self.loss_sum = [[0.0] * len(POOL) for _ in range(2)]
        self.count = [0, 0]

    def bin(self, view):
        values = view.levels[3:]
        return int(max(values) - min(values) > self.threshold)

    def forecast(self, view):
        g = self.bin(view)
        losses = self.loss_sum[g]
        weights = [max(p, 1e-6) * exp(-2 * (ell - min(losses))) for p, ell in zip(self.prior[g], losses)]
        weights = [w / sum(weights) for w in weights]
        choice = max(range(3, len(POOL)), key=weights.__getitem__)
        n = self.count[g]
        # In this fixture each event owns a distinct initial episode.
        accept = n >= 64 and (losses[2] - losses[choice]) / n >= 0.0025 and losses[choice] / n <= 0.01
        return {"weights": weights, "internal": POOL[choice], "B": sum(w * b for w, b in zip(weights, view.levels)),
                "adopt": accept, "update_events": n}

    def update(self, views, y):
        for g in range(2):
            model_t_rows = [(v, AUC[i % len(AUC)]) for i, v in enumerate(views) if self.bin(v) == g]
            if not model_t_rows:
                continue
            mass = sum(weight for _, weight in model_t_rows)
            for j in range(len(POOL)):
                self.loss_sum[g][j] += sum(weight * min((y - v.levels[j]) ** 2, 1)
                                           for v, weight in model_t_rows) / mass
            self.count[g] += 1

    def state(self):
        return digest({"count": self.count, "loss_sum": self.loss_sum})


class FixtureClock:
    """One process and logical time, for a protocol test with constant facts."""

    def __init__(self, selector):
        self.selector = selector
        self.pending = None
        self.rounds = 0
        self.events = []
        self.head = "0" * 64
        self.stage = "UPDATE"

    def add(self, kind, payload):
        item = {"sequence": len(self.events) + 1, "prev": self.head, "kind": kind,
                "payload": json.loads(canonical(payload))}
        self.head = digest(item)
        self.events.append({**item, "sha256": self.head})

    def advance(self, stage):
        if self.pending or (self.stage, stage) not in (("UPDATE", "DECISION"), ("DECISION", "TEST")):
            raise ValueError("invalid stage transition")
        self.stage = stage
        self.add("stage_lock", {"stage": stage, "state": self.selector.state()})

    def commit(self, payloads):
        if self.pending or len(payloads) != 8 * len(AUC):
            raise ValueError("one complete pre-action batch per round")
        views = tuple(validate_public(p) for p in payloads)
        state = self.selector.state()
        self.add("commit", {"stage": self.stage, "round": self.rounds, "state": state,
                            "predictions": [(p, self.selector.forecast(v)) for p, v in zip(payloads, views)]})
        self.pending = (self.head, state, views)
        return self.head

    def release(self, receipt, a, y):
        if not self.pending or receipt != self.pending[0] or self.selector.state() != self.pending[1]:
            raise ValueError("missing or stale pre-action commitment")
        if any(type(x) not in (int, float) or not isfinite(x) for x in (a, y)):
            raise ValueError("invalid fixture action or fact")
        self.add("fact", {"action": a, "y": y, "receipt": receipt})
        if self.stage == "UPDATE":
            self.selector.update(self.pending[2], y)
        self.add("decision_state", {"state": self.selector.state()})
        self.pending = None
        self.rounds += 1


def self_test():
    if not __debug__:
        raise RuntimeError("run the fixture checks with Python assertions enabled")
    selector = Selector(.5, [[1 / 6] * 6] * 2)
    clock = FixtureClock(selector)
    p = {"levels": [0.6, 0.0, 0.55, 0.29, 0.25, 0.31], "effect_grid_commitment": digest([.1, .2])}
    views = [p] * 40

    def rejects(action):
        try:
            action()
        except ValueError:
            return
        raise AssertionError("expected rejection")

    rejects(lambda: clock.release("0" * 64, .1, .25))
    rejects(lambda: clock.commit([{**p, "evaluator_target": 12}] * 40))
    rejects(lambda: clock.commit([{**p, "env_id": "forbidden"}] * 40))
    rejects(lambda: clock.commit([{**p, "current_action": .1}] * 40))
    rejects(lambda: clock.commit([{**p, "future_y": .25}] * 40))
    rejects(lambda: clock.commit(views[:-1]))
    for i in range(64):
        assert not selector.forecast(validate_public(p))["adopt"]
        receipt = clock.commit(views)
        rejects(lambda: clock.commit(views))
        rejects(lambda: clock.release("f" * 64, .1, .25))
        clock.release(receipt, .1, .25)
    assert selector.count == [64, 0]
    assert selector.forecast(validate_public(p))["adopt"]
    assert selector.forecast(validate_public(p))["internal"] == "K2"
    stable = selector.state()
    clock.advance("DECISION")
    clock.release(clock.commit(views), .1, 0.99)
    clock.advance("TEST")
    clock.release(clock.commit(views), .1, 0.01)
    rejects(lambda: clock.release(receipt, .1, .25))
    assert selector.state() == stable
    for i, row in enumerate(clock.events):
        assert row["prev"] == ("0" * 64 if i == 0 else clock.events[i - 1]["sha256"])
        assert digest({k: v for k, v in row.items() if k != "sha256"}) == row["sha256"]
    near = validate_public({**p, "levels": [.6, 0., .55, .249, .25, .251]})
    all_invalid = validate_public({**p, "levels": [.6, 0., .25, .6, .61, .62]})
    local = validate_public({**p, "levels": [.6, 0., .55, -.6, .25, .85]})
    mock = lambda: Selector(.5, [[1 / 6] * 6] * 2)
    near_state, local_state = mock(), mock()
    for _ in range(64):
        near_state.update([near] * 40, .25)
        local_state.update([all_invalid] * 40, .25)
        local_state.update([local] * 40, .25)
    witnesses = {
        "one_useful": selector.forecast(validate_public(p))["adopt"],
        "near_equal_useful": near_state.forecast(near)["adopt"],
        "all_inadequate_low_disagreement": not local_state.forecast(all_invalid)["adopt"],
        "locally_useful": local_state.forecast(local)["adopt"] and not local_state.forecast(all_invalid)["adopt"],
        "insufficient_evidence": not mock().forecast(local)["adopt"],
    }
    assert all(witnesses.values())
    return {"mode": "DETERMINISTIC_FIXTURE_ONLY", "rounds": clock.rounds, "events": len(clock.events),
            "logical_chain": clock.head, "update_counts": selector.count, "verified": True,
            "abstention_logic_witnesses": witnesses,
            "seed_access": 0, "optimizer_steps": 0, "independent_evaluation_executed": False}


def verify(path):
    manifest = json.loads(path.read_bytes())
    entries = manifest["files"]
    directory = path.resolve().parent
    actual = {p.name for p in directory.iterdir() if p.is_file() and p.resolve() != path.resolve()}
    if actual != set(entries):
        raise ValueError("package member set differs from manifest")
    for name, meta in entries.items():
        member = directory / name
        if member.is_symlink() or member.stat().st_size != meta["bytes"]:
            raise ValueError(name)
        with member.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(name)
    return {"verified": len(entries)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for command in ("self-test", "budget", "power"):
        sub.add_parser(command)
    sub.add_parser("verify").add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        result = verify(args.manifest)
    elif args.mode == "budget":
        result = {"SR_IND_1": budget(480), "E1_reference_shape": budget(16)}
    elif args.mode == "power":
        result = power()
    else:
        result = self_test()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
