"""Read-only reuse of the c2 target witnesses by the independent c1 evaluator."""
from itertools import product
import json
from pathlib import Path

import numpy as np
from wdg01a.common import check, digest
from wdg_c1.evaluator import Evaluator, KEY, ROOT


class RelationPanel(Evaluator):
    def __init__(self, seed, spec_config, remap, code_hash):
        import sys
        sys.path.insert(0, str(ROOT/"wdg_multicore/vendor/track_b_v1010_eval"))
        from tools.v1010_world import CrossAxisDynamicsSpec, CrossAxisDynamicsWorld
        self.track, self.seed, self.sha = "tb", seed, code_hash
        self.design = {"sensor_permutation": [1, 2, 3, 4, 5, 0],
                       "action_permutation": [2, 0, 4, 1, 3],
                       "tb_steps": spec_config["steps"], "tb_b_episodes": 0,
                       "qualification": {"tolerance": spec_config["goal_tolerance"]}}
        self.spec = CrossAxisDynamicsSpec(seed, "E2")
        self.cls = CrossAxisDynamicsWorld
        pool = json.loads(Path("/private/physics.json").read_bytes())
        check(pool["science_sha256"] == spec_config["physics_digest"]
              and seed in pool["summary"]["eligible"], "unsealed or ineligible world")
        row, = [e for e in pool["roots"] if e["root"] == seed]
        self.qualification = row
        self.private_tasks = []
        for kind, entry in row["goals"].items():
            if entry["status"] == "QUALIFIED":
                t = entry["task"]
                self.private_tasks.append({**t, "label": kind.lower(),
                                           "seed": t["reset"], "start_obs": t["start"],
                                           "invalid_actual_error": t.get("actual_wrong_error")})
        self.seal = digest([code_hash, spec_config, self.private_tasks, seed])
        self.domains = ["A", "native", "sensor", "action", "both"] if remap else ["A", "native"]
        self.scored, self.pre, self.public = set(), set(), {}
        self.oracle = {}
        for name in self.domains[1:]:
            sensors, actions = self.sensor_map(name), self.action_map(name)
            tasks = [{"start_obs": [t["start_obs"][i] for i in sensors],
                      "goal": t["goal"], "axis": sensors.index(t["axis"]), "horizon": t["horizon"]}
                     for t in self.private_tasks]
            cases = []
            for i in range(5):
                reset = seed+900+i
                s = self.tb_world(reset, "old").reset().tolist()
                seq = np.random.default_rng(reset+31).integers(5, size=3).tolist()
                cases.append({"start": [s[j] for j in sensors],
                              "sequence": [actions.index(x) for x in seq]})
            self.public[name] = {"tasks": tasks, "cases": cases}
        self.require_noop = True

    def data(self, domain):
        check(domain == "A", "only the registered source exposure is allowed")
        return super().data("A")

    def tb_score(self, name, p):
        from track_b_v101.ghost_benchmark import _rollout_all_sequences
        out = super().tb_score(name, p)
        if name not in self.oracle:
            board = {}
            for source, public in zip(self.private_tasks, self.public[name]["tasks"], strict=True):
                label = source["label"]
                null = label in ("null", "false_context")
                w = self.tb_world(source["seed"], "old", null)
                start = w.reset()
                check(np.array_equal(start, source["start"]), "stored physical witness start drift")
                sequences, observations = _rollout_all_sequences(w, start, public["horizon"])
                errors = np.abs(observations[:, source["axis"]].astype(float)-public["goal"])
                ix = {tuple(s): i for i,s in enumerate(sequences.tolist())}
                check(errors[ix[tuple(source["witness"])]] <= public.get("tolerance", .12)+1e-6,
                      "stored witness no longer solves the physical goal")
                actions = self.action_map(name)
                ids = [ix[tuple(actions[a] for a in seq)]
                       for seq in product(range(5), repeat=public["horizon"])]
                board[label] = errors[ids]
            self.oracle[name] = board
        for source, prediction in zip(self.private_tasks, p["plans"], strict=True):
            label = source["label"]
            errors = self.oracle[name][label]
            result = out["goals"][label]
            result["regret"] = max(0., result["error"]-float(errors.min()))
            ids = np.asarray(prediction["rank"])
            check(np.array_equal(np.sort(ids), np.arange(len(errors))), "invalid plan rank")
            result["rank1_oracle_tie"] = bool(errors[ids[0]] <= errors.min()+1e-7)
            result["mean_true_error_top5"] = float(np.mean(errors[ids[:5]]))
            action_error = errors.reshape(5,-1).min(axis=1)
            result["first_action_oracle_rank"] = int(1+np.count_nonzero(
                action_error < action_error[prediction["first"]]-1e-7))
        return out
