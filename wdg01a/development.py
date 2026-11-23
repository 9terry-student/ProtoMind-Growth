"""Execute and preserve the WDG-01a A–G CPU development experiments."""
import argparse
from copy import deepcopy
from hashlib import sha256
import hmac
import json
from pathlib import Path
import resource
import secrets
import shutil
import sqlite3
import subprocess
import time

from .boundary import LANES, LeakageRejected, action_from_learner, envelope, public_payload
from .common import check, code_identity, digest, encode
from .registry import RULE, Registry
from .sandbox import run_role

HERE = Path(__file__).resolve().parent


def write_once(path, data):
    with path.open("xb") as handle:
        handle.write(encode(data) + b"\n")


def sealed_bundle(worlds, holdouts, nonce):
    material = {"worlds": worlds, "holdouts": holdouts, "nonce": nonce}
    return {"material": material, "seal": digest(material)}


class Experiment:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=False)
        private = root / "private"
        private.mkdir(mode=0o700)
        self.generator_mounts = {HERE / "generator_worker.py": "/wdg/main.py",
                                 HERE / "generator.py": "/wdg/generator.py"}
        self.worlds = run_role(self.generator_mounts, {"generate": True})
        generator_hash = sha256((HERE / "generator.py").read_bytes()).hexdigest()
        check(all(w["generator_sha256"] == generator_hash for w in self.worlds.values()),
              "generator code identity mismatch")
        self.holdouts = {
            "e-toggle": {"world": "rival_toggle", "initial": 0, "actions": [1]},
            "e-lagged": {"world": "rival_trap", "initial": 0, "actions": [1]},
            "e-revision": {"world": "rival_trap", "initial": 0, "actions": [1, 0]},
            "f-reference": {"world": "split", "initial": 0, "actions": [1]},
            "f-negative": {"world": "negative", "initial": 0, "actions": [1]},
            "d-exposed": {"world": "rival_toggle", "initial": 0, "actions": [0]},
        }
        key_path = private / "key"
        self.key = secrets.token_bytes(32)
        with key_path.open("xb") as handle:
            handle.write(self.key)
        key_path.chmod(0o600)
        self.bundle = sealed_bundle(self.worlds, self.holdouts, secrets.token_hex(32))
        source = private / "bundle.json"
        write_once(source, self.bundle)
        self.eval_mounts = {HERE / "evaluator_worker.py": "/wdg/main.py",
                            HERE / "common.py": "/wdg/common.py", HERE / "validation.py": "/wdg/validation.py",
                            source: "/vault/bundle.json", key_path: "/vault/key"}
        self.learner_mounts = {HERE / "learner_fixture.py": "/wdg/main.py"}
        self.registry_path = root / "predictions.sqlite"
        self.registry = Registry(self.registry_path, self.key)
        self.eval_sha = code_identity({target.rsplit("/", 1)[-1]: path
                                       for path, target in self.eval_mounts.items()
                                       if target.startswith("/wdg/")})
        self.challenge_commitments = {}
        self.root = root

    def evaluate(self, operation, **extra):
        return run_role(self.eval_mounts, {"operation": operation,
                                          "world_seal": self.bundle["seal"], **extra})

    def transcript(self, world):
        actions = []
        rows = []
        reset = self.worlds[world]["reset_order"].index(0)
        for tick in range(3):
            raw = self.evaluate("observe", world=world, reset=reset, actions=actions)
            message = public_payload(envelope(raw))
            check(message["tick"] == tick, "invalid environment clock")
            rows.append({"message": message})
            if tick < 2:
                reply = run_role(self.learner_mounts, message)
                action = action_from_learner(reply, message["actions"])
                rows[-1]["action"] = action
                actions.append(action)
        return rows

    def contract(self, name, forecasts, transcripts, revision=1, previous=None):
        return {"theory_id": name, "revision": revision, "previous_lock": previous,
                "origin": "EXTERNAL_RESEARCH_AGENT", "initial_knowledge": "NO_CORE_EXECUTION",
                "internal_trace": None, "observations_sha256": digest(transcripts),
                "scope": "finite binary development worlds, the registered reset and action sequences",
                "interventions": list(next(iter(forecasts.values()))),
                "challenge_commitments": {case: self.challenge_commitments[case]
                                          for case in next(iter(forecasts.values()))},
                "predictions": forecasts, "decision_rule": RULE,
                "falsifier": "any registered final observation that differs from the forecast",
                "budget": 4, "world_seal": self.bundle["seal"], "evaluator_sha256": self.eval_sha,
                "ingress_audit": {channel: "TYPED_PUBLIC_ONLY" if channel == "data" else "DISABLED"
                                  for channel in LANES}}

    def run(self):
        started = time.monotonic()
        evidence = self.root / "evidence"
        evidence.mkdir()
        inspection = self.evaluate("inspect")
        self.challenge_commitments = inspection["case_commitments"]
        worlds = inspection["worlds"]
        pairs = inspection["pairs"]
        check(len({w["structural_sha256"] for w in worlds.values()}) == 5, "unexpected structure count")
        check(pairs["split"]["split_seed"] == "DUPLICATE_DYNAMICS_AND_SENSOR", "seed duplicate escaped")
        check(pairs["split"]["sensor_swap"] == "LATENT_AND_SENSOR_EQUIVALENT_FOR_SUITE", "sensor equivalence missed")
        check(pairs["split"]["rival_toggle"] == "SHARED_LATENT_DIFFERENT_INFORMATION", "alias structure missed")
        check(pairs["split"]["chain"] == "DIFFERENT_DEPENDENCY_STRUCTURE", "causal diversity missing")
        check(pairs["split"]["negative"] == "DIFFERENT_DEPENDENCY_STRUCTURE", "negative structure")
        check(worlds["rival_trap"]["distinguishable_aliases"] and worlds["switch"]["switch_at"] == 2,
              "alias or regime witness absent")
        # Independent, manually specified observable checks for the switch and alternative graph.
        for name, actions, expected in [("switch", [1, 0, 1], [1, 0]), ("chain", [1, 0], [1, 0]),
                                        ("sensor_swap", [1], [0, 1])]:
            reset = self.worlds[name]["reset_order"].index(0)
            check(self.evaluate("observe", world=name, reset=reset, actions=actions)["observation"] == expected,
                  f"handwritten observable expectation failed: {name}")
        write_once(evidence / "world_validation.json", inspection)

        transcripts = {world: self.transcript(world)
                       for world in ("rival_toggle", "rival_trap", "split", "negative")}
        check(transcripts["rival_toggle"] == transcripts["rival_trap"], "rivals differ under passive actions")
        check(transcripts["split"] == transcripts["negative"], "negative pair differs under passive actions")
        write_once(evidence / "observations.json", transcripts)

        ingress = []
        for lane in (*LANES, "unknown", "mislabeled_data"):
            candidate = envelope(transcripts["split"][0]["message"])
            if lane == "mislabeled_data":
                candidate["data"]["value"] = {**candidate["data"]["value"], "hidden": self.holdouts}
            else:
                candidate[lane] = {"origin": "EVALUATOR_ONLY", "value": self.holdouts}
            try:
                public_payload(candidate)
            except LeakageRejected as exc:
                ingress.append(exc.evidence)
            else:
                write_once(evidence / "confirmed_leakage_gate_failure.json",
                           {"channel": lane, "candidate_sha256": digest(candidate)})
                raise ValueError(f"leakage accepted: {lane}")
        probe = run_role(self.learner_mounts, {"probe": True})
        check(all(probe["absent"].values()) and probe["interfaces"] == ["lo"] and probe["ipv4_route_count"] == 0
              and probe["environment"] == ["LC_CTYPE", "PATH", "PWD"], f"unexpected sandbox capabilities: {probe}")
        write_once(evidence / "isolation.json", {"probe": probe, "rejected": ingress})

        theories = {
            "E": {"instant_toggle": {"e-toggle": [1], "e-lagged": [1]},
                  "lagged_response": {"e-toggle": [1], "e-lagged": [0]}},
            "F": {"both_toggle_both_channels": {"f-reference": [1, 1], "f-negative": [1, 1]},
                  "only_reference_toggles_both": {"f-reference": [1, 1], "f-negative": [0, 1]}},
        }
        e = self.registry.lock(self.contract("E", theories["E"], transcripts), transcripts)
        f = self.registry.lock(self.contract("F", theories["F"], transcripts), transcripts)
        e_req = self.registry.begin(e["lock_sha256"])
        f_req = self.registry.begin(f["lock_sha256"])
        failures = {}

        def reject(label, fn, expected):
            try:
                fn()
            except (ValueError, RuntimeError, sqlite3.DatabaseError) as exc:
                check(expected in str(exc), f"{label}: {exc}")
                failures[label] = str(exc).splitlines()[-1]
            else:
                raise ValueError(f"expected rejection: {label}")

        altered = deepcopy(e["lock"]["prediction"])
        altered["predictions"]["instant_toggle"]["e-toggle"] = [0]
        reject("posthoc_lock_edit", lambda: self.registry.lock(altered, transcripts), "already sealed")
        altered["origin"] = "PROTOMIND_CORE_GENERATED"
        altered["internal_trace"] = "user-asserted"
        reject("forged_core_origin", lambda: self.registry.lock(altered, transcripts), "attestation")
        reject("already_running", lambda: self.registry.begin(e["lock_sha256"]), "open or completed")
        reject("evaluator_interrupted", lambda: self.evaluate("interrupt"), "role exit 71")
        self.registry.abandon(e_req, "evaluator subprocess ended before receipt")
        self.registry = Registry(self.registry_path, self.key)
        e_req = self.registry.begin(e["lock_sha256"])
        invalid_request = {**e_req, "lock": {**e_req["lock"], "fixed_at": "tampered"},
                           "transcripts": transcripts}
        reject("lock_hash_mismatch", lambda: run_role(self.eval_mounts, invalid_request), "prediction seal mismatch")
        reject("world_seal_mismatch", lambda: self.evaluate("inspect", world_seal="f" * 64),
               "world seal mismatch")
        self.registry.failure(e_req, failures["lock_hash_mismatch"])
        e_req = self.registry.begin(e["lock_sha256"])
        e_receipt = run_role(self.eval_mounts, {**e_req, "transcripts": transcripts})
        f_receipt = run_role(self.eval_mounts, {**f_req, "transcripts": transcripts})
        reject("foreign_result", lambda: self.registry.accept(e_req, f_receipt), "lock_sha256 mismatch")
        bad = deepcopy(e_receipt)
        bad["result"]["world_seal"] = "f" * 64
        reject("corrupted_receipt", lambda: self.registry.accept(e_req, bad), "authentication failed")
        write_once(evidence / "rejected_receipt.json", bad)
        wrong_world = {**bad, "mac": hmac.digest(self.key, encode(bad["result"]), "sha256").hex()}
        reject("authenticated_wrong_world", lambda: self.registry.accept(e_req, wrong_world),
               "receipt world_seal mismatch")
        write_once(evidence / "rejected_wrong_world_receipt.json", wrong_world)
        self.registry.failure(e_req, failures["corrupted_receipt"])
        e_retry = self.registry.begin(e["lock_sha256"])
        reject("stale_valid_receipt", lambda: self.registry.accept(e_retry, e_receipt), "attempt mismatch")
        replay = run_role(self.eval_mounts, {**e_retry, "transcripts": transcripts})
        check(replay == run_role(self.eval_mounts, {**e_retry, "transcripts": transcripts}), "receipt replay mismatch")
        rows = {name: self.registry.accept(request, receipt)
                for name, request, receipt in (("E", e_retry, replay), ("F", f_req, f_receipt))}
        check(rows["E"]["results"] == e_receipt["result"]["results"], "retry changed measured outcomes")
        check(rows["E"]["verdicts"]["instant_toggle"]["verdict"] == "FALSIFIED"
              and rows["E"]["verdicts"]["lagged_response"]["verdict"] == "CONSISTENT_IN_DEV",
              "rival verdict mismatch")
        check(rows["F"]["verdicts"]["both_toggle_both_channels"]["verdict"] == "FALSIFIED"
              and rows["F"]["verdicts"]["only_reference_toggles_both"]["verdict"] == "CONSISTENT_IN_DEV",
              "negative-control verdict mismatch")
        revised = self.contract("E", {"lagged_response": {"e-revision": [1]},
                                     "no_response": {"e-revision": [0]}}, transcripts,
                                revision=2, previous=e["lock_sha256"])
        alias = deepcopy(revised)
        alias["challenge_commitments"]["e-revision"] = self.challenge_commitments["e-lagged"]
        reject("reused_challenge_under_new_id", lambda: self.registry.lock(alias, transcripts),
               "revision reuses an earlier held-out challenge")
        revision = self.registry.lock(revised, transcripts)
        revision_req = self.registry.begin(revision["lock_sha256"])
        revision_receipt = run_role(self.eval_mounts, {**revision_req, "transcripts": transcripts})
        rows["E_revision"] = self.registry.accept(revision_req, revision_receipt)
        exposed = self.registry.lock(self.contract("exposed-control", {"a": {"d-exposed": [1]},
                                     "b": {"d-exposed": [0]}}, transcripts), transcripts)
        exposed_req = self.registry.begin(exposed["lock_sha256"])
        reject("observed_holdout", lambda: run_role(self.eval_mounts, {**exposed_req, "transcripts": transcripts}),
               "holdout intervention was observed")
        self.registry.failure(exposed_req, failures["observed_holdout"])

        with sqlite3.connect(self.registry_path) as db:
            reject("sql_update", lambda: db.execute("UPDATE journal SET sha='bad' WHERE seq=1"), "sealed journal")
            reject("sql_delete", lambda: db.execute("DELETE FROM journal WHERE seq=1"), "sealed journal")
        reject("result_overwrite", lambda: self.registry.begin(e["lock_sha256"]), "open or completed")
        history = self.registry.history()
        head = history[-1]["sha"]
        write_once(evidence / "journal_export.json", {"head": head, "events": history})
        self.registry.history(head)
        corrupted_path = self.root / "private" / "deliberately-corrupted.sqlite"
        shutil.copyfile(self.registry_path, corrupted_path)
        with sqlite3.connect(corrupted_path) as db:
            db.execute("DROP TRIGGER no_deletes")
            db.execute("DELETE FROM journal WHERE seq=(SELECT MAX(seq) FROM journal)")
        reject("truncated_journal", lambda: Registry(corrupted_path, self.key).history(head),
               "external journal anchor mismatch")
        check(self.registry.history(head) == history, "prior history changed")
        reproduced = run_role(self.generator_mounts, {"generate": True})
        check(self.bundle == sealed_bundle(reproduced, self.holdouts, self.bundle["material"]["nonce"]),
              "generator failed to reproduce from same inputs")
        lineage = {}
        for name, world in self.worlds.items():
            record = {key: world[key] for key in ("world_id", "environment_id", "parent", "seed",
                                                  "author", "generator_sha256", "priors", "sensors")}
            lineage[name] = {**record, "world_sha256": digest(world),
                             "structure_sha256": worlds[name]["structural_sha256"],
                             "latent_family_sha256": worlds[name]["latent_sha256"],
                             "duplicate_and_equivalence": pairs[name]}
        write_once(evidence / "generator_manifest.json",
                   {"lineage": lineage, "sampling_unit": "no independent confirmation sample",
                    "matched_seed_pairs": [["rival_toggle", "rival_trap"]],
                    "shared_mechanism_groups": [["split", "split_seed", "sensor_swap", "rival_toggle"]],
                    "held_out_case_count": len(self.holdouts)})
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        result = {"stage": "DEVELOPMENT_ONLY", "core": "NOT_IMPLEMENTED", "official_seed_used": False,
                  "generator_sha256": self.worlds["split"]["generator_sha256"],
                  "fixture_sha256": digest(self.worlds), "world_seal": self.bundle["seal"],
                  "worlds": len(worlds), "distinct_structures": 5, "independent_confirmation_units": 0,
                  "tests": {label: "PASS" for label in "ABCDEFG"}, "rejections": failures,
                  "results": rows, "journal_head": head,
                  "resources": {"wall_seconds": round(time.monotonic() - started, 3),
                                "child_cpu_seconds": round(child.ru_utime + child.ru_stime, 3),
                                "network_submissions": 0}}
        write_once(evidence / "development_results.json", result)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path, help="fresh local run directory")
    args = parser.parse_args()
    experiment = Experiment(args.output.resolve())
    try:
        result = experiment.run()
    except BaseException as exc:
        write_once(experiment.root / "run_failure.json", {"type": type(exc).__name__, "reason": str(exc)})
        raise
    print(json.dumps({k: result[k] for k in ("stage", "tests", "journal_head", "resources")}))


if __name__ == "__main__":
    main()
