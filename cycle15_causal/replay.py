"""Replay only the twelve published development fixtures in disposable Core workers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from cycle15_followup_b import development
from .controls import ARMS
from .decompose import SOURCE, comparisons, decompose, load, workload, write

HERE = Path(__file__).resolve().parent
PINS = Path("evidence/c15_causal/CONTROL_PINS.json")


def replay():
    pin = load(PINS)
    if any(sha256(Path(name).read_bytes()).hexdigest() != expected for name, expected in pin["files"].items()):
        raise ValueError("control implementation or contract changed after pin")
    if pin["fixture_scope"] != "t2-scope-compose-dev-01 only":
        raise ValueError("unexpected fixture scope")
    frozen = SOURCE / "development"
    originals = load(frozen/"RESULTS.json")["worlds"]
    expected = {f"t2-scope-compose-dev-01/{group}/{i}" for group in development.FAMILIES for i in range(3)}
    if set(originals) != expected:
        raise ValueError("unexpected formative roster")
    cfg = development.SPEC["track2"]
    worker_cfg = {"penalty": development.PENALTY, **{key: cfg[key] for key in
                  ("replay_rows", "recent_old_rows", "validation_margin")}}
    workers = {"controls.py": HERE/"controls.py", "core.py": HERE.parent/"cycle15_followup_b/core.py",
               **{name: HERE.parent/"pm_autonomous"/name for name in ("c15_worker.py", "c15_lock_worker.py")}}
    records = {}
    checks = {"original_checkpoint_pairs_equal": 0, "compose_validations_matched": 0,
              "compose_frozen_deployments_equal": 0, "fixed_scope_payload_bytes_equal": 0}
    with TemporaryDirectory(prefix="pm-t2-causal-dev-") as scratch:
        stage = Path(scratch)
        package = stage/"pm_autonomous"
        package.mkdir()
        shutil.copyfile(workers["controls.py"], stage/"core.py")
        shutil.copyfile(workers["core.py"], stage/"historical_core.py")
        for name in ("c15_worker.py", "c15_lock_worker.py"):
            shutil.copyfile(workers[name], package/name)
        names = {"core.py", "historical_core.py", "pm_autonomous/c15_worker.py", "pm_autonomous/c15_lock_worker.py"}
        for world, record in originals.items():
            family, index = world.split("/")[1:]
            world_id, initial, public, queries = development.make_fixture(family, int(index))
            folder = frozen/world.replace("/", "_")
            if world != world_id or queries != load(folder/"queries.json"):
                raise ValueError("formative fixture drift")
            pre = development.common_two(initial, {"penalty": development.PENALTY,
                                                    "edge_penalty": cfg["graph_edge_penalty"]})

            def event(row):
                _, x, y = row
                return abs(development.dot(pre["weights"][0], [1, x[0], x[3]])-y[0]) > cfg["event_threshold"]

            public["archive"] = [row for row in public["archive"] if event(row)]
            public["events"] = [public["current"][0][0]] if event(public["current"][0]) else []
            coin = random.Random(sha256(f"t2-causal-placebo-dev-01/{world}".encode()).digest())
            packet = {"pre": pre, "public": public, "cfg": worker_cfg, "scope_error": cfg["event_threshold"],
                      "event": bool(public["events"]), "fixed_upper": bool(coin.getrandbits(1))}
            arms = {}
            for arm in ARMS:
                result, cpu = development.one_worker(stage, packet | {"arm": arm})
                trace = result["trace"]
                if arm in record["arms"]:
                    stored = load(folder/f"{arm}.json")
                    assert (result["pre"], result["post"]) == (stored["pre"], stored["post"])
                    assert trace == record["arms"][arm]["trace"]
                    checks["original_checkpoint_pairs_equal"] += 1
                arms[arm] = decompose(arm, result["pre"], result["post"], trace, queries, cpu | {
                    "mechanism_cpu_seconds": result["worker_mechanism_cpu_seconds"]}) | {"trace": trace,
                    "checkpoint": {phase: result[phase] for phase in ("pre", "post")}}
            compose, placebo, frozen_arm = (arms[arm] for arm in ("compose", "compute_placebo", "frozen"))
            assert compose["trace"]["validation_ids"] == placebo["trace"]["validation_ids"]
            assert workload("compose", compose["trace"]) == workload("compute_placebo", placebo["trace"])
            assert compose["trace"]["fit_ids"] == placebo["trace"]["fit_ids"]
            checks["compose_validations_matched"] += 1
            checks["compose_frozen_deployments_equal"] += compose["checkpoint"]["post"] == frozen_arm["checkpoint"]["post"]
            checks["fixed_scope_payload_bytes_equal"] += (
                arms["fixed_capacity"]["resource"]["post_packed_model_bytes"] == arms["scope"]["resource"]["post_packed_model_bytes"])
            records[world] = {"family": family, "fixed_upper": packet["fixed_upper"], "arms": arms}
        if {p.relative_to(stage).as_posix() for p in stage.rglob("*.py")} != names:
            raise ValueError("unexpected staged file")
    return {"scope": "FORMATIVE_CONTROL_DEBUG_ONLY", "checks": checks, "worlds": records,
            "pairs": comparisons(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write(parser.parse_args().output, replay())
