"""External forced-access representation diagnostic, outside the policy arms."""
import json
from pathlib import Path
import sys
import time

from world_discovery_b.core import Cells, MASKS, mix
from world_discovery_b.record import Journal, digest
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .world import CONDITIONS, World


def collect(output):
    manifest = json.loads((output / "manifest.json").read_bytes())
    completion = json.loads((output / "collection.json").read_bytes())
    if completion["manifest_sha"] != digest(manifest):
        raise ValueError("main collection is unsealed")
    path = output / "oracle_forced_diagnostic.jsonl"
    path.touch(exist_ok=False)
    start = time.process_time()
    log = Journal(path)
    contract = manifest["contract"]
    per_case = contract["forced_draws_per_context_action"]
    for ident in contract["worlds"]["parity"]:
        world = World.generate("parity", ident)
        for arm, points, each in (("ORACLE_FULL", CONDITIONS, per_case),
                                  ("ORACLE_PARTIAL", CONDITIONS[:3], per_case*4//3)):
            learner = Cells()
            plan = log.append("external_plan", {"origin": "EVALUATOR_FORCED_DIRECT_CONTEXT",
                              "ident": ident, "policy": arm, "conditions": points,
                              "count_per_context_action": each, "source": "diagnostic-only"})
            raw = []
            for context in points:
                for action in range(4):
                    rng = stream(ident, f"di3-oracle-training/{context}/{action}")
                    for _ in range(each):
                        bit = world.outcome(context, action, rng)
                        learner.observe(context, action, bit)
                        raw.append([context, action, bit])
            log.append("external_training", {"plan": plan, "records": raw})
            contexts = world.score_grid()
            pairs = [learner.member_predictions(context) for context in contexts]
            weights = learner.weights()
            normal = [mix(matrix, weights) for matrix in pairs]
            index = MASKS.index((0, 1))
            pair_only = [[row[index] for row in matrix] for matrix in pairs]
            log.append("external_prediction_lock", {"plan": plan, "contexts": contexts,
                                                   "ensemble": normal, "pair_only": pair_only})
    write_new(output / "oracle_diagnostic_receipt.json", {
        "tip": log.previous, "origin": "EVALUATOR_FORCED_DIRECT_CONTEXT", "cpu_seconds":time.process_time()-start,
        "no_core_routing_credit":True,
    })


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m inquiry_003.diagnostic COLLECTED_DEVELOPMENT_DIRECTORY")
    collect(Path(sys.argv[1]).resolve())
