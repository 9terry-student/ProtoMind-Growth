"""DEV002 whole-bus ablation starting from the actual stored pre-update checkpoint."""
import concurrent.futures
import copy
import gzip
import io
import json
import time

from run_v28 import (CONFIG, CONTRACT, K1, SRC, STUDY, V27_SRC, LEGACY_SRC, array_digest, check_dev, data_for,
                     target_score, torch, update)
from infra_v26 import atomic_write_json, sha256_file


def run_one(root, out, prov):
    check_dev(K1, root)
    torch.set_num_threads(1)
    tag = f"{K1}__CRG__{root}"
    original = STUDY / "runs" / "crgMain001"
    source = original / f"{tag}.json"
    row = json.loads(source.read_text(encoding="utf-8"))
    if row.get("error"):
        raise RuntimeError(row["error"])
    birth = row["candidate"]
    result = {"root": root, "family": K1, "arm": "AllParentInputsBlockedTraining", "eligible": bool(birth),
              "source_job_sha256": sha256_file(source), "provenance": prov}
    if birth:
        location = original / "checkpoints" / birth["checkpoint"]["file"]
        if sha256_file(location) != birth["checkpoint"]["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        with gzip.open(location, "rb") as stream:
            checkpoint = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=False)
        model = checkpoint["model"]
        torch.random.set_rng_state(checkpoint["torch_cpu_rng"])
        if array_digest(model) != checkpoint["digest"] or checkpoint["digest"] != birth["checkpoint"]["state"]:
            raise ValueError("Checkpoint state mismatch")
        key, parent = tuple(birth["key"]), tuple(birth["parent"])
        block = birth["block"]
        train, valid, native, _, _, _ = data_for(K1, root, block + 8)
        original_curve = row["edge_trials"]["Normal"]["curve"]
        curves = {}
        for arm in ("Normal", "AllParentInputsBlockedTraining"):
            learner = copy.deepcopy(model)
            learner.install_edge(key, parent, "Normal" if arm == "Normal" else "EdgeBlocked")
            if arm != "Normal":
                learner.revision_at(key).edge.mode = "block_all"
            scores = {"0": target_score(learner, key, native)}
            cpu = 0.0
            for offset in range(8):
                started = time.process_time()
                update(learner, train[block + offset], valid[block + offset])
                cpu += time.process_time() - started
                scores[str(offset + 1)] = target_score(learner, key, native)
            if arm == "Normal" and any(scores[k] != original_curve[k] for k in scores):
                raise RuntimeError("Normal trajectory does not replay the archived scores")
            curves[arm] = {"curve": scores, "training_cpu_seconds": cpu,
                           "events": learner.event_log[len(model.event_log):]}
        result.update({"birth": birth, "curves": curves})
    atomic_write_json(out / f"{K1}__allbus__{root}.json", result)
    return root


def main():
    out = STUDY / "runs" / "crgAllBus002"
    out.mkdir(parents=True, exist_ok=False)
    paths = sorted([*SRC.glob("*.py"), *V27_SRC.glob("*.py"), *LEGACY_SRC.glob("*.py"),
                    CONTRACT, STUDY / "OMEGA_V28_CRG_FOLLOWUP_CONTRACT.json"])
    prov = {"run_id": out.name, "input_sha256": {p.relative_to(STUDY.parents[1]).as_posix(): sha256_file(p)
                                               for p in paths}, "torch": str(torch.__version__), "device": "cpu"}
    atomic_write_json(out / "provenance.json", prov)
    roots = CONFIG["new_dev"] + CONFIG["legacy_dev"]
    start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for done in concurrent.futures.as_completed([pool.submit(run_one, r, out, prov) for r in roots]):
            print(done.result(), flush=True)
    atomic_write_json(out / "completion.json", {"stage": "allbus", "jobs": len(roots),
                                               "failed": [], "wall_seconds": time.perf_counter() - start})


if __name__ == "__main__":
    main()
