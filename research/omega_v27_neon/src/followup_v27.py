"""Replay a recorded natural birth and audit it under crossed parent conditions."""
import argparse
import concurrent.futures
import copy
import json
import time
from pathlib import Path

from run_v27 import ARMS, CONTRACT_PATH, HERE, K1, K1_MATCHED, K1_UNSEEN, LEGACY_SRC, assert_dev, torch
from audit_v27 import run_audit, train_crossed
from infra_v26 import atomic_write_json, sha256_file
from krc_interventions_v26 import run_krc_probe_intervention
from core_v27 import MAX_PARENTS, OmegaV27
from envs_v26_krc import trajectory_sha256
from world_v27 import collect

FOLLOWUP = HERE.parent / "OMEGA_V27_LINEAGE_FOLLOWUP_CONTRACT.json"


def read_json(path):
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))


def replay(root, arm, path):
    original = read_json(path)
    if not original or "error" in original:
        raise ValueError(f"Missing original run result for {arm}, {root}")
    event_list = original["event_log"]
    cert = next((e for e in event_list if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e["depth"] >= 2), None)
    if cert is None:
        return {"eligible": False, "original_job_sha256": sha256_file(path)}
    key = (cert["cid"], cert["rev"])
    born = next(e for e in event_list if e["action"] == "SPAWN_REVISION" and (e["cid"], e["rev"]) == key)
    _, slots, cap, base, mechanism = ARMS[arm]
    model = OmegaV27(root, base, hold_slots=slots, hold_cap=cap, mechanism=mechanism)
    snapshot = None
    for block in range(cert["block"]):
        if block in (0, 36):
            run_krc_probe_intervention(model, K1_MATCHED, root, n_probe_blocks=8, modes=("Normal", "Knowledge_Blocked"))
        train = collect(K1, root, 101, block)
        valid = collect(K1, root, 151, block, n_episodes=3)
        model.train_lifetime_block(train["obs"], train["act"], valid["obs"], valid["act"])
        if model.block_count == born["block"]:
            snapshot = copy.deepcopy(model)

    normalized = json.loads(json.dumps(model.event_log))
    expected = [event for event in event_list if event["block"] <= cert["block"]]
    if normalized != expected or snapshot is None:
        raise RuntimeError(f"Natural lineage replay diverged for {root} {arm}")
    initial = next(r for r in snapshot.revisions if (r.concept_id, r.rev_num) == key)
    parents = tuple(initial.parent_revs)

    def leaves(ident):
        source_parents = snapshot.certified_archive[ident].parent_revs
        return set().union(*(leaves(k) for k in source_parents)) if source_parents else {ident}

    flat = sorted(set().union(*(leaves(k) for k in parents)))
    start = born["block"]
    train = [collect(K1, root, 101, b) for b in range(start, start + 8)]
    valid = collect(K1, root, 975, start, n_episodes=8)
    ood = collect(K1_UNSEEN, root, 977, 0, n_episodes=8, mode="eval_c13_c24")
    result = train_crossed(snapshot, initial, parents, train, valid, ood,
                           alternatives=flat[:MAX_PARENTS], alternative_label="flat_roots")
    return {"eligible": True, "birth": born, "certification": cert, "original_job_sha256": sha256_file(path),
            "trajectory_sha256": trajectory_sha256(train + [valid, ood]), "flat_all_root_keys": flat,
            "flat_used_root_keys": flat[:MAX_PARENTS], "crossed": result}


def execute(kind, root, arm, original, output, hashes):
    torch.set_num_threads(1)
    start = time.perf_counter()
    result = run_audit(root, faithful=True) if kind == "exact" else replay(root, arm, Path(original))
    result.update({"root": root, "arm": arm, "device": "cpu", "wall_seconds": time.perf_counter() - start,
                   "source_sha256": hashes, "torch": str(torch.__version__)})
    atomic_write_json(Path(output), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("exact", "lineage"))
    args = parser.parse_args()
    started = time.perf_counter()
    contract = read_json(CONTRACT_PATH)
    runs = HERE.parent / "runs"
    name = "v27audit002" if args.stage == "exact" else "v27lineage002"
    out = runs / name
    out.mkdir(exist_ok=False)
    inputs = [*HERE.glob("*.py"), *LEGACY_SRC.glob("*.py"), FOLLOWUP, CONTRACT_PATH]
    hashes = {p.name: sha256_file(p) for p in inputs}
    jobs = []
    if args.stage == "exact":
        for root in contract["legacy_dev"]:
            assert_dev(K1, root, contract)
            jobs.append((args.stage, root, "audit", "", out / f"{K1}__audit__{root}.json", hashes))
    else:
        for arm, run_id in (("single108", "v27single001"), ("parallel108", "v27timing001"),
                            ("parallel_budget108", "v27timing001")):
            for root in contract["new_dev"]:
                assert_dev(K1, root, contract)
                filename = f"{K1}__{arm}__{root}.json"
                jobs.append((args.stage, root, arm, runs / run_id / filename, out / filename, hashes))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for future in concurrent.futures.as_completed([pool.submit(execute, *j) for j in jobs]):
            future.result()
    atomic_write_json(out / "completion.json", {
        "stage": args.stage, "jobs": len(jobs), "failed": [], "wall_seconds": time.perf_counter() - started,
    })


if __name__ == "__main__":
    main()
