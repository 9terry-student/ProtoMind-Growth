"""CPU DEV runner for prospective forks and resource-matched adaptation probes."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gzip
import hashlib
import io
import json
import os
import platform
import time
import traceback
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from core_v28 import CRG, OmegaV27, V27_SRC
from core_v27 import LEGACY_SRC
from envs_v26_krc import LOCKED_CONFIRM_WORLDS, trajectory_sha256
from infra_v26 import atomic_write_json, sha256_file
from measure_v28 import adapt, evaluate, focal, intervention_mse, problems
from world_v28 import INTERLEAVED, K1, K1_UNSEEN, SWITCH, action_pairs, experience

SRC = Path(__file__).resolve().parent
STUDY = SRC.parent
CONTRACT = STUDY / "OMEGA_V28_CRG_DEV_CONTRACT.json"
CONFIG = json.loads(CONTRACT.read_text(encoding="utf-8"))
HORIZON = CONFIG["life"]["blocks"]
CUTOFF = CONFIG["life"]["trigger_cutoff"]
WINDOW = CONFIG["life"]["restricted_window"]
ARMS = CONFIG["H28-EdgeLearning"]["arms"]
CHECKS = CONFIG["H28-RecursiveEfficiency"]["checkpoints"]


def check_dev(family, root):
    if (family in LOCKED_CONFIRM_WORLDS or "confirm" in family.lower()
            or any(lo <= root <= hi for lo, hi in CONFIG["sealed_confirm_ranges"])):
        raise ValueError("Protected confirmation boundary")
    if root not in CONFIG["legacy_dev"] + CONFIG["new_dev"]:
        raise ValueError(f"Unregistered root: {root}")


def array_digest(model):
    """Fingerprint all causal learning state. Evaluation accounting is intentionally excluded."""
    digest = hashlib.sha256()

    def feed(value):
        if isinstance(value, torch.Tensor):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.detach().contiguous().numpy().tobytes())
        elif isinstance(value, dict):
            for key, entry in value.items():
                feed(key)
                feed(entry)
        elif isinstance(value, (tuple, list)):
            digest.update(b"[")
            for entry in value:
                feed(entry)
            digest.update(b"]")
        else:
            digest.update(repr(value).encode())
            digest.update(b"|")

    feed(model.state_dict())
    feed(model._base_opt.state_dict())
    feed(model.replay_buffer)
    feed(model.replay_rng.bit_generator.state)
    for rev in [*model.revisions, *model.certified_archive.values()]:
        feed([rev.status, rev.concept_id, rev.rev_num, rev.parent_revs, rev.dag_depth, rev.born_block,
              rev.hold_age, rev.active_blocks, rev.pos_active_blocks, rev.e_cert, rev.s_harm,
              rev.preserved_inactive_blocks, rev.dormant_pos_streak, rev.novelty_score, rev.cum_utility,
              rev.last_local_gain, rev.last_ctx_cov, rev.witness_x, rev.witness_p, rev.witness_c, rev.witness_F])
    feed({key: rev.state_dict() for key, rev in model.certified_archive.items()})
    feed([model.block_count, model.next_concept_id, model.last_val_nll, model.elp_ema, model.last_inquiry_signal,
          model.recent_active_actions, model.event_log])
    return digest.hexdigest()


def mark_state(model, folder, name):
    file = folder / f"{name}.pt.gz"
    file.parent.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO()
    torch.save({"model": model, "torch_cpu_rng": torch.random.get_rng_state(), "digest": array_digest(model),
                "rng_design": "world/action hashed by purpose; revision by exact identity; Replay independent numpy; no stochastic optimizer/candidate updates",
                "block": model.block_count}, stream)
    with gzip.open(file, "wb", compresslevel=2) as output:
        output.write(stream.getbuffer())
    return {"file": str(file.relative_to(folder.parent)), "sha256": sha256_file(file), "state": array_digest(model)}


def data_for(family, root, horizon):
    train = [experience(family, root, 101, b) for b in range(horizon)]
    valid = [experience(family, root, 151, b, episodes=3) for b in range(horizon)]
    context = 3 if family == SWITCH else None
    native = experience(family, root, 501, 24, episodes=8, context=context)
    novelty_family = K1_UNSEEN if family == K1 else family
    novelty_context = 4 if family == SWITCH else ("unseen" if family == INTERLEAVED else None)
    novel = experience(novelty_family, root, 591, 24, episodes=8, context=novelty_context, mode="uniform")
    paired = action_pairs(novelty_family, root, 613, context=novelty_context)
    return train, valid, native, novel, paired, trajectory_sha256(train + valid + [native, novel])


def update(model, tr, va):
    model.train_lifetime_block(tr["obs"], tr["act"], va["obs"], va["act"])


def lifetime_end(model, native, novel, paired, cpu):
    archive = [
        {"identity": key, "parents": rev.parent_revs, "depth": rev.dag_depth,
         "witness_sha256": hashlib.sha256(rev.witness_F.numpy().tobytes()).hexdigest(),
         "edge": rev.edge.mode if getattr(rev, "edge", None) else "real",
         "flat_parent": rev.edge.flat_key if getattr(rev, "edge", None) else None}
        for key, rev in model.certified_archive.items()
    ]
    return {"events": model.event_log, "archive": archive, "end": evaluate(model, native),
            "novel": evaluate(model, novel), "intervention_mse": intervention_mse(model, paired),
            "selection_log": getattr(model, "selection_log", []), "resources": model.get_resource_accounting(),
            "hold_updates": model.hold_updates, "training_cpu_seconds": cpu, "lifecycle_state": array_digest(model)}


def progression(before, model, lo, hi):
    rows = [e for e in model.event_log if lo < e["block"] <= hi]
    target = None
    if before is not None:
        target = tuple(before)
    eligible_spawn = [e for e in rows if e["action"] == "SPAWN_REVISION" and e["depth"] >= 2]
    eligible_cert = [e for e in rows if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e["depth"] >= 2]
    descendants = [e for e in eligible_spawn if target in [tuple(p) for p in e["parents"]]]
    cert_desc = {(e["cid"], e["rev"]) for e in eligible_cert}

    def event(endpoint):
        return {"event": bool(endpoint), "time": endpoint[0]["block"] - lo if endpoint else hi - lo,
                "censored": not endpoint}

    return {"birth": event(eligible_spawn), "certification": event(eligible_cert), "births": len(eligible_spawn),
            "certifications": len(eligible_cert), "parent_reuses": len(descendants),
            "certified_direct_descendants": sum((e["cid"], e["rev"]) in cert_desc for e in descendants)}


def target_score(model, key, native):
    return {mode: focal(model, key, native, mode) for mode in ("real", "blocked")}


def target_outcome(model, key, birth, novel):
    relevant = [e for e in model.event_log if (e.get("cid"), e.get("rev")) == key and e["block"] > birth]
    certificates = [e["block"] - birth for e in relevant if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE"]
    reuse = [e for e in model.event_log if e["action"] == "SPAWN_REVISION" and e["block"] > birth
             and key in [tuple(p) for p in e["parents"]]]
    reuse_cert = {(e["cid"], e["rev"]) for e in model.event_log if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE"}
    return {"certified_32": bool(certificates and certificates[0] <= WINDOW), "certified_full": bool(certificates),
            "cert_time_32": min(certificates[0], WINDOW) if certificates else WINDOW,
            "cert_censored_32": not certificates or certificates[0] > WINDOW,
            "future_proposals_using_focal": reuse,
            "future_certified_using_focal": [e for e in reuse if (e["cid"], e["rev"]) in reuse_cert],
            "novel_common_eval": target_score(model, key, novel)}


def branch_edge(base, key, parent, arm, birth, data):
    train, valid, native, novel, paired, _ = data
    model = copy.deepcopy(base)
    flat_key = model.install_edge(key, parent, arm)
    cpu = 0.0
    curve = {0: target_score(model, key, native)}
    restored = None
    for index in range(birth, HORIZON):
        update_number = index - birth + 1
        if arm == "EdgeRestored" and update_number == CONFIG["life"]["restore_before_update"]:
            before = array_digest(model)
            if key in model.certified_archive:
                raise RuntimeError("Restoration would change an immutable revision")
            rev = model.revision_at(key, archived=False)
            if rev is not None:
                rev.edge.mode = "real"
            restored = {"before_update": update_number, "identity": key, "parent": parent, "survived": rev is not None,
                        "blocked_history_state": before, "same_parameters_and_optimizer": array_digest(model) == before}
        started = time.process_time()
        update(model, train[index], valid[index])
        cpu += time.process_time() - started
        if update_number <= 8 or update_number in (16, 32):
            curve[update_number] = target_score(model, key, native)
        if update_number == 4:
            curve[update_number]["state"] = array_digest(model)
    return {"curve": curve, "restoration": restored, "flat_key": flat_key,
            "outcome": target_outcome(model, key, birth, novel), **lifetime_end(model, native, novel, paired, cpu)}


def prospective(family, root, checkpoint_dir):
    data = data_for(family, root, HORIZON)
    train, val, native, novel, paired, trajectory = data
    model = CRG(root)
    ready = candidate = None
    edge_base = ready_base = None
    normal_curve = {}
    probes = {}
    tasks = problems(family, root)
    cpu = 0.0
    for index in range(HORIZON + 1):
        if index in CHECKS:
            probes[str(index)] = {name: [adapt(model, task, flat=flat) for task in tasks]
                                  for name, flat in (("CRG", False), ("FlatBank", True))}
        if index == HORIZON:
            break
        original_events = len(model.event_log)
        started = time.process_time()
        update(model, train[index], val[index])
        cpu += time.process_time() - started
        events = model.event_log[original_events:]
        block = index + 1
        if ready is None and block <= CUTOFF:
            for event in events:
                if event["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and event["depth"] == 1:
                    key = (event["cid"], event["rev"])
                    ready_base = copy.deepcopy(model)
                    ready = {"block": block, "parent": key, "checkpoint": mark_state(ready_base, checkpoint_dir, "ready")}
                    break
        if candidate is None and block <= CUTOFF:
            for event in events:
                if event["action"] != "SPAWN_REVISION" or event.get("reason") != "FUNC_COMPOSITIONAL_CHILD":
                    continue
                key = (event["cid"], event["rev"])
                parent = next((p for p in event["parents"] if model.certified_archive[p].dag_depth == 1), None)
                if parent is None:
                    continue
                if model.revision_at(key, archived=False) is None:
                    raise RuntimeError("Candidate disappeared before initial update")
                edge_base = copy.deepcopy(model)
                candidate = {"block": block, "key": key, "parent": parent,
                             "checkpoint": mark_state(edge_base, checkpoint_dir, "birth")}
                model.install_edge(key, parent, "Normal")
                break
        if candidate is not None:
            elapsed = block - candidate["block"]
            if elapsed <= 8 or elapsed in (16, 32):
                normal_curve[elapsed] = target_score(model, candidate["key"], native)
    parent_trials = None
    if ready is not None:
        start, parent = ready["block"], ready["parent"]
        hidden = ready_base
        hidden.hidden_parent = parent
        cpu_hidden = 0.0
        for index in range(start, HORIZON):
            started = time.process_time()
            update(hidden, train[index], val[index])
            cpu_hidden += time.process_time() - started
        parent_trials = {name: {"restricted": progression(parent, m, start, start + WINDOW),
                                "full": progression(parent, m, start, HORIZON)}
                         for name, m in (("KeepEligible", model), ("HideParentFromSelection", hidden))}
        parent_trials["HideParentFromSelection"]["lifetime"] = lifetime_end(hidden, native, novel, paired, cpu_hidden)
    edge_trials = None
    if candidate is not None:
        birth, key, parent = candidate["block"], candidate["key"], candidate["parent"]
        edge_trials = {"Normal": {"curve": normal_curve, "outcome": target_outcome(model, key, birth, novel)}}
        for arm in ARMS[1:]:
            edge_trials[arm] = branch_edge(edge_base, key, parent, arm, birth, data)
        restored = edge_trials["EdgeRestored"]["restoration"]
        if restored["blocked_history_state"] != edge_trials["EdgeBlocked"]["curve"][4]["state"]:
            raise RuntimeError("Blocked and restored branches diverged before restoration")
    return {"candidate": candidate, "ready": ready, "edge_trials": edge_trials, "parent_trials": parent_trials,
            "probes": probes, "data_sha256": trajectory, "native_lifetime": lifetime_end(model, native, novel, paired, cpu)}


def control(family, root, arm):
    settings = {
        "NoComposition": "KRC_NoComposition", "MonoSame": "Monolithic_SameWidth",
        "MonoActive": "Monolithic_ActiveMatched", "MonoMax": "Monolithic_MaxMatched",
        "MonoReplay": "Monolithic_ActiveMatched", "Orthogonal": "KRC_Unified", "CRG": "KRC_Unified",
    }
    if arm == "V27":
        model = OmegaV27(root)
    else:
        model = CRG(root, settings[arm], mechanism="orthogonal" if arm == "Orthogonal" else "aux",
                    replay_capacity=256 if arm == "MonoReplay" else None)
    horizon = 36 if family in ("E5_null_noise", "E3_counterexample_local") else HORIZON
    tr, va, native, novel, paired, trajectory = data_for(family, root, horizon)
    probes = {}
    tasks = [] if family in ("E5_null_noise", "E3_counterexample_local", INTERLEAVED) else problems(family, root)
    cpu = 0.0
    for i in range(horizon + 1):
        if i in CHECKS and tasks:
            probes[str(i)] = {arm: [adapt(model, task) for task in tasks]}
        if i == horizon:
            break
        started = time.process_time()
        update(model, tr[i], va[i])
        cpu += time.process_time() - started
    return {"probes": probes, "data_sha256": trajectory, "native_lifetime": lifetime_end(model, native, novel, paired, cpu)}


def work(stage, family, arm, root, directory, provenance):
    torch.set_num_threads(1)
    check_dev(family, root)
    begin = time.perf_counter()
    result = {"stage": stage, "family": family, "arm": arm, "root": root, "provenance": provenance}
    tag = f"{family}__{arm}__{root}"
    try:
        result.update(prospective(family, root, directory / "checkpoints" / tag)
                      if arm == "CRG" and stage != "regression" else control(family, root, arm))
    except Exception:
        result["error"] = traceback.format_exc()
    result["wall_seconds"] = time.perf_counter() - begin
    atomic_write_json(directory / f"{tag}.json", result)
    return tag, result.get("error")


def schedule(stage):
    new, legacy = CONFIG["new_dev"], CONFIG["legacy_dev"]
    if stage == "main":
        return [(family, "CRG", root) for family, roots in ((K1, new + legacy), (SWITCH, new)) for root in roots]
    if stage == "controls":
        return [(family, arm, root)
                for family, arms in ((K1, ("V27", "NoComposition", "MonoSame", "MonoActive", "MonoMax", "MonoReplay", "Orthogonal")),
                                     (SWITCH, ("NoComposition", "MonoActive", "Orthogonal")))
                for arm in arms for root in new]
    return [(family, arm, root) for family in (INTERLEAVED, "E5_null_noise", "E3_counterexample_local") for arm in ("CRG", "Orthogonal")
            for root in legacy]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("main", "controls", "regression"))
    parser.add_argument("run_id")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    opts = parser.parse_args()
    if not opts.run_id.isalnum():
        parser.error("Use an alphanumeric run ID")
    jobs = schedule(opts.stage)
    for family, _, root in jobs:
        check_dev(family, root)
    output = STUDY / "runs" / opts.run_id
    output.mkdir(parents=True, exist_ok=False)
    study_sources = [*SRC.glob("*.py"), CONTRACT]
    inputs = {p.relative_to(STUDY.parents[1]).as_posix(): sha256_file(p)
              for p in [*study_sources, *V27_SRC.glob("*.py"), *LEGACY_SRC.glob("*.py")]}
    provenance = {"run_id": opts.run_id, "input_sha256": inputs, "torch": str(torch.__version__),
                  "numpy": np.__version__, "python": platform.python_version(), "device": "cpu",
                  "baseline": CONFIG["baseline"]}
    atomic_write_json(output / "provenance.json", provenance)
    errors = []
    start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=opts.workers) as pool:
        for idx, future in enumerate(concurrent.futures.as_completed([
            pool.submit(work, opts.stage, f, a, r, output, provenance) for f, a, r in jobs
        ]), 1):
            tag, error = future.result()
            print(f"{idx}/{len(jobs)} {tag} {'ERROR' if error else 'OK'}", flush=True)
            if error:
                errors.append({"job": tag, "error": error})
    atomic_write_json(output / "completion.json", {"stage": opts.stage, "jobs": len(jobs), "failed": errors,
                                                        "wall_seconds": time.perf_counter() - start})
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
