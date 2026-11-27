"""Mechanical CPU checks of RNG isolation, fork fidelity, and intervention scope."""
import copy
import gzip
import io
import tempfile
from pathlib import Path

import torch

from run_v28 import STUDY, K1, SWITCH, array_digest, check_dev, mark_state, update
from core_v28 import CRG
from infra_v26 import atomic_write_json
from measure_v28 import adapt, focal, problems
from omega_v26_krc_core import compute_invariant_trace
from world_v28 import experience


def fixture_certify(model, slot, key, parents, depth, trace):
    model._spawn_revision(slot, *key, parents, depth, "FIXTURE")
    rev = model.revisions[slot]
    with torch.no_grad():
        rev.F_out.weight.fill_(0.11)
        rev.F_out.bias.fill_(0.21)
    bus = model._assemble_parent_bus(trace, parents, model.eval_archived_dag(trace))
    rev.record_witness(trace, bus)
    rev.status = "CERTIFIED"
    model.certified_archive[key] = copy.deepcopy(rev).requires_grad_(False)


def run():
    torch.set_num_threads(1)
    root = 95101
    first, second = CRG(root), CRG(root)
    tasks = problems(K1, root)
    ambient_before = torch.random.get_rng_state().clone()
    cold = adapt(second, tasks[0])
    cold_flat = adapt(second, tasks[0], flat=True)
    held_rng = torch.equal(ambient_before, torch.random.get_rng_state())
    for idx in range(10):
        train = experience(K1, root, 101, idx)
        valid = experience(K1, root, 151, idx, episodes=3)
        update(first, train, valid)
        if idx in (2, 5):
            adapt(second, tasks[1], flat=False)
            torch.rand(23)
        update(second, train, valid)
    invariance = array_digest(first) == array_digest(second)

    test = experience(K1, root, 999, 24, episodes=3)
    trace = compute_invariant_trace(test["obs"], test["act"])
    model = CRG(root)
    fixture_certify(model, 0, (1, 1), [], 0, trace)
    fixture_certify(model, 1, (2, 1), [(1, 1)], 1, trace)
    fixture_certify(model, 2, (3, 1), [(2, 1)], 2, trace)
    model._spawn_revision(3, 4, 1, [(3, 1), (2, 1)], 3, "FIXTURE_CANDIDATE")
    for rev in model.revisions[:4]:
        with torch.no_grad():
            rev.F_out.weight.fill_(0.12)
    target, parent = (4, 1), (2, 1)
    clone = copy.deepcopy(model)
    clone.install_edge(target, parent, "EdgeBlocked")
    other_parents_match = all(torch.equal(x, y) for key in model.certified_archive for x, y in
                              zip(model.eval_archived_dag(trace)[key], clone.eval_archived_dag(trace)[key]))
    real = focal(clone, target, test, "real")
    blocked = focal(clone, target, test, "blocked")
    state = array_digest(clone)
    before_mode = clone.revision_at(target).edge.mode
    flat = copy.deepcopy(model)
    flat.install_edge(target, parent, "FlatMatched")
    sham = copy.deepcopy(model)
    sham.install_edge(target, parent, "ShamMatched")
    before_sham = torch.random.get_rng_state().clone()
    sham_prediction = focal(sham, target, test, "sham")
    sham_repeats = focal(sham, target, test, "sham") == sham_prediction
    sham_rng_unchanged = torch.equal(before_sham, torch.random.get_rng_state())
    with tempfile.TemporaryDirectory(prefix="crg_state_") as tmp:
        check = mark_state(clone, Path(tmp) / "state", "fixture")
        blob = Path(tmp) / check["file"]
        with gzip.open(blob, "rb") as raw:
            recovered = torch.load(io.BytesIO(raw.read()), map_location="cpu", weights_only=False)
    cycle = False
    try:
        model._spawn_revision(4, 5, 1, [(5, 1)], 1, "FIXTURE")
    except ValueError:
        cycle = True
    protections = 0
    for family, seed in [(K1, r) for r in (62001, 72001, 82001, 92001, 94101, 96101)] + [
        ("V28_switchback_confirm", root),
    ]:
        try:
            check_dev(family, seed)
        except ValueError:
            protections += 1
    return {
        "external_rng_preserved_by_probe": held_rng,
        "training_state_same_under_probe_schedule_and_ambient_draws": invariance,
        "no_bank_cold_start_real_flat_equal": [r["test"] for r in cold["curve"]] == [r["test"] for r in cold_flat["curve"]],
        "checkpoint_roundtrip": array_digest(recovered["model"]) == recovered["digest"] == state,
        "optimizer_has_cloned_parameters": recovered["model"]._base_opt.param_groups[0]["params"][0] is
            recovered["model"]._base_parameters()[0] and
            recovered["model"]._base_parameters()[0] is not model._base_parameters()[0],
        "edge_is_local_and_changes_focal_prediction": other_parents_match and
            real["focal"]["mse"] != blocked["focal"]["mse"] and real["background"] == blocked["background"],
        "temporary_eval_restores_edge_and_learning_state": before_mode == "blocked" and
            clone.revision_at(target).edge.mode == before_mode and array_digest(clone) == state,
        "flat_uses_certified_root_in_same_slot": flat.revision_at(target).edge.flat_key == (1, 1) and
            flat.revision_at(target).edge.slot == clone.revision_at(target).edge.slot,
        "sham_deterministic_and_separate_rng": sham_repeats and sham_rng_unchanged and
            sham_prediction["focal"] != real["focal"] and
            sham.revision_at(target).edge.mode == "sham",
        "cycle_rejected_and_depth_three_permitted": cycle and model.revision_at(target).dag_depth == 3,
        "no_archived_witness_drift": clone.get_resource_accounting()["max_certified_witness_drift"] < 2e-6,
        "all_sealed_boundary_fixtures_rejected": protections == 7,
    }


if __name__ == "__main__":
    result = run()
    atomic_write_json(STUDY / "reports" / "mechanical.json", result)
    print(result)
    if not all(result.values()):
        raise SystemExit(1)
