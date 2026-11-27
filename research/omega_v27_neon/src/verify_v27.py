"""Mechanical checks for v2.7 DEV invariants."""
import copy
import json

import torch

from core_v27 import OmegaV27, mix_mean
from envs_v26_krc import collect_batch_episodes, trajectory_sha256
from infra_v26 import atomic_write_json, sha256_file
from krc_interventions_v26 import run_krc_probe_intervention
from omega_v26_krc_core import compute_invariant_trace
from run_v27 import CONTRACT_PATH, HERE, K1, K1_MATCHED, LEGACY_SRC, assert_dev
from world_v27 import INTERLEAVED, collect


def certify(model, slot, key, parents, depth, trace):
    model._spawn_revision(slot, *key, parents, depth, "MECHANICAL_FIXTURE")
    rev = model.revisions[slot]
    with torch.no_grad():
        rev.F_out.weight.fill_(0.14)
        rev.F_out.bias.fill_(0.2)
    bus = model._assemble_parent_bus(trace, parents, model.eval_archived_dag(trace))
    rev.record_witness(trace, bus)
    rev.status = "CERTIFIED"
    model.certified_archive[key] = copy.deepcopy(rev).requires_grad_(False)


def verify():
    torch.set_num_threads(1)
    root = 93101
    full = collect(K1, root, 101, 0)
    original = collect_batch_episodes(K1, root, 101, 0)
    verify_input = trajectory_sha256([full]) == trajectory_sha256([original])
    model = OmegaV27(root)
    separate = OmegaV27(root)
    deterministic = all(torch.equal(a, b) and a.data_ptr() != b.data_ptr()
                        for a, b in zip(model.parameters(), separate.parameters()))
    trace = compute_invariant_trace(full["obs"], full["act"])
    certify(model, 0, (1, 1), [], 0, trace)
    certify(model, 1, (2, 1), [(1, 1)], 1, trace)
    certify(model, 2, (3, 1), [(2, 1)], 2, trace)
    ordinary = model.eval_archived_dag(trace)
    intact = model.counterfactual_dag(trace)
    direct = model.counterfactual_dag(trace, blocked_edges={((3, 1), (2, 1))})
    ancestor = model.counterfactual_dag(trace, excluded={(1, 1)})
    key1 = (1, 1)
    key3 = (3, 1)
    delegated = all(torch.equal(a, b) for a, b in zip(ordinary[key3], intact[key3]))
    uses_calls = not torch.equal(intact[key3][2], direct[key3][2]) and not torch.equal(intact[key3][2], ancestor[key3][2])
    noop = all(torch.equal(a, b) for a, b in zip(intact[key1], direct[key1]))
    certify(model, 3, (1, 2), [], 0, trace)
    with torch.no_grad():
        model.revisions[0].F_out.weight.zero_()
        model.revisions[3].F_out.weight.fill_(0.99)
    immutable = torch.equal(model.counterfactual_dag(trace)[key3][2], intact[key3][2])
    witness = model.get_resource_accounting()["max_certified_witness_drift"]
    try:
        model._spawn_revision(4, 4, 1, [(4, 1)], 1, "BAD")
    except ValueError:
        prevents_cycle = True
    else:
        prevents_cycle = False

    base = torch.tensor([1.0, 2.0], requires_grad=True)
    k = torch.tensor([1.0, 0.0], requires_grad=True)
    corrected = mix_mean(base, torch.zeros_like(k), k, torch.zeros_like(k), "orthogonal")
    corrected.sum().backward()
    orth = torch.allclose(corrected, torch.tensor([1.0, 2.0])) and torch.equal(base.grad, torch.tensor([0.0, 1.0]))
    convex = mix_mean(base, torch.zeros_like(k), k, torch.zeros_like(k), "convex", 0.25)
    convex_interval = torch.allclose(convex, 0.75 * base + 0.25 * k)
    initial = run_krc_probe_intervention(separate, K1_MATCHED, root, n_probe_blocks=1, modes=("Normal", "Knowledge_Blocked"))
    cold_start = initial["n_archived_parents"] == 0 and initial["delta_vs_blocked"] == 0 and not separate.event_log
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    rejection = 0
    for family, blocked in ((K1, 62001), (K1, 72001), (K1, 82001), (K1, 92001), (INTERLEAVED, 94101),
                            ("V27_interleaved_confirm", root)):
        try:
            assert_dev(family, blocked, contract)
        except ValueError:
            rejection += 1
    return {
        "result": {
            "pinned_data_equality": verify_input,
            "independent_same_root_states": deterministic and not separate.certified_archive,
            "real_parent_function": uses_calls,
            "exact_archived_identity_and_restoration": delegated and immutable,
            "no_parent_noop": noop,
            "cycle_rejected": prevents_cycle,
            "witness_immutable": witness < 2e-6,
            "cold_start_zero_knowledge": cold_start,
            "mixer_gradient_and_convex_bounds": bool(orth and convex_interval),
            "sealed_metadata_rejected_before_instantiation": rejection == 6,
        },
        "fixture_witness_drift": witness,
        "source_sha256": {p.name: sha256_file(p) for p in [*HERE.glob("*.py"), CONTRACT_PATH, *LEGACY_SRC.glob("*.py")]},
    }


if __name__ == "__main__":
    result = verify()
    atomic_write_json(HERE.parent / "reports" / "mechanical_v27.json", result)
    print(result["result"])
    if not all(result["result"].values()):
        raise SystemExit(1)
