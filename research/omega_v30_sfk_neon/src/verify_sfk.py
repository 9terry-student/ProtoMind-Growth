"""Causality, exact observation aliasing, CPU and state-boundary receipts."""
import json

import torch

from core_sfk import BUS, Child, Parent, trace_of, sensory_loss
from run_sfk import STUDY, atomic_write_json, byte_hash, check_dev
from world_sfk import DELAY, INTEGRATOR, NULL, READ, alias_fixture, batch, paired_intervention


def verify():
    root = 100101
    torch.set_num_threads(1)
    obs, act = batch(DELAY, root, 9, 0, 6)
    model = Parent("state", root).eval().requires_grad_(False)
    child = Child("state", root)
    prefix = READ[0]
    altered = obs.clone()
    altered[:, prefix+1:] = altered[:, prefix+1:] + 2.0
    with torch.no_grad():
        predicted_state = model.state(obs, act)
        late_altered = model.state(altered, act)
        reordered = model.state(obs.flip((0,)), act.flip((0,))).flip((0,))
        old_hash = byte_hash([model.state(obs, act), model.forecast(predicted_state, act)])
        inputs = trace_of(*alias_fixture())[:, prefix]
        target = alias_fixture()[0][:, prefix+1]
        alias_error = float((inputs[0]-inputs[1]).abs().max())
        output_gap = float((target[0]-target[1]).abs().max())
        minimum_pair_mse = float((target[0]-target[1]).square().mean()) * 0.25
        no_op1 = child(obs, act, None)
        no_op2 = child(obs, act, torch.zeros((*act.shape[:2], BUS)))
    pred = child(obs,act,predicted_state.detach())
    sensory_loss(pred,obs[:,1:],act).backward()
    detached = all(p.grad is None for p in model.parameters()) and any(p.grad is not None for p in child.parameters())
    with torch.no_grad():
        after_hash = byte_hash([model.state(obs,act),model.forecast(predicted_state,act)])
    blocked = 0
    for family, r in [(DELAY,q) for q in (62001,72001,82001,92001,94101,96101,98101,101101)] + [
        ("SFK_delay_confirm", root),
    ]:
        try:
            check_dev(family,r)
        except ValueError:
            blocked += 1
    _, _, null = paired_intervention(NULL, root)
    _, _, action_effect = paired_intervention(INTEGRATOR, root)
    checks = {
        "causal_prefix": torch.equal(predicted_state[:, :prefix+1], late_altered[:, :prefix+1]),
        "state_isolated_by_episode": torch.allclose(predicted_state, reordered, atol=2e-6, rtol=0),
        "identical_witness_replay": old_hash == after_hash,
        "frozen_parent_gradient_detached": detached,
        "blocked_bus_is_exact_zero_noop": torch.equal(no_op1, no_op2),
        "trace_alias_fixture": alias_error < 1e-10 and output_gap > 0.2,
        "same_state_intervention_nonzero": bool(action_effect.square().mean() > 0.01),
        "strict_null_action_invariant": torch.count_nonzero(null).item() == 0,
        "all_sealed_families_and_roots_rejected": blocked == 9,
        "cpu_parameters": all(p.device.type == "cpu" for p in model.parameters()) and "+cpu" in str(torch.__version__),
    }
    return {"checks":checks,"alias":{"max_trace_delta":alias_error,"max_observation_outcome_delta":output_gap,
                                     "minimum_trace_pair_mse":minimum_pair_mse},"torch":str(torch.__version__)}


if __name__ == "__main__":
    result = verify()
    atomic_write_json(STUDY / "reports/mechanical.json", result)
    print(json.dumps(result, ensure_ascii=False))
    if not all(result["checks"].values()):
        raise SystemExit(1)
