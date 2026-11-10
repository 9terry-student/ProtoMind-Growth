import inspect
import json
import os

import numpy as np
import pytest
import torch

from track_b_origin import agent as agent_code
from track_b_origin.agent import Agent
from track_b_origin.analysis import causal, dataset
from track_b_origin.concepts import Cell, Intervention, Registry
from track_b_origin.environment import ACTIONS, OBS, World
from track_b_origin.experiment import Config, execute
from track_b_origin.persistence import encode, load_checkpoint, save_checkpoint
from track_b_origin.representation import advance, initial, key


def events(folder):
    return [json.loads(line) for line in (folder/"trace.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("kind", ["E0", "E1"])
def test_environment_replay_and_real_counterfactual(kind):
    world = World(kind, 22)
    first = world.reset()
    assert first.shape == (OBS,)
    a, b, c = world.clone(), world.clone(), world.clone()
    np.testing.assert_array_equal(a.step(0), b.step(0))
    assert not np.array_equal(a._observe(0), c.step(1))
    for action in range(ACTIONS):
        assert np.isfinite(world.step(action)).all()
    with pytest.raises(ValueError):
        world.step(ACTIONS)


def test_partial_observation_and_noise():
    world = World("E1", 8)
    alternate = world.clone()
    alternate.state[4] *= -1
    np.testing.assert_array_equal(world.clone()._observe(0), alternate.clone()._observe(0))
    assert not np.array_equal(world.clone().step(2), alternate.clone().step(2))
    roots = [World("E1", i) for i in range(30)]
    for root in roots:
        root.state[:] = 0.
        root.mode = 1
    noise = np.array([root.clone().step(4)[5] for root in roots])
    signal = np.array([root.clone().step(0)[5] for root in roots])
    assert noise.std() > 5*signal.std()


def test_interface_and_vectorized_history():
    assert list(inspect.signature(Agent.options).parameters) == ["self", "history", "intervention"]
    assert list(inspect.signature(Agent.learn).parameters) == [
        "self", "history", "action", "observed", "predicted", "experience_id"]
    assert not hasattr(agent_code, "World")
    history = initial(np.zeros(OBS, dtype=np.float32))
    nxt = np.ones(OBS, dtype=np.float32)
    a = advance(history, 2, nxt)
    np.testing.assert_array_equal(advance(np.stack([history, history]), np.array([2, 2]),
                                         np.stack([nxt, nxt])), np.stack([a, a]))
    assert a[-2*ACTIONS+2] == 1
    assert not len(Agent("cpu", "progress", 2).bank.live)


def test_hold_and_snapshot_live_rollback_and_interventions():
    x = np.stack([initial(np.zeros(OBS, dtype=np.float32))]*3)
    a = np.array([1, 1, 2])
    base = np.zeros((3, OBS))
    coefficients = np.ones((key(x).shape[1]+1, OBS))
    bank = Registry()
    old = Cell(1, 1, 1, key(x)[0], 1., coefficients, ("online/1",))
    newer = Cell(1, 2, 1, old.center, old.radius, 2*coefficients, ("online/2",))
    competitor = Cell(2, 1, 1, old.center, old.radius, 3*coefficients, ("online/3",))
    assert not bank.route(x, a, base)[0].any()
    bank.publish(old)
    bank.publish(newer)
    bank.publish(competitor)
    assert bank.snapshot(1, 1) is old and bank.live[1] is newer
    assert bank.route(x, a, base)[0][0, 0] == 2.
    assert bank.route(x, a, base, intervention=Intervention("ablate", 1))[0][0, 0] == 3.
    replaced, routed, _, _ = bank.route(x, a, base, intervention=Intervention("replace", 1))
    assert replaced[0, 0] == 0. and routed[0] == 1
    forced, routed, _, _ = bank.route(x, a, base, intervention=Intervention("force", 2))
    assert forced[0, 0] == 3. and routed[-1] == -1
    bank.rollback(1, 1)
    assert bank.route(x, a, base)[0][0, 0] == 1.


def test_independent_dataset_and_folds():
    validation = dataset("E0", 400, 0, "hold")
    final = dataset("E0", 500, 0, "final")
    np.testing.assert_array_equal(validation.x, dataset("E0", 400, 0, "hold").x)
    assert not set(validation.ids) & set(final.ids)
    assert not np.array_equal(validation.x, final.x)


def test_forced_alternative_changes_scored_action_and_real_outcome():
    agent = Agent("cpu", "progress", 2, learn=False)
    center = np.zeros(2*OBS)
    shape = (len(center)+1, OBS)
    coefficients = np.zeros(shape)
    coefficients[0] = 1.
    agent.bank.publish(Cell(1, 1, 1, center, 100., coefficients, ("online/1",)))
    agent.bank.publish(Cell(2, 1, 1, center, 100., np.zeros(shape), ("online/2",)))
    result = causal(agent, dataset("E0", 111, 0, "test", 1), "E0", 555, 0, episodes=1)
    for branch in result["counterfactuals"]:
        forced = next(v for v in branch["variants"] if v["operator"] == "force" and v["cell_id"] == 2)
        assert branch["greedy_action"] == 1 and forced["action"] == 0
        assert forced["effect_mse"] > 0.


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not os.environ.get("ORIGIN_CUDA_TEST") or not torch.cuda.is_available(), reason="CUDA worker only"))])
def test_checkpoint_rng(device, tmp_path):
    path = tmp_path/"rng.pt"
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    torch.manual_seed(123)
    save_checkpoint(path, "opaque", device)
    cpu = torch.rand(8)
    expected = torch.rand(8, device=device) if device != "cpu" else None
    assert load_checkpoint(path, device) == "opaque"
    assert torch.equal(torch.rand(8), cpu)
    if expected is not None:
        assert torch.equal(torch.rand(8, device=device), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not os.environ.get("ORIGIN_CUDA_TEST") or not torch.cuda.is_available(), reason="CUDA worker only"))])
def test_training_trace_and_exact_resume(device, tmp_path):
    a, b = tmp_path/"direct", tmp_path/"continued"
    config = Config("E0", "progress_cells", 17, 101, 384)
    first = execute(config, a, device)
    assert execute(config, b, device, stop_at=181) is None
    # Simulate an uncommitted trace tail at a crash.
    with (b/"trace.jsonl").open("ab") as stream:
        stream.write(b"partial row")
    second = execute(config, b, device, resume=True)
    for field in ("experience_sha256", "curve", "final", "transfer", "live", "activation_counts"):
        assert encode(first[field]) == encode(second[field])
    assert first["initial_cells"] == 0 and first["external_labels"] == 0
    assert first["experiences"] == config.steps and first["learning_steps"] > 0
    assert first["curve"][384][0]["mse"] < first["curve"][0][0]["mse"]
    rows = events(b)
    assert len({row["event_id"] for row in rows}) == len(rows)
    assert sum(row["event"] == "ACTION_EXECUTED" for row in rows) == config.steps
    proposals = [row for row in rows if row["event"] == "CONCEPT_PROPOSED"]
    assert proposals
    experiences = {row["experience_id"]:row["step"] for row in rows if row["event"] == "ACTION_EXECUTED"}
    for proposal in proposals:
        assert all(experiences[i] <= proposal["step"]
                   for i in proposal["evidence"]["cell"]["fit_experiences"])
    for row in [row for row in rows if row["event"] == "CONCEPT_VALIDATED"]:
        assert all(i not in experiences for i in row["evidence"]["validation"]["matched_ids"])
    assert sum(row["event"] == "MODEL_RESTORED" for row in rows) == 1


def test_no_concept_same_policy_control(tmp_path):
    a = execute(Config("E1", "progress_noncell", 19, 121, 128), tmp_path/"a")
    b = execute(Config("E1", "progress_disabled", 19, 121, 128, trace=False), tmp_path/"b")
    assert a["experience_sha256"] == b["experience_sha256"]
    assert a["final"] == b["final"] and b["trace_bytes"] == 0
    assert not a["candidate_id_count"] and not b["candidate_id_count"]

