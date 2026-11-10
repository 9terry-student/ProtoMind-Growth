import hashlib
import inspect
import json
import os

import numpy as np
import pytest
import torch

from track_b_origin.agent import Agent
from track_b_origin.analysis import dataset
from track_b_origin.concepts import Cell, Gate, Registry
from track_b_origin.environment import ACTIONS, OBS, World
from track_b_origin.persistence import encode
from track_b_origin.representation import WIDTH, key
from track_b_v02.evidence import Evidence, Lifecycle, Proposal, validation_action
from track_b_v02.experiment import Config, execute
from track_b_v02.inspect_trace import audit
from track_b_v02.interventions import preregister, run_trials
from track_b_v02.models import portable_state
from track_b_v02.progress import ProbePolicy

GPU = pytest.mark.skipif(not os.environ.get("ORIGIN_CUDA_TEST") or not torch.cuda.is_available(),
                        reason="CUDA worker only")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("origin")
    for arm in ("external", "self", "active", "structure"):
        execute(Config("E0", arm, 53, 1007, 512), root/arm)
    return root


def test_origin_and_disjoint_partitions(runs):
    for arm in ("external", "self", "active"):
        folder = runs/arm
        status = json.loads((folder/"result.json").read_text())
        assert status["external_approval_rows"] == (192 if arm == "external" else 0)
        assert status["self_approval_rows"] == (0 if arm == "external" else 192)
        assert audit(folder/"trace.jsonl")["approval_rows"] == 192
        split_ids = set()
        for f in (folder/"splits").glob("*.npz"):
            with np.load(f) as data:
                ids = set(data["id"])
                assert not ids.intersection(split_ids)
                split_ids.update(ids)
    assert set(inspect.signature(validation_action).parameters) == {
        "history", "means", "base", "bank", "candidate", "counts", "rng"}


def test_active_hypothesis_is_frozen_before_real_actions(runs):
    trace = [json.loads(line) for line in (runs/"active"/"trace.jsonl").read_text(encoding="utf-8").splitlines()]
    targeted = [r for r in trace if r["event"] == "TRANSITION" and
                r["evidence"]["decision"]["rule"] == "candidate_test"]
    assert len(targeted) == 64
    for row in targeted:
        e = row["evidence"]
        proposal = next(r for r in trace if r["event"] == "CONCEPT_PROPOSED" and
                        r["cell_id"] == e["decision"]["candidate"])
        assert proposal["step"] < row["step"]
        assert e["role"] == "near" and e["source"] == "policy_online"
        assert np.isfinite(e["observed"]).all()
    world = World("E0", 1007)
    world.reset()  # Initialization of the first history.
    for episode in range(16):
        if episode == 8:
            world = World("E0", 31007, 1)
        if episode % 8 == 7:
            continue
        world.reset()
        for row in (r for r in trace if r["event"] == "TRANSITION" and r["evidence"]["episode"] == episode):
            e = row["evidence"]
            np.testing.assert_array_equal(world.step(e["action"]), np.asarray(e["observed"], np.float32))


def test_frozen_self_and_external_probes(runs):
    folder = runs/"self"
    probe = json.loads((folder/"self_probe.json").read_text())
    assert probe[0]["ids"] == probe[1]["ids"] and len(probe[0]["ids"]) == 32
    assert sum(p["n"] for p in probe[0]["action_stats"]) == 32
    with np.load(folder/"splits"/"fixed_probe.npz") as rows:
        np.testing.assert_array_equal(rows["history"], dataset("E0", 11007, 0, "fixed_probe", 8).x)
    trace = (folder/"trace.jsonl").read_text(encoding="utf-8")
    assert "/final/" not in trace and "/approval_audit_" not in trace
    assert "/fixed_probe/" not in trace


def test_noise_penalty_uses_dispersion_and_keeps_positive_signal():
    actions = np.repeat(np.arange(ACTIONS), 8)
    y = np.zeros((40, OBS))
    before = np.ones_like(y)
    after = np.full_like(y, .35)
    after[actions == 4] *= np.repeat([-1, 1], 4)[:, None]
    policy = ProbePolicy("robust_progress", 11)
    policy.measure(range(40), actions, before, y, 1)
    policy.measure(range(40), actions, after, y, 2)
    assert 0 < policy.progress[4] < policy.progress[0]
    assert policy.scores(np.zeros(WIDTH), np.zeros((ACTIONS, OBS)))[0].argmax() != 4


def test_equal_stream_and_cost_controls(runs):
    result = json.loads((runs/"structure"/"result.json").read_text())
    costs, m = result["costs"], result["models"]
    assert m["noncell"] == m["no_generation"] == m["same_experience_bypass"]
    assert costs["capacity"]["backbone_parameters"] == costs["dynamic"]["backbone_parameters"] + 6*78
    assert len({c["train_rows"] for c in costs.values()}) == 1
    for mode in ("dynamic", "no_gate", "fixed_slots", "fixed_geometry"):
        assert costs[mode]["fit_budget_rows"] == 80
        assert costs[mode]["fits"] <= 2 and costs[mode]["fit_rows"] <= 80
    assert costs["no_gate"]["decisions"]["ungated"] == costs["no_gate"]["fits"]


def test_intervention_predictions_and_harmful_retirement(tmp_path):
    world = dataset("E0", 67, 0, "trial", 1)
    agent = Agent("cpu", "progress", 5, learn=False)
    agent.bank = Registry()
    evidence = Evidence()
    for i in range(len(world.ids)):
        evidence.add(world.x[i], world.a[i], world.y[i], f"fit/{i}")
    shape = (1+key(world.x).shape[1], OBS)
    previous = Cell(1, 1, 0, np.zeros(shape[0]-1), 100., np.ones(shape), ("fit/0",))
    donor = Cell(2, 1, 0, previous.center, 100., np.zeros(shape), ("fit/1",))
    agent.bank.publish(previous)
    agent.bank.publish(donor)
    path = tmp_path/"preregister.json"
    manifest = preregister(agent, world, evidence, path)
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    results = run_trials(agent, world, manifest, evidence)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original
    assert all(r["prediction_max_abs"] < 1e-6 and r["route_agreement"] == 1 for r in results)
    assert any(r["operator"] == "swap" and r["affected_rows"] > 0 for r in results)
    proposal = Proposal(Cell(1, 2, 0, previous.center, 100., 2*np.ones(shape), ("fit/2",)),
                        previous, "revision", "fit/2", 0.)
    checks = [dataset("E0", 777+i, 0, "approval", 3) for i in range(3)]
    with pytest.raises(ValueError):
        Lifecycle(Gate(), "dynamic").judge(agent.model, agent.bank, proposal, checks[:1]*3, True)
    decision = Lifecycle(Gate(), "dynamic").judge(agent.model, agent.bank, proposal, checks, True)[0]
    assert decision == "retired" and 1 not in agent.bank.live
    assert agent.bank.snapshot(1, 1) is previous


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=GPU)])
def test_exact_resume_with_pending_validation(tmp_path, device):
    config = Config("E0", "active", 53, 1007, 512)
    before, after = tmp_path/"continuous", tmp_path/"interrupted"
    first = execute(config, before, device)
    assert execute(config, after, device, stop_at=181) is None
    with (after/"trace.jsonl").open("ab") as out:
        out.write(b"incomplete")
    second = execute(config, after, device, resume=True)
    for name in ("experience_sha256", "models", "progress", "decisions", "removal_gain_final", "roles"):
        assert encode(first[name]) == encode(second[name])
    assert audit(after/"trace.jsonl") == audit(before/"trace.jsonl")
    assert "MODEL_RESTORED" in (after/"trace.jsonl").read_text(encoding="utf-8")


@GPU
def test_cpu_cuda_cpu_portable_weights_and_optimizer(tmp_path):
    config = Config("E0", "self", 53, 1007, 256)
    execute(config, tmp_path/"cpu", stop_at=181)
    cpu = Agent("cpu", "random", 7).model
    gpu = Agent("cuda:0", "random", 7).model
    saved = portable_state(tmp_path/"cpu"/"checkpoint.pt")
    cpu.restore(saved)
    gpu.restore(saved)
    data = dataset("E0", 17, 0, "portable", 1)
    np.testing.assert_allclose(cpu.predict(data.x, data.a)[0], gpu.predict(data.x, data.a)[0], atol=1e-5)
    gpu.train_batch(*data.arrays())
    from track_b_origin.persistence import save_checkpoint
    save_checkpoint(tmp_path/"return.pt", {"model": gpu.state()}, "cuda:0")
    cpu.restore(portable_state(tmp_path/"return.pt"))
    assert gpu.updates == cpu.updates == saved["updates"] + 1
    np.testing.assert_allclose(cpu.predict(data.x, data.a)[0], gpu.predict(data.x, data.a)[0], atol=1e-5)
