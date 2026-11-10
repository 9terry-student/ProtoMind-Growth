import gzip
import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from track_b_origin.concepts import Discovery, Gate
from track_b_origin.persistence import load_checkpoint
from track_b_origin.representation import key
from track_b_origin.world_model import WorldModel
from track_b_v03.portable import restore_portable
from track_b_v03.experiment import Config, confirm, current_frame, train
from track_b_v03.lifecycle import Bank, Candidate, assess
from track_b_v03.viewer import query, scan
from track_b_v03.worlds import collect, oracle_branches, shared_probe, world


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def learned(tmp_path_factory):
    path = tmp_path_factory.mktemp("origin_v03")
    config = Config("E0", 137, 2101, 2)
    confirm(config, path, "cpu")
    return path


def test_real_training_evidence_and_crossed_audit(learned):
    result = read(learned/"result.json")
    assert result["initial_cells"] == result["pretrained_weights"] == 0
    assert result["model_updates"] == 64
    assert result["decisions"]["CREATE"] > 0
    decisions = [r for r in read(learned/"decisions.json") if r["structure"]=="full"]
    for row in decisions:
        gates = [identity for v in row["stats"].values() for identity in v["ids"]]
        fit = {identity for c in row["children"] for identity in c["fit_experiences"]}
        assert len(set(gates))==len(gates)
        assert not fit.intersection(gates)
    for audit in read(learned/"audit.json"):
        if audit["grid"] is None:
            continue
        grid = audit["grid"]
        assert len(grid)==36
        assert {r["policy"] for r in grid}=={"random","self","active"}
        assert {r["distribution"] for r in grid}=={"same","shifted"}
        final = {i for v in audit["audit"]["stats"].values() for i in v["ids"]}
        assert not final.intersection(i for row in grid for v in row["stats"].values() for i in v["ids"])


def test_replay_and_readonly_trace(learned):
    path = learned/"trace.jsonl"
    original = path.read_bytes()
    assert gzip.decompress((learned/"trace.jsonl.gz").read_bytes())==original
    first = read(learned/"lineage.json")[0]["cell"]
    identity = first["cell_id"]
    with path.open("rb") as stream:
        assert query(learned, "cell", identity)==list(scan(stream, identity))
    block = query(learned, "experience", first["fit_experiences"][0])[0]["evidence"]
    data = collect(block["environment"], block["variant"], block["seed"],
                   block["ids"][0].rsplit("/",1)[0], block["count"]//32)
    with np.load(learned/"evidence"/block["path"]) as saved:
        for actual, name in zip(data.arrays(), ("history","action","next_observation"), strict=True):
            np.testing.assert_array_equal(actual,saved[name])
    assert path.read_bytes()==original


def test_mechanical_prediction_is_separate_from_functional_errors(learned):
    raw = read(learned/"functional.json")
    assert raw and max(r["mechanical_max"] for r in raw)<2e-6
    predictions = {r["id"]:r for variant in (0,1)
                   for r in read(learned/f"functional_preregistered_{variant}.json")}
    assert predictions.keys()=={r["id"] for r in raw}
    assert all("observed_action_delta" not in r for r in predictions.values())
    for row in raw:
        assert row["actions"]==predictions[row["id"]]["actions"]
    assert any(np.linalg.norm(np.asarray(r["functional_pred"])-r["observed_action_delta"])>.01 for r in raw)
    diagnostics = read(learned/"diagnostics.json")
    assert diagnostics and diagnostics[0]["birth_version"]<diagnostics[0]["live_version"]
    assert "birth/original/birth" in diagnostics[0]["conditions"][0]["metrics"]
    assert "live/refit/live" in diagnostics[0]["conditions"][0]["metrics"]


def test_snapshot_lineage_and_atomic_retirement_guard(learned):
    saved = load_checkpoint(learned/"checkpoint.pt", "cpu")
    bank = saved["banks"]["full"]
    cell = next(iter(bank.live.values()))
    original = bank.snapshot(cell.identity, 1)
    before = dict(bank.live)
    frame = bank.birth[(cell.identity, cell.revision)]
    with pytest.raises(ValueError, match="Revision out of order"):
        bank.publish_candidate(Candidate("REVISE", (cell,), (replace(cell, revision=99),)), frame)
    assert bank.live==before
    with pytest.raises(ValueError, match="protected"):
        bank.publish_candidate(Candidate("RETIRE", (cell,), ()), frame)
    assert bank.live==before

    # Transaction integrity exercised on coefficients fitted to actual model
    # residuals. Whether each edit passes its evidence gate is measured separately.
    fit = saved["fit"]
    x,a,y = fit.arrays()
    model = WorldModel("cpu")
    model.restore(saved["model"])
    eligible = np.flatnonzero(cell.score(key(x), a)>0)
    assert len(eligible)>=16
    groups = np.array_split(eligible,2)
    residual = y-model.predict(x,a)[0]
    fit_cell = lambda rows: Discovery(Gate())._fit(bank.allocate(),1,cell.action,cell.center,cell.radius,
                                                  key(x)[rows],residual[rows],[fit.ids[i] for i in rows])
    children = tuple(fit_cell(g) for g in groups)
    assert set(children[0].evidence).isdisjoint(children[1].evidence)
    bank.publish_candidate(Candidate("SPLIT", (cell,), children), frame)
    assert bank.snapshot(cell.identity,1) is original
    assert all(bank.lineage[(c.identity,1)]==((cell.identity,cell.revision),) for c in children)
    merged = fit_cell(eligible)
    bank.publish_candidate(Candidate("MERGE", tuple(bank.live[c.identity] for c in children), (merged,)), frame)
    assert bank.lineage[(merged.identity,1)]==tuple((c.identity,1) for c in children)
    assert all(bank.snapshot(c.identity,1).evidence==c.evidence for c in children)


def test_overlap_is_rejected_and_hold_does_not_route(learned):
    saved = load_checkpoint(learned/"checkpoint.pt", "cpu")
    bank = saved["banks"]["full"]
    cell = next(iter(bank.live.values()))
    model = WorldModel("cpu")
    fit = saved["fit"]
    candidate = Candidate("CREATE", (), (replace(cell, identity=1234, revision=1),))
    with pytest.raises(ValueError, match="overlaps"):
        assess(model, bank, {"near": fit}, list(bank.live.values()), candidate)
    assert 1234 not in bank.live
    x,a,_ = fit.arrays()
    assert 1234 not in bank.route(x,a,model.predict(x,a)[0])[1]


def test_world_families_and_oracle_are_evaluator_only():
    check = shared_probe(7789)
    assert all(r["max_abs"]<1e-12 for k,r in check.items() if k.endswith("/0"))
    assert all(r["mean_abs"]>.10 for k,r in check.items() if k.endswith("/1"))
    sim = world("E2", 8831)
    cases = []
    for _ in range(16):
        observation = sim.reset()
        assert observation.shape==(6,) and observation.dtype==np.float32
        cases.append(not any(ok for _,ok in oracle_branches(sim,1,1.2,.18))
                     and any(ok for _,ok in oracle_branches(sim,2,1.2,.18)))
    assert sum(cases)>=8
    data = collect("E3", 0, 77, "train", 1)
    x,a,y = data.arrays()
    assert x.shape==(32,28) and y.shape==(32,6) and a.shape==(32,)
    assert set(vars(data))=={"x","a","y","ids"}


def test_exact_resume(learned, tmp_path):
    config = Config("E0", 137, 2101, 2)
    assert confirm(config,tmp_path,"cpu",stop_at=1) is None
    resumed = confirm(config,tmp_path,"cpu",resume=True)
    assert resumed["final"]==read(learned/"result.json")["final"]
    for name in ("trace.jsonl","decisions.json","diagnostics.json","functional.json"):
        assert (learned/name).read_bytes()==(tmp_path/name).read_bytes()


@pytest.mark.skipif(os.environ.get("ORIGIN_CUDA_TEST")!="1" or not torch.cuda.is_available(),
                    reason="Requires CUDA worker")
def test_cpu_cuda_cpu_weights_and_adam(learned):
    x,a,y = collect("E0",0,8987,"portable",1).arrays()
    checkpoint = learned/"checkpoint.pt"
    cpu, cuda = WorldModel("cpu"), WorldModel("cuda:0")
    restore_portable(cpu, checkpoint)
    restore_portable(cuda, checkpoint)
    cpu_step = next(iter(cpu.optimizer.state.values()))["step"]
    cuda_step = next(iter(cuda.optimizer.state.values()))["step"]
    assert cpu_step.data_ptr() != cuda_step.data_ptr()
    np.testing.assert_allclose(cpu.predict(x,a)[0], cuda.predict(x,a)[0], atol=2e-6)
    cpu.train_batch(x,a,y)
    assert float(cpu_step)==float(cuda_step)+1
    cuda.train_batch(x,a,y)
    assert float(cpu_step)==float(cuda_step)
    returned = WorldModel("cpu")
    returned.restore(cuda.state())
    np.testing.assert_allclose(cpu.predict(x,a)[0], returned.predict(x,a)[0], atol=2e-5)
    assert returned.updates==cpu.updates

