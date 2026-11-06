"""Contracts for native replay, numeric alignment and independently budgeted Hold."""
from copy import deepcopy
import gzip
import json
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from track_b_origin.concepts import Cell, Gate
from track_b_origin.world_model import WorldModel
from track_b_v03.lifecycle import Candidate
from track_b_v03.portable import restore_portable
from track_b_v03.worlds import collect

from track_b_v04.adaptive import collect_validation
from track_b_v04.alignment import Alignment, geometry, learn
from track_b_v04.decision import frame_evaluation, gate_margins, measure, route, verdict
from track_b_v04.experiment import Config, run, weights
from track_b_v04.representations import StableBank, fit_representation, latent_basis
from track_b_v04.sensor_env import collect_sensor


def sample():
    data = collect("E2",0,123,"fit",2)
    x, a, y = data.arrays()
    from track_b_origin.representation import key
    cell = Cell(1,1,int(a[0]),key(x)[0],5.,np.zeros((13,6)),tuple(data.ids[:24]))
    return data, cell


def test_native_tie_and_gate_boundary():
    data, cell = sample()
    x,a,y = data.arrays()
    duplicate = Cell(2,1,cell.action,cell.center,cell.radius,cell.coefficients,cell.evidence)
    pred, routed, scores, delta = route(torch.tensor(x),torch.tensor(a),torch.tensor(y),(cell,duplicate))
    assert np.array_equal(scores[:,0],scores[:,1])
    assert np.all(routed[a==cell.action].numpy()==1)
    assert torch.equal(pred,torch.tensor(y)+delta)
    near = dict(support=6,local_gain=.035,local_before=1.,before=1.,after=.97,removed=1.)
    margins = gate_margins({"near":near},Gate(),Candidate("CREATE",(),(cell,)))
    assert verdict(margins)=="REJECT"
    assert verdict(margins,1e-5,True)=="HOLD"
    assert verdict(margins,perturb=1e-7)=="APPROVE"


def test_read_only_anchor_and_reference_version():
    data, cell = sample()
    model = WorldModel("cpu")
    bank = StableBank()
    assert not bank.live and not bank.snapshots
    basis, explained = latent_basis(data.arrays()[0],data.arrays()[2])
    assert basis.shape==(6,4) and 0<explained<=1
    original = fit_representation(Candidate("CREATE",(),(cell,)),bank,model,data,"combined",basis,Gate())
    bank.publish_candidate(original,{"version":0})
    before = bank.live[1]
    model.train_batch(*data.arrays())
    new = Cell(1,2,cell.action,cell.center,cell.radius,cell.coefficients,cell.evidence)
    revision = fit_representation(Candidate("REVISE",(before,),(new,)),bank,model,data,"combined",basis,Gate())
    bank.publish_candidate(revision,{"version":1})
    assert before.anchor_version==bank.live[1].anchor_version==0
    np.testing.assert_array_equal(before.reference,bank.live[1].reference)
    with pytest.raises(ValueError):
        before.reference[0,0]=9
    bank.protected.add((1,1))
    with pytest.raises(ValueError,match="protected"):
        bank.publish_candidate(Candidate("RETIRE",(bank.live[1],),()),{"version":1})


def test_frozen_and_reserved_rows():
    data, cell = sample()
    model = WorldModel("cpu")
    c = Candidate("CREATE",(),(cell,))
    hold = collect("E2",0,343,"hold",2)
    frame = dict(weights=weights(model),splits={"near":hold},before=(),candidates=[c],protected=())
    a,_ = frame_evaluation("cpu",frame,Gate())
    b,_ = frame_evaluation("cpu",frame,Gate())
    for stage in a[0]["stages"]["near"]:
        np.testing.assert_array_equal(a[0]["stages"]["near"][stage],b[0]["stages"]["near"][stage])
    with pytest.raises(ValueError,match="independent"):
        measure(model.net,{"near":data},(),c)
    with pytest.raises(ValueError,match="independent"):
        measure(model.net,{"near":hold,"past":hold},(),c)


def test_sequential_disjoint_acquisition_and_budget():
    torch.set_num_threads(1)
    data, cell = sample()
    model, bank = WorldModel("cpu"), StableBank()
    used = set()
    def archive(_tag, block, _seed, _role, _variant):
        assert used.isdisjoint(block.ids)
        used.update(block.ids)
    r = collect_validation(Config("E2",111,123),model,bank,(),Candidate("CREATE",(),(cell,)),
                           0,432,"test",set(data.ids),archive,True)
    assert r["actions"]==len(used)
    assert r["actions"] in (48,96,192)
    assert [s["blocks"] for s in r["stages"]]==[1,2,4][:len(r["stages"])]
    assert r["stages"][0]["decision"]!="APPROVE"


def test_unpaired_numeric_alignment_and_collapse():
    source = collect_sensor("E2",11,"source",24)
    target = collect_sensor("E4",77,"target",24)
    hold = collect_sensor("E4",99,"heldout",12)
    negative = collect_sensor("E4-Negative",99,"negative",12)
    assert set(vars(target))==set(vars(source))
    mapping = learn(source,target)
    assert geometry(mapping,hold)["nondegenerate"]
    assert not geometry(Alignment(np.zeros((6,6)),np.zeros(6)),hold)["nondegenerate"]
    x,a,y = hold.arrays()
    xn,an,yn = negative.arrays()
    assert np.array_equal(a,an)
    assert not np.array_equal(y,yn)
    # Alignment is fit from opaque numeric arrays, independent of simulator internals.
    class NumericOnly:
        def __init__(self, evidence):
            self.values = evidence.arrays()
        def arrays(self):
            return self.values
    np.testing.assert_array_equal(learn(NumericOnly(source),NumericOnly(target)).matrix,mapping.matrix)
    np.testing.assert_allclose(mapping.outcomes(mapping.histories(x)[:,:6]),x[:,:6],atol=3e-7)
    assert not np.allclose(mapping.histories(xn),xn)


def resume_case(tmp_path, device):
    config = Config("E0",137,2101,3,shadow=True)
    one,two = tmp_path/"unbroken",tmp_path/"resumed"
    run(config,one,device)
    run(config,two,device,stop_at=1)
    run(config,two,device,resume=True)
    for name in ("decisions.json","lineage.json","trace.jsonl"):
        assert (one/name).read_bytes()==(two/name).read_bytes()
    with gzip.open(two/"trace.jsonl.gz","rb") as zipped:
        assert zipped.read()==(two/"trace.jsonl").read_bytes()
    index = json.loads((two/"trace_index.json").read_text())
    assert any(key.startswith("residual/") for key in index)
    assert json.loads((two/"result.json").read_text())["initial_cells"]==0


def test_cpu_repeat_and_resume(tmp_path):
    resume_case(tmp_path,"cpu")


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_cuda_repeat_resume_and_optimizer_ownership(tmp_path):
    torch.set_num_threads(1)
    resume_case(tmp_path,"cuda:0")
    checkpoint = tmp_path/"resumed"/"checkpoint.pt"
    a,b,c = WorldModel("cuda:0"),WorldModel("cuda:0"),WorldModel("cpu")
    for m in (a,b,c):
        restore_portable(m,checkpoint)
    before = deepcopy(b.optimizer.state_dict())
    data,_ = sample()
    a.train_batch(*data.arrays())
    for key, slots in before["state"].items():
        for name,value in slots.items():
            assert torch.equal(b.optimizer.state_dict()["state"][key][name],value)
            assert torch.equal(c.optimizer.state_dict()["state"][key][name],value.cpu())
    x,act,_=data.arrays()
    np.testing.assert_allclose(b.predict(x,act)[0],c.predict(x,act)[0],atol=1e-6,rtol=1e-6)
