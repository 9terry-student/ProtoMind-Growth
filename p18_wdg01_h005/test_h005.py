from pathlib import Path
import ast

import numpy as np
import pytest
import torch

from .core import Core, Features, Ridge, TransferMap
from .evaluator import Session
from .study import Oracle, P, run_sources, target
from .world import World


def test_learner_cannot_import_private_simulator():
    for name in ("core.py","neural.py","study.py"):
        nodes=ast.walk(ast.parse(Path(__file__).with_name(name).read_bytes()))
        for n in nodes:
            if isinstance(n,ast.ImportFrom):
                assert not (n.module or "").endswith(("evaluator","world"))
            elif isinstance(n,ast.Import):
                assert all(not a.name.endswith(("evaluator","world")) for a in n.names)


def test_mapping_model_shapes_and_posterior():
    ridge=Ridge(Features(99))
    ridge.observe([[.2,.3,.4],2,[.8,-.1]])
    probs=TransferMap([ridge,ridge])
    assert probs.all([[1.,0.,0.]]).shape==(576,1,3,2)
    probs.add([[1.,0.,0.],0,[.2,-.2]])
    probs.fit()
    assert probs.prob.sum()==pytest.approx(1.0)
    assert np.isfinite(probs.prediction([[0,0,0]])[0]).all()


def test_variant_laws_and_scope():
    W=lambda family:World(11,family,"C",P["budget"])
    rng=np.random.default_rng(23)
    x=rng.uniform(-1.,1.,(70,3))
    w3,w4=W("W3"),W("W4")
    a,b=w3.response(x,alternate=False),w3.response(x,alternate=True)
    np.testing.assert_array_equal(a[:,0],b[:,0])
    assert np.mean((a[:,1]-b[:,1])**2)>.03
    np.testing.assert_array_equal(w4.response(x,0)[...,1],w4.response(x,18)[...,1])
    assert np.mean((w4.response(x,0)[...,0]-w4.response(x,18)[...,0])**2)>.03


def test_zero_shot_gate_prevents_intervention(tmp_path):
    s=Session(dict(seed=11,family="W1",stage="C",source_kind="related",config=P["budget"],path=str(tmp_path)))
    assert "holdout" in s.entry()
    with pytest.raises(ValueError,match="required target boundary"):
        s.menu()
    with pytest.raises(ValueError,match="before first"):
        s.passive()


def test_scoped_ablation_continuity(tmp_path):
    torch.set_num_threads(1)
    seed=86628
    with Oracle() as o:
        core,x,p,source=run_sources(o,tmp_path/"source",seed,"W1",181,"related",{})
        assert id(core)==core.token
        r=target(o,tmp_path/"full",core,seed,"W1","TRANSFER_FULL","related",{},181,source,x,p,
                 initial_trace=source["trace"])
    assert {v["runtime_token"] for v in r["lineage"]}=={core.token}
    assert r["evaluation"]["scores"]["18"]["selected"]==r["evaluation"]["scores"]["18"]["restore_channel_0"]
    assert r["evaluation"]["scores"]["18"]["selected"]["channels"][1]==r["evaluation"]["scores"]["18"]["block_channel_0"]["channels"][1]
    assert r["evaluation"]["meter"]["query_samples"]==18
    assert len(r["evaluation"]["goals"]["selected"])==16
    assert any(row["actions"]>1 for row in r["evaluation"]["goals"]["selected"])
