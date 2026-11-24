import numpy as np
import pytest
from .core import Warm, Learner, canonical, digest, export, optimize_patch
from .evaluator import Server
from .study import pick


def fixture():
    rows=[{"x":[i/12.,-.3],"a":i%3,"y":[i/14.,.04*i],"x_next":[.2,.3]} for i in range(12)]
    cal=[rows[i]|{"id":i} for i in range(3) for _ in range(3)]
    return rows,cal


def test_seal_restore_replays_actual_history():
    rows,cal=fixture()
    warm=Warm.train(201,[rows[:4],rows[4:8],rows[8:]],cal,3)
    m=Learner(warm)
    initial=m.seal()
    for r in rows[:3]:
        m.update(r)
    restored=Learner.restore(warm,initial)
    for r in rows[:3]:
        restored.update(r)
    assert restored.seal()==m.seal()
    x=m.seal()
    x["model"]["rows"].clear()
    with pytest.raises(ValueError):
        Learner.restore(warm,x)


def test_common_rng_and_noise_differ_only_by_repetition():
    g=Server()
    g.dispatch({"op":"open","seed":20,"family":"NOISE"})
    q=lambda i,j:g.dispatch({"op":"query","id":i,"repeat":j})["observation"]
    first=q(4,0)
    q(5,1)
    assert q(4,0)==first
    assert q(4,1)!=first


def test_chooser_changes_legal_candidate_and_logs_finite_forecasts():
    rows,cal=fixture()
    warm=Warm.train(501,[rows[:4],rows[4:8],rows[8:]],cal,3)
    a=Learner(warm)
    i,x=pick(a,rows,[0],"full")
    assert i!=0 and canonical(x)
    assert len(x["forecasts"])==len(a.modes)
    a.update(rows[0])
    assert digest(a.seal()["model"])==a.seal()["sha256"]


def test_cow_copies_only_inferred_representation_block():
    import time
    rows,cal=fixture()
    warm=Warm.train(77,[rows[:4],rows[4:8],rows[8:]],cal,3)
    model,n,k,d=optimize_patch(warm,rows,3,time.process_time()+10,"COW_LEARNED")
    assert n==3 and k==np.argmax(d)
    a=export(warm.net); b=export(model)
    kept=[i for i in range(16) if not k*5<=i<k*5+5]
    assert all(a["net.2.weight"][i]==b["net.2.weight"][i] for i in kept)
    assert a["step.weight"]==b["step.weight"]
