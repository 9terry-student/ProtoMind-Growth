import numpy as np
import torch
from .core import Core, inputs
from .evaluator import Server


def fixture(shift=0.):
    return [{"x":[float(i)/10,.2,.3,.4],"a":i%3,"y":[float(i%3)+shift,.1],"x_next":[.1,.2,.3,.4]} for i in range(12)]


def test_cow_preserves_other_output_and_changes_working_route():
    core=Core(18)
    core.train(fixture(),6)
    h=core.snapshot()["sha256"]
    trial=core.fork()
    assert trial.snapshot()["sha256"]==h
    before=trial.predict(fixture())[0]
    event=trial.revise(fixture(shift=4.),"cow",steps=4,oracle=[0])
    after=trial.predict(fixture())[0]
    assert event["slots"] and not np.array_equal(before[:,0],after[:,0])
    assert np.array_equal(before[:,1],after[:,1])
    assert core.snapshot()["sha256"]==h


def test_query_noise_is_keyed_not_ordered():
    world=Server()
    world.handle({"op":"open","family":"SWITCH","seed":271})
    def query(i):
        return world.handle({"op":"query","window":2,"repeat":0,"i":i,"n":18})
    a=query(2)
    query(3)
    assert query(2)==a


def test_exact_batched_flattening():
    core=Core(3)
    x=inputs(fixture())
    base=core.net(x,core.active)
    flat=core.net(x,core.active,flat=True)
    assert all(torch.allclose(a,b,rtol=1e-6,atol=1e-6) for a,b in zip(base,flat))

def test_repeat_noise_keeps_row_and_output_shape():
    core=Core(2)
    rows=fixture()
    core.train(rows,4)
    observed=[rows[i]|{"condition":i} for i in range(4) for _ in range(3)]
    core.calibrate(observed)
    means,noise,disagreement=core.uncertainty(rows)
    assert means.shape==noise.shape==disagreement.shape==(len(rows),2)

def test_query_mask_does_not_write_infinite_scores_into_evidence():
    from .core import canonical
    from .study import select
    core=Core(25)
    rows=fixture()
    core.train(rows,4)
    core.calibrate(rows)
    i,why=select(core,rows,{0},"ensemble")
    assert i!=0
    assert canonical(why)
