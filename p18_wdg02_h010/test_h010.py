from dataclasses import replace
import numpy as np
import pytest
from .core import Core


def observations(seed, n=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1,1,(n,4))
    return [{"x":v.tolist(),"a":i%3,"y":[float(v[0]+v[1]**2),float(v[2])],
             "x_next":(.7*v).tolist()} for i,v in enumerate(x)]


def test_sealed_restoration_and_tamper_rejection():
    core = Core(24)
    for stage in "AB":
        core.learn(stage,observations(15+ord(stage)))
    sealed=core.seal()
    recovered=Core.restore(sealed)
    assert recovered.seal()==sealed
    bad=core.seal()
    bad["state"]["blocked"].append("A.0")
    with pytest.raises(ValueError,match="hash"):
        Core.restore(bad)


def test_callable_parent_and_flattened_subexpression_agree():
    core=Core(14)
    for stage in "ABC":
        core.learn(stage,observations(19+ord(stage)))
    c=core.nodes["C.0"]
    # Contract fixture fixes coefficients solely to test evaluator wiring.
    core.nodes["C.0"]=replace(c, parents=("A.0","B.0"),coef=[0.]*(len(core.base(np.zeros((1,4)),[1])[0])+11))
    core.nodes["C.0"].coef[-1]=1.
    assert core.validate()["C.0"]>=1
    x=np.zeros((5,4)); a=np.arange(5)%3
    first=core.predict("C",x,a)
    assert np.array_equal(first,core.predict("C",x,a,flat=True))
    core.blocked.add("C.0")
    blocked=core.predict("C",x,a)
    assert np.all(blocked[:,0]==0)
    assert np.array_equal(blocked[:,1],first[:,1])
    core.blocked.remove("C.0")
    assert np.array_equal(first,core.predict("C",x,a))
    core.nodes["A.0"]=replace(core.nodes["A.0"],parents=("C.0",))
    with pytest.raises(ValueError,match="cycle"):
        core.validate()


def test_selective_revision_preserves_unrelated_node():
    core=Core(92)
    for stage in "ABCD":
        core.learn(stage,observations(21+ord(stage)))
    rows=observations(14)
    for row in rows:
        row["y"][0]+=4
    before=core.seal()
    record=core.selective_revision(rows,observations(18))
    after=core.seal()
    assert "C.0" in record["affected"]
    assert after["state"]["nodes"]["C.0"]["version"]==2
    assert before["state"]["nodes"]["A.0"]==after["state"]["nodes"]["A.0"]
    assert before["state"]["nodes"]["C.1"]==after["state"]["nodes"]["C.1"]
    assert core.failures
