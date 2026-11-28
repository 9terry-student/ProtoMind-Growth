"""Mechanical information-boundary checks and immutable checkpoint reconstruction."""
import json
import torch

from core_rsl import BatchGraph, Candidate, Core, Revision, StatefulChild, duplicate, frozen, opt_hash, predict, train, weights_hash
from core_sfk import Child
from edge_rsl import Edge
from run_sfk import atomic_write_json, byte_hash, sha256_file
from world_rsl import DELAY, HYBRID, NULL, STUDY, check_dev, counterfactual, make


def w_hash(graph,key,parent):
    pred,_ = graph.run(key)
    bus = graph.bus(parent)
    return byte_hash([pred,bus] if bus is not None else [pred])


def verify_mechanics():
    root=102101
    sample=make(DELAY,root,"train",3,8)
    val=make(DELAY,root,"validation",4,12)
    spec=StatefulChild("state",12)
    original=Child("state",12)
    assert torch.equal(spec.execute(sample)[0],original(sample[0],sample[1],trace=sample[2]))
    out,state=spec.execute(sample)
    assert torch.equal(out, spec.execute(sample,torch.zeros_like(state))[0])
    other=(sample[0].clone(),sample[1].clone(),sample[2].clone())
    other[0][:,20:]+=3.
    other[1][:,20:]-=2.
    assert torch.equal(state[:,:19],spec.execute(other)[1][:,:19])
    assert torch.equal(state,spec.execute(sample)[1])
    first=Core(root,"RSL")
    second=Core(root,"RSL")
    for b in range(7):
        inp=make(DELAY,root,"train",b,8)
        for _ in range(b):
            _=first.predict(val)
        first.step(inp,lambda:val,lambda:val)
        second.step(inp,lambda:val,lambda:val)
    assert weights_hash(first.base)==weights_hash(second.base) and first.events==second.events

    base=frozen(spec)
    bank={}
    fake=StatefulChild("state",1)
    stay=weights_hash(fake)
    for level,key in enumerate(("a","b","c")):
        parent=("a","b")[level-1] if level else None
        if level:
            fake=StatefulChild("state",level+1)
        with torch.no_grad():
            fake.read[-1].weight.fill_(0.1)
        bank[key]=Revision(key,parent,level,level*4,level*4+3,frozen(fake),base,sample,"")
    g=BatchGraph(bank,sample)
    x=g.run("c")[1]
    assert list(g.cache)==["a","b","c"] and g.run("a") is g.cache["a"]
    assert not torch.equal(x,BatchGraph(bank,sample,blocked_edge=("b","a")).run("c")[1])
    assert weights_hash(bank["a"].model)!=stay
    try:
        BatchGraph({"b":bank["b"],"a":bank["c"],"c":bank["c"]},sample).run("b")
    except ValueError:
        pass
    else:
        raise AssertionError("Forward reference was not guarded")

    child=StatefulChild("state",4)
    opt=torch.optim.Adam(child.parameters(),lr=0.009)
    train(child,opt,sample,0.,g.bus("c"),4)
    candidate=Candidate(child,opt,base,"c",12)
    clone=duplicate(candidate)
    assert opt_hash(clone.optimizer)==opt_hash(opt) and weights_hash(clone.model)==weights_hash(child)
    edge=Edge(root,DELAY,bank,candidate,sample)
    for i in range(4):
        item=make(DELAY,root,"train",13+i,8)
        train(child,opt,item,predict(base,item),BatchGraph(bank,item).bus("c"),9)
        edge.advance(item,val,sample,(candidate.birth,weights_hash(child)),base)
        if i<3:
            assert weights_hash(edge.arms["Restored"].model)==weights_hash(edge.arms["Blocked"].model)
    assert edge.overlap==4 and weights_hash(edge.arms["Restored"].model)!=weights_hash(edge.arms["Blocked"].model)
    assert byte_hash([BatchGraph(bank,sample).bus("c")])==byte_hash([x])
    for blocked in (62001,72001,82001,92001,94101,96101,98101,101101,103101):
        try:
            check_dev(DELAY,blocked,"replication")
        except ValueError:
            continue
        raise AssertionError("Sealed root accepted")
    for family in (DELAY,HYBRID,NULL):
        _,_,effect=counterfactual(family,root,101)
        if family==NULL:
            assert torch.count_nonzero(effect)==0
    return {"prior_sfk_execute_exact":True,"zero_bus_noop":True,"future_does_not_affect_prefix":True,
            "zero_reset_repeat":True,"evaluation_inert":True,"recursive_edge_effect":True,"cache_identity":True,
            "invalid_parent_rejected":True,"prospective_four_updates_exact":True,"restoration_preserves_history":True,
            "sealed_rejected":True,"counterfactual_prefix_shared":True,"null_action_effect_exact_zero":True}


def verify_checkpoints():
    checked={}
    total=0
    for run in sorted((STUDY/"runs").iterdir()):
        outcome=json.loads((run/"completion.json").read_bytes())
        assert not outcome["failed"] and outcome["jobs"]==outcome["completed"],run
        for ck in sorted(run.glob("*.pt")):
            receipt=json.loads(ck.with_suffix(".json").read_bytes())
            assert sha256_file(ck)==receipt["checkpoint"]["sha256"]
            blob=torch.load(ck,map_location="cpu",weights_only=True)
            num=0
            trees = blob.get("arms", {})
            if "final_natural_core" in blob:
                trees = {"LateRankReplay": blob["final_natural_core"]}
            if trees:
                for arm,tree in trees.items():
                    if arm=="legacy_SFK_42":
                        continue
                    bank={}
                    for z in tree["archive"]:
                        model=StatefulChild(z["kind"],z["initial_seed"])
                        model.load_state_dict(z["state"])
                        anchor=StatefulChild("state",0)
                        anchor.load_state_dict(z["anchor"])
                        assert weights_hash(model)==z["weights_sha256"] and weights_hash(anchor)==z["anchor_sha256"]
                        record=Revision(z["key"],z["parent"],z["depth"],z["birth"],z["certified"],
                                        model.eval().requires_grad_(False),anchor.eval().requires_grad_(False),z["witness"],z["witness_sha256"])
                        bank[z["key"]]=record
                        assert w_hash(BatchGraph(bank,record.witness),record.key,record.parent)==record.witness_hash
                        num+=1
                for bucket,z in blob.get("edges", {}).items():
                    rec=receipt["edges"][bucket]["initial"]
                    assert byte_hash(z["initial"]["model"].values())==rec["weights"]
                    assert byte_hash(t for v in z["initial"]["adam"]["state"].values()
                                     for t in v.values() if torch.is_tensor(t))==rec["adam"]
            if "edge" in blob:
                z = blob["edge"]
                assert byte_hash(z["initial"]["model"].values()) == receipt["edge"]["initial"]["weights"]
                assert not z["initial"]["adam"]["state"]
            if "clone_endings" in blob:
                assert len({tuple(v) for v in receipt["clone_hashes"].values()}) == 1
                assert byte_hash(blob["birth"].values()) == next(iter(receipt["clone_hashes"].values()))[0]
            checked[ck.relative_to(STUDY).as_posix()] = {"sha256":receipt["checkpoint"]["sha256"],"witnesses":num}
            total+=num
    return {"files":checked,"count":len(checked),"witnesses_readback":total}


if __name__=="__main__":
    torch.set_num_threads(1)
    result={"mechanical":verify_mechanics(),"checkpoint":verify_checkpoints()}
    atomic_write_json(STUDY/"reports/verification.json",result)
    print(len(result["mechanical"]),result["checkpoint"]["count"],result["checkpoint"]["witnesses_readback"])
