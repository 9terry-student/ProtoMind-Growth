"""Cloud driver. Each completed batch is a recoverable paired block."""
import json
from pathlib import Path

import torch

from .engine import MAIN, clock, online_batch, prefill, step, tensor, amount
from .instances import Instance
from .probes import mask_batch, physical, layout, pack, prefix
from .stats import summarize


def read(split):
    source = Path(__file__).resolve().parents[1] / "data" / (split + ".jsonl")
    return [json.loads(line) for line in source.read_text().splitlines()]


def balanced(split, levels, count, relation=None):
    rows = read(split)
    if relation:
        rows = [r for r in rows if r["relation"] == relation]
    return [r for level in levels for r in [x for x in rows if x["level"] == level][:count]]


def verify(model, tok, ins):
    k = ins.n_steps-1
    x = prefix(ins,k)
    cue = ins.cot_ids[ins.prefix_len(k)]
    cache, all_mask, _ = prefill(model,tok,[x])
    size = amount(cache)
    shapes = [list(layer.keys.shape) for layer in cache.layers]
    assert len(shapes) == model.config.num_hidden_layers
    assert all(s == [1, model.config.num_key_value_heads, len(x), model.config.head_dim] for s in shapes)
    def query(mask, pos):
        attn = torch.cat([mask,torch.ones_like(mask[:,:1])],1)
        before = cache.get_seq_length()
        y = step(model,cache,attn,[pos],[cue])
        cache.crop(-1)
        assert cache.get_seq_length() == before and torch.isfinite(y).all()
        return y
    full = model(tensor([x+[cue]],model),use_cache=False,logits_to_keep=1).logits[:,-1].float()
    a = query(all_mask,len(x))
    b = query(all_mask.clone(),len(x))
    assert torch.equal(a,b)
    valid = tensor([layout(ins,k,"C")],model)
    c = query(valid,len(x))
    compact = pack(model,cache,valid,False,[len(x)])
    d = query(compact,len(x))
    assert amount(cache) < size
    return dict(id=ins.id, mask_noop_max=float((a-b).abs().max()),
                restore_vs_full_max=float((a-full).abs().max()), c_delete_max=float((c-d).abs().max()),
                top1=[int(v.argmax()) for v in (full,a,b,c,d)], original_bytes=size, physical_bytes=amount(cache),
                column_bytes=size//len(x), layers=shapes, next_pos=len(x), retained=valid.nonzero()[:,1].tolist(),
                query=tok.decode([cue]), predicted=tok.decode([int(c.argmax())]))


def run(model,tok,out,stage,info):
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    def ins(r):
        return Instance(r,tok,eos)
    raw = []
    checks = verify(model,tok,ins(balanced("dev",["L3"],1)[0]))
    (out/"control.json").write_text(json.dumps(checks))
    print("EXP3 control",checks["top1"],checks["c_delete_max"],flush=True)
    def batch(name,fn,*args):
        t = clock()
        rows, costs = fn(model,tok,*args)
        with (out/"raw.jsonl").open("a") as f:
            for r in rows:
                r["batch"] = name
                f.write(json.dumps(r,allow_nan=False)+"\n")
        costs.update(batch=name,wall_s=clock()-t)
        with (out/"costs.jsonl").open("a") as f:
            f.write(json.dumps(costs)+"\n")
        raw.extend(rows)
        info["rows"] = len(raw)
        print("EXP3 batch",name,len(rows),round(costs["wall_s"],2),flush=True)
    def free(split,count,levels,policies,chunk):
        problems = [ins(r) for r in balanced(split,levels,count)]
        for i in range(0,len(problems),chunk):
            batch(f"{split}:free:{i}", online_batch,problems[i:i+chunk],policies)
    def cf(split,count,levels,policies,chunk,suite="cf"):
        pool = [r for relation in ("cf_value","same_value","diff_op") for r in balanced(split,levels,count,relation)]
        for i in range(0,len(pool),chunk):
            part = [(ins(f["recipient"]),ins(f["donor"]),f) for f in pool[i:i+chunk]]
            batch(f"{split}:{suite}:{i}",mask_batch,part,policies,suite)
    try:
        if stage == "screen":
            free("dev",1,["L2","L3","L4"],MAIN,3)
            cf("cf_dev",1,["L2"],MAIN+("H","HCI","restore"),3)
            xs = [ins(x) for x in balanced("dev",["L2","L3","L4"],3)]
            batch("dev:oracle", mask_batch,[(x,None,None) for x in xs],("A","B","C","D","K"),"oracle")
        elif stage == "physical":
            xs = [ins(x) for x in balanced("dev",["L2","L3","L4"],3)]
            for name in ("A","C","delete","rephase","recompute","gold","crop","question"):
                if name == "crop":
                    groups = {}
                    for x in xs:
                        groups.setdefault(x.prefix_len(x.n_steps-1),[]).append(x)
                    for n, items in groups.items():
                        batch(f"dev:crop:{n}",physical,items,name)
                else:
                    batch(f"dev:{name}",physical,xs,name)
        elif stage == "components":
            interventions = ("A","H","restore","key","value","H:early","H:middle","H:late","H:even","H:odd")
            heads = tuple(f"H:head{i}" for i in range(model.config.num_key_value_heads))
            cf("cf_dev",6,["L2","L3","L4"],interventions+heads,3,"components")
        elif stage == "followup":
            layers = ("A","restore","H","value:late","key:late","H:L0-18","H:L19-21","H:L22-24","H:L25-27")
            cf("cf_dev",6,["L2","L3","L4"],layers,3,"layers")
            xs = [ins(x) for x in balanced("test",["L2","L3","L4"],20)]
            for name in ("recompute","rephase","graft:KV:","graft:K:","graft:V:","graft:V:early",
                         "graft:V:middle","graft:V:late","graft:KV:late"):
                for i in range(0,len(xs),20):
                    batch(f"test:{name}:{i}",physical,xs[i:i+20],name)
        elif stage == "expand":
            free("test",50,["L1","L2","L3","L4"],MAIN,6)
            cf("cf_test",10,["L2","L3","L4"],MAIN+("H","HCI","restore"),3)
            xs = [ins(x) for x in balanced("test",["L2","L3","L4"],20)]
            for i in range(0,len(xs),6):
                batch(f"test:oracle:{i}",mask_batch,[(x,None,None) for x in xs[i:i+6]],
                      ("A","B","C","D","E","F42","G","I","K","CI"),"oracle")
            for name in ("A","C","delete","rephase","recompute","gold","question"):
                for i in range(0,len(xs),20):
                    batch(f"test:{name}:{i}",physical,xs[i:i+20],name)
            for split,levels in [("gen_negative",["L2","L3","L4"]),("gen_unseen_template",["L3","L4"]),
                                 ("gen_long",["L5"]),("test_s17",["L2","L3","L4"])]:
                free(split,10,levels,("A","B","C","D","G","K","CI"),6)
        else:
            raise ValueError(stage)
    finally:
        if raw:
            report(raw, out)


def report(raw, out):
    stats = summarize(raw)
    (out/"summary.json").write_text(json.dumps(stats,allow_nan=False))
    keys = ["n","accuracy","delta_pp","ci95_pp","paired_n","retention","step_rate","next_ok","answer_logp",
            "kept_rate","visible_bytes","generated","effective_forwards","cf_hit","consumed","seed_sd_pp"]
    with (out/"effects.tsv").open("w") as f:
        f.write("\t".join(["suite","split","stratum","condition",*keys])+"\n")
        for suite, splits in stats.items():
            for split, strata in splits.items():
                for stratum, conditions in strata.items():
                    for cond, values in conditions.items():
                        f.write("\t".join([suite,split,stratum,cond,*[str(values.get(k,"")) for k in keys]])+"\n")


def analyze(inputs, out):
    """Re-summarize completed raw rows; the source run's files are read, never rewritten."""
    for path in sorted(Path(inputs).rglob("raw.jsonl")):
        target = out/path.parent.name
        target.mkdir()
        report([json.loads(line) for line in path.read_text().splitlines()], target)
        print("EXP3 analysis", path, flush=True)
