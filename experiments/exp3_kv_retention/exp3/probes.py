"""Diagnostic continuations, with a supplied pre-root or donor-aligned prefix."""
import torch
from transformers import DynamicCache

from .engine import MAIN, amount, clock, decode, keep_question, pad, peak, prefill, select, step, tensor
from .instances import RID


def prefix(ins, k):
    return ins.prompt_ids + ins.cot_ids[:ins.prefix_len(k)]


def layer_selected(group, l, depth):
    """Layer filter of an intervention name's group: early/middle/late thirds, `L<a>-<b>`, or every layer."""
    if group in ("early", "middle", "late"):
        return ("early", "middle", "late")[3*l//depth] == group
    if group.startswith("L"):
        lo, hi = map(int, group[1:].split("-"))
        return lo <= l <= hi
    return True


def layout(ins, k, name):
    kept = keep_question(name, ins.q_owner, k)
    for j in range(k):
        lo, hi = ins.step_tok[j]
        ix = select(name, ins.cot_role[lo:hi], ins.id, j)
        kept.extend(i in ix for i in range(hi-lo))
    return kept


def mask_batch(model, tok, entries, conditions, suite):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = clock()
    seqs, cases, indices, masks, patches = [], [], [], [], []
    for ins, other, family in entries:
        k = family["j"]+1 if family else ins.n_steps-1
        assert 0 < k < ins.n_steps
        seq = prefix(ins, k)
        idx = len(seqs)
        seqs.append(seq)
        if family:
            donor = prefix(other, k)
            lo, hi = ins.step_tok[k-1]
            cols = [len(ins.prompt_ids)+i for i in range(lo,hi) if ins.cot_role[i] == RID["RES"]]
            assert len(seq) == len(donor) and len(ins.prompt_ids) == len(other.prompt_ids)
            assert ins.cot_role[:hi] == other.cot_role[:other.prefix_len(k)]
            assert tok.decode([donor[i] for i in cols]).strip() == str(other.rec["steps"][k-1]["r"])
            seqs.append(donor)
        for name in conditions:
            policy = "CI" if name == "HCI" else name if name in MAIN else "A"
            visibility = layout(ins, k, policy)
            case = dict(ins=ins, done=k, suite=suite, name=name, total=ins.prefix_len(k),
                        kept=sum(visibility[len(ins.prompt_ids):]), removed_q=visibility[:len(ins.prompt_ids)].count(False))
            if family:
                case["family"] = family
                if name not in MAIN:
                    patches.append((len(cases), idx+1, [j-len(seq) for j in cols], name))
            indices.append(idx)
            masks.append(visibility)
            cases.append(case)
    base, _, _ = prefill(model, tok, seqs)
    t1 = clock()
    ids = tensor(indices, model)
    cache = DynamicCache(((l.keys.index_select(0, ids), l.values.index_select(0, ids)) for l in base.layers))
    for l, layer in enumerate(cache.layers):
        for index, other, cols, name in patches:
            kind, _, group = name.partition(":")
            if not layer_selected(group, l, len(cache.layers)):
                continue
            heads = slice(None)
            if group.startswith("head"):
                h = int(group[4:])
                assert h < layer.keys.shape[1]
                heads = slice(h, h+1)
            elif group in ("even","odd"):
                heads = slice(int(group == "odd"), None, 2)
            assert kind in ("H","HCI","key","value","restore")
            for attr, component in (("keys","key"),("values","value")):
                if kind in ("key","value") and component != kind:
                    continue
                src, dst = getattr(base.layers[l], attr), getattr(layer, attr)
                dst[index, heads, cols, :] = src[other, heads, cols, :]
                if kind == "restore":
                    dst[index, heads, cols, :] = src[indices[index], heads, cols, :]
    del base
    valid = tensor(pad(masks, 0), model)
    positions = [len(seqs[i]) for i in indices]
    return continuation(model, tok, cases, cache, valid, positions, t0, t1, 1)


def continuation(model, tok, cases, cache, valid, positions, t0, t1, prefill_count):
    t2 = clock()
    cue_ids = []
    for c in cases:
        ins = c["ins"]
        a = ins.prefix_len(c["done"])
        assert ins.cot_role[a] == RID["ORD"]
        cue_ids.append(ins.cot_ids[a])
        c["cue"] = tok.decode([cue_ids[-1]])
    size = amount(cache)
    column = size // (len(cases)*cache.get_seq_length())
    valid = torch.cat([valid, torch.ones_like(valid[:, :1])], dim=1)
    t3 = clock()
    logits = step(model, cache, valid, positions, cue_ids)
    t4 = clock()
    for case, p, n in zip(cases, positions, valid.sum(1).tolist()):
        case.update(visible_bytes=(n-1)*column, next_pos=p, kv_bytes=size//len(cases))
    top = logits.argmax(-1).tolist()
    checks = []
    for i, c in enumerate(cases):
        if c["name"] == "restore":
            a, = [j for j, x in enumerate(cases) if x["ins"] == c["ins"] and x["name"] == "A"]
            checks.append(float((logits[i]-logits[a]).abs().max()))
            assert top[i] == top[a]
    rows, timeinfo = decode(model, tok, cases, cache, valid, logits, [p+1 for p in positions], 144)
    for row, case in zip(rows, cases):
        for key in ("visible_bytes","next_pos","kv_bytes"):
            row[key] = case[key]
        row["effective_forwards"] = prefill_count+row["generated"]
    timeinfo.update(prefill_s=t1-t0, branch_s=t2-t1, cue_setup_s=t3-t2, cue_s=t4-t3, restore_max=checks,
                    prefill_forwards=prefill_count, e2e_s=t4-t0+timeinfo["decode_s"], **peak())
    return rows, timeinfo


def pack(model, cache, mask, compact, lengths):
    indices = [m.nonzero().flatten() for m in mask]
    width = max(map(len, indices))
    valid = tensor(pad([[1]*len(ix) for ix in indices], 0), model)
    gather = torch.stack([torch.nn.functional.pad(ix, (width-len(ix),0)) for ix in indices])
    if compact:
        delta = (valid.cumsum(-1)-1) - (gather-(mask.shape[1]-tensor(lengths,model))[:,None])
        assert model.config.rope_parameters["rope_type"] == "default"
        cos, sin = model.model.rotary_emb(cache.layers[0].keys.float(), delta)
    for layer in cache.layers:
        ix = gather[:,None,:,None].expand(-1,layer.keys.size(1),-1,layer.keys.size(-1))
        keys = layer.keys.gather(2,ix)
        layer.values = layer.values.gather(2,ix)
        if compact:
            x, y = keys.float().chunk(2,dim=-1)
            keys = (keys.float()*cos[:,None] + torch.cat([-y,x],dim=-1)*sin[:,None]).to(keys.dtype)
        layer.keys = keys
    return valid


def physical(model, tok, instances, name):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = clock()
    cases, seqs, masks = [], [], []
    for ins in instances:
        k = ins.n_steps-1
        seq = prefix(ins,k)
        mask = layout(ins,k,"B" if name in ("crop","question") else "C" if name != "A" else "A")
        if name in ("recompute","question","gold") or name.startswith("graft:"):
            if name == "gold":
                numbers = [str(s["r"]) for s in ins.rec["steps"][:k]]
                seq = ins.prompt_ids + tok.encode(" ".join(numbers), add_special_tokens=False)
            else:
                seq = [a for a,b in zip(seq,mask) if b]
        cases.append(dict(ins=ins, done=k, suite="physical", name=name, total=ins.prefix_len(k),
                          kept=len(seq)-len(ins.prompt_ids) if name == "gold" else sum(mask[len(ins.prompt_ids):])))
        seqs.append(seq)
        masks.append(mask)
    cache, valid, _ = prefill(model,tok,seqs)
    prefill_count = 1
    t1 = clock()
    positions = list(map(len,seqs))
    if name in ("C","delete","rephase"):
        valid = tensor(pad(masks,0),model)
        if name != "C":
            valid = pack(model,cache,valid,name == "rephase",positions)
            if name == "rephase":
                positions = list(map(sum,masks))
    elif name == "crop":
        sizes = {x.prefix_len(x.n_steps-1) for x in instances}
        n, = sizes
        cache.crop(-n)
        valid = valid[:,:-n]
        positions = [p-n for p in positions]
    elif name.startswith("graft:"):
        # Same tokens and positions as recompute; chosen K/V of the retained CoT columns come from the
        # full-CoT cache, re-phased to the compact positions.
        _, part, group = name.split(":")
        full_seqs = [prefix(x, x.n_steps-1) for x in instances]
        full, _, _ = prefill(model,tok,full_seqs)
        prefill_count += 1
        t1 = clock()
        donor = pack(model,full,tensor(pad(masks,0),model),True,list(map(len,full_seqs)))
        assert torch.equal(donor, valid)
        for l, (dst, src) in enumerate(zip(cache.layers, full.layers)):
            if not layer_selected(group, l, len(cache.layers)):
                continue
            for row, case in enumerate(cases):
                n = case["kept"]
                if "K" in part:
                    dst.keys[row, :, -n:] = src.keys[row, :, -n:]
                if "V" in part:
                    dst.values[row, :, -n:] = src.values[row, :, -n:]
        del full
    else:
        assert name in ("A","recompute","question","gold")
    return continuation(model,tok,cases,cache,valid,positions,t0,t1,prefill_count)
