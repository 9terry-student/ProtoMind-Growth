"""Qwen3 DynamicCache experiments. Positions count real input tokens, never visible keys."""
import hashlib
import math
import random
import re
import resource
import time

import torch

from .instances import ANS_RE, RID, line_roles, parse_step_line, token_role


MAIN = ("A", "B", "C", "D", "E", "F42", "F17", "F123", "G", "I", "J", "K", "CI")


def select(name, roles, uid, step):
    result = [i for i, r in enumerate(roles) if r == RID["RES"]]
    n = len(result)
    assert n and roles[-1] == RID["END"]
    all_ix = set(range(len(roles)))
    if name in ("A", "I", "J"):
        return all_ix
    if name == "B":
        return set()
    if name in ("C", "CI"):
        return set(result)
    if name == "D":
        return all_ix.difference(result)
    if name == "E":
        return {i for i, r in enumerate(roles) if r not in (RID["EXPL"], RID["ORD"])}
    if name.startswith("F"):
        seed = hashlib.sha256(f"{name}:{uid}:{step}".encode()).digest()
        return set(random.Random(seed).sample(range(len(roles)), n))
    if name == "G":
        return set(range(len(roles)-n, len(roles)))
    if name == "K":
        return set(result) | {i for i, r in enumerate(roles) if r == RID["END"]}
    raise ValueError(name)


def keep_question(name, owners, done):
    if name in ("I", "CI"):
        return [o < 0 or o >= done for o in owners]
    if name == "J":
        return [o < done for o in owners]
    return [True] * len(owners)


def tensor(x, model):
    return torch.tensor(x, device=model.device, dtype=torch.long)


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def pad(seqs, pad_id):
    width = max(map(len, seqs))
    return [[pad_id] * (width-len(x)) + x for x in seqs]


def prefill(model, tok, seqs):
    ids = tensor(pad(seqs, tok.pad_token_id), model)
    mask = tensor(pad([[1]*len(s) for s in seqs], 0), model)
    pos = (mask.cumsum(-1)-1).clamp_min(0)
    y = model(ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    return y.past_key_values, mask, y.logits[:, -1].float()


def amount(cache):
    return sum(t.numel()*t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))


def step(model, cache, mask, positions, tokens):
    assert mask.shape[1] == cache.get_seq_length()+1
    y = model(input_ids=tensor(tokens, model)[:, None], position_ids=tensor(positions, model)[:, None],
              attention_mask=mask, past_key_values=cache, use_cache=True)
    return y.logits[:, -1].float()


def line_annotation(tok, ids):
    pieces = [tok.decode([v]) for v in ids]
    text = "".join(pieces)
    chars = line_roles(text)
    if not chars:
        return None
    roles, i = [], 0
    for p in pieces:
        roles.append(token_role(chars, text, i, i+len(p)))
        i += len(p)
    assert i == len(chars)
    return roles


def answer_score(model, tok, cache, mask, texts, sequences, initial_width, positions, cases):
    # Replay the colon after masking the sampled answer, without branching the greedy path.
    scores = [None]*len(cases)
    marker = tok.encode("Answer:", add_special_tokens=False)
    seqs, active, starts = [], [], []
    for i, (s, text, case) in enumerate(zip(sequences, texts, cases)):
        if not re.search(r"(?:^|\n)Answer:", case.get("cue", "")+text):
            continue
        ends = [j for j in range(len(marker)-1, len(s)) if s[j-len(marker)+1:j+1] == marker]
        if not ends:
            continue
        j = ends[-1]
        gold = case["ins"].ans_ids
        assert gold[:len(marker)] == marker
        seqs.append(gold[len(marker)-1:])
        starts.append(j)
        active.append(i)
    if not active:
        return scores
    indices = tensor(active, model)
    cache.batch_select_indices(indices)
    mask = mask.index_select(0, indices)
    for row, j in enumerate(starts):
        mask[row, initial_width+j:] = 0
    labels = tensor(pad(seqs, tok.pad_token_id), model)
    valid = tensor(pad([[1]*len(x) for x in seqs], 0), model)
    pos = tensor([positions[i]+j for i, j in zip(active, starts)], model)[:, None]
    pos = pos+(valid.cumsum(-1)-1).clamp_min(0)
    y = model(input_ids=labels[:, :-1], position_ids=pos[:, :-1],
              attention_mask=torch.cat([mask, valid[:, :-1]], 1), past_key_values=cache, use_cache=True)
    logp = y.logits.float().log_softmax(-1).gather(-1, labels[:, 1:, None]).squeeze(-1)
    for i, score in zip(active, (logp*valid[:, :-1]).sum(1).tolist()):
        scores[i] = score
    return scores


def evaluate(case, generated, text, ended, score):
    ins, k = case["ins"], case["done"]
    r = ins.rec
    target = r["steps"][k:]
    lines = [line for line in (case.get("cue", "")+text).splitlines(keepends=True) if line.strip()]
    actual = [parse_step_line(line) for line in lines]
    gold = [(s["x"], s["op"], s["y"], s["r"]) for s in target]
    ok = [i < len(actual) and actual[i] == t for i, t in enumerate(gold)]
    m = ANS_RE.search(case.get("cue", "")+text)
    pred = int(m[1]) if m and ended else None
    bad = ("length" if not ended else "format" if not m else "wrong_answer" if pred != r["answer"]
           else "trace_mismatch" if not all(ok) else None)
    nxt = 0 if k else 1
    finite = score is None or math.isfinite(score)
    result = dict(id=ins.id, split=r["split"], level=r["level"], suite=case["suite"],
                  condition=case["name"], expr=r["expr"], output=text, cue=case.get("cue", ""),
                  pred=pred, gold=r["answer"], correct=pred == r["answer"],
                  answer_logp=score if finite else None, answer_logp_nonfinite=not finite,
                  failure=bad, steps_ok=sum(ok), n_steps=len(ok), next_ok=ok[nxt] if nxt < len(ok) else None,
                  intermediate_ok=sum(ok[:-1]), intermediate_n=len(ok)-1, generated=len(generated),
                  kept=case["kept"], total=case["total"], removed_q=case.get("removed_q", 0),
                  cuts=case.get("cuts", []), expected_cuts=ins.n_steps-1 if not k else 1,
                  unparsed_lines=case.get("unparsed", 0), untouched_ambiguous=ins.q_owner.count(-2),
                  flags=r["flags"], prefix_steps=k)
    if "family" in case:
        f = case["family"]
        c = f["next_consumer_step"]-k
        donor = f["donor"]["steps"][f["j"]]["r"]
        idx = 0 if target[c]["x_src"] == f"step:{f['j']}" else 2
        value = actual[c][idx] if c < len(actual) and actual[c] else None
        result.update(relation=f["relation"], cf_gold=f["answer_if_donor_value"],
                      cf_hit=pred == f["answer_if_donor_value"], consumed=value == donor,
                      consumed_value=value, donor=donor, source=r["steps"][f["j"]]["r"],
                      cf_changed=f["answer_if_donor_value"] != r["answer"])
    return result


def decode(model, tok, cases, cache, mask, logits, positions, limit, online=False):
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    n = len(cases)
    width = mask.size(1)
    sequences = [[] for _ in cases]
    starts, counts = [0]*n, [0]*n
    done = [False]*n
    overhead = 0.
    start = clock()
    assert torch.isfinite(logits).all()
    for t in range(limit):
        chosen = logits.argmax(-1).tolist()
        active = [not end for end in done]
        updates = []
        for i, (token, case) in enumerate(zip(chosen, cases)):
            if done[i]:
                continue
            sequences[i].append(token)
            if token == eos:
                done[i] = True
                continue
            if online and counts[i] < case["ins"].n_steps-1 and tok.decode([token]).endswith("\n"):
                updates.append(i)
        if all(done) or t+1 == limit:
            break
        mask = torch.cat([mask, tensor(active, model)[:, None]], dim=1)
        logits = step(model, cache, mask, [p+t for p in positions], chosen)
        if updates:
            t0 = clock()
            for i in updates:
                case = cases[i]
                ins, name = case["ins"], case["name"]
                roles = line_annotation(tok, sequences[i][starts[i]:])
                if roles is None:
                    if tok.decode(sequences[i][starts[i]:]).strip():
                        case["unparsed"] = case.get("unparsed", 0) + 1
                    starts[i] = t+1
                    continue
                ix = select(name, roles, ins.id, counts[i])
                counts[i] += 1
                question = keep_question(name, ins.q_owner, 1 if name == "J" else counts[i])
                qslice = slice(width-len(question), width)
                mask[i, qslice] = tensor(question, model)
                mask[i, width+starts[i]:width+t+1] = tensor([j in ix for j in range(len(roles))], model)
                case["total"] += len(roles)
                case["kept"] += len(ix)
                case["removed_q"] = question.count(False)
                case["cuts"].append(dict(t=t, start=starts[i], keep=sorted(ix), q_hidden=case["removed_q"]))
                starts[i] = t+1
            overhead += clock()-t0
    elapsed = clock()-start
    assert torch.isfinite(logits).all()
    texts = [tok.decode(seq[:-1] if end else seq) for seq, end in zip(sequences, done)]
    size = amount(cache)
    scores = answer_score(model, tok, cache, mask, texts, sequences, width, positions, cases)
    rows = [evaluate(c, g, txt, end, lp) for c, g, txt, end, lp in zip(cases, sequences, texts, done, scores)]
    timing = dict(decode_s=elapsed, mask_update_s=overhead, decode_forwards=t,
                  batch_slots=n, end_cache_bytes=size, diagnostic_forwards=int(any(s is not None for s in scores)),
                  diagnostic_s=clock()-start-elapsed)
    return rows, timing


def peak():
    return dict(peak_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
                cpu_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def online_batch(model, tok, instances, conditions):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = clock()
    cache, mask, logits = prefill(model, tok, [x.prompt_ids for x in instances])
    slot = amount(cache)//mask.numel()
    t1 = clock()
    cases = [dict(ins=x, name=c, done=0, suite="free", kept=0, total=0, cuts=[])
             for x in instances for c in conditions]
    repeats = len(conditions)
    cache.batch_repeat_interleave(repeats)
    mask = mask.repeat_interleave(repeats, dim=0)
    logits = logits.repeat_interleave(repeats, dim=0)
    positions = [len(c["ins"].prompt_ids) for c in cases]
    t2 = clock()
    rows, timing = decode(model, tok, cases, cache, mask, logits, positions, 160, online=True)
    timing.update(prefill_s=t1-t0, branch_s=t2-t1, prefill_forwards=1, **peak())
    timing["e2e_s"] = t2-t0+timing["decode_s"]
    for row, p in zip(rows,positions):
        row["effective_forwards"] = row["generated"]
        row["visible_bytes"] = (p-row["removed_q"]+row["kept"])*slot
        row["kv_bytes"] = (p+row["total"])*slot
    return rows, timing
