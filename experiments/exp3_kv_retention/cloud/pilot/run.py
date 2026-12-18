import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

start = time.time()
out = Path("/kaggle/working")
src = out / "source"
os.environ.update(HF_HOME="/tmp/exp3-hf", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
model_id = "Qwen/Qwen3-1.7B"
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
stage = "pilot"
info = dict(stage=stage, started=start, model=model_id, revision=revision, tokenizer_revision=revision,
            python=sys.version, status="started")


def save(name, data):
    (out / name).write_text(json.dumps(data, indent=1, allow_nan=False))


def prepare():
    inp = Path("/kaggle/input")
    print("Inputs", [str(p) for p in inp.rglob("*")][:40], flush=True)
    for package, marker in (("exp3", "instances.py"), ("tests", "test_data.py"), ("scripts", "make_dataset.py")):
        target = src / package
        target.mkdir(parents=True)
        archived = list(inp.rglob(package + ".zip"))
        if archived:
            with zipfile.ZipFile(archived[0]) as z:
                z.extractall(target)
        else:
            folder, = [p.parent for p in inp.rglob(marker)]
            for p in folder.glob("*.py"):
                shutil.copyfile(p, target / p.name)
        assert (target / marker).exists(), package
    sys.path.insert(0, str(src))
    from exp3.data import generate
    generate(src)
    test = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=src,
                          capture_output=True, text=True)
    (out / "pytest.log").write_text(test.stdout + test.stderr)
    print(test.stdout[-1800:], flush=True)
    test.check_returncode()
    info["data_tests"] = test.stdout.splitlines()[-1]
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    info.update(torch=torch.__version__, transformers=transformers.__version__, precision=str(dtype),
                devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    save("state.json", info)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    assert not torch.is_grad_enabled() and not any(p.requires_grad for p in model.parameters())
    info.update(tokenizer=type(tok).__name__, config=model.config.to_dict(), frozen=True)
    return model, tok


def pilot(model, tok):
    import torch
    from exp3.instances import Instance, parse_generation, prompt_text, RID
    pool = [json.loads(x) for x in (src / "data/dev.jsonl").read_text().splitlines()]
    rows = [r for l in ("L1", "L2", "L3", "L4") for r in [q for q in pool if q["level"] == l][:4]]
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    for direct in (False, True):
        texts = [tok.apply_chat_template([dict(role="user", content="Compute " + r["expr"] +
                  ". Give only the integer answer.")], tokenize=False, add_generation_prompt=True,
                  enable_thinking=False) + "Answer:" if direct else prompt_text(tok, r["expr"]) for r in rows]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        t = time.perf_counter()
        ids = model.generate(**enc, do_sample=False, max_new_tokens=12 if direct else 160,
                             use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=eos)
        generated = ids[:, enc.input_ids.shape[1]:].tolist()
        results = []
        for r, seq in zip(rows, generated):
            end = seq.index(eos) if eos in seq else len(seq)
            text = ("Answer:" if direct else "") + tok.decode(seq[:end])
            steps, _, _ = parse_generation(text)
            m = re.search(r"(?:^|\n)Answer:\s*(-?\d+)\s*\Z", text)
            gold = [(s["x"], s["op"], s["y"], s["r"]) for s in r["steps"]]
            results.append(dict(id=r["id"], expr=r["expr"], gold=r["answer"], output=text,
                                correct=bool(m and int(m[1]) == r["answer"] and end < len(seq)),
                                step_ok=sum(a == b for a, b in zip(steps, gold)), steps=len(gold),
                                generated=end + int(end < len(seq)), eos=end < len(seq)))
        name = "direct" if direct else "explicit"
        info[name] = dict(n=len(rows), correct=sum(r["correct"] for r in results),
                          seconds=time.perf_counter()-t, batch_passes=len(generated[0]))
        save(name + ".json", results)
        print(name, info[name], flush=True)
    checks = []
    for r in rows[4::4]:
        ins = Instance(r, tok, eos)
        k = ins.prefix_len(1)
        x = torch.tensor([ins.prompt_ids + ins.cot_ids[:k]], device=model.device)
        pos = torch.arange(x.size(1), device=model.device)[None]
        full = model(x, position_ids=pos, use_cache=False, logits_to_keep=1).logits.float()
        cache = model.model(x[:, :-1], position_ids=pos[:, :-1], use_cache=True).past_key_values
        def last(mask):
            y = model(x[:, -1:], position_ids=pos[:, -1:], attention_mask=mask,
                      past_key_values=cache, use_cache=True).logits.float()
            cache.crop(-1)
            return y
        noop = last(torch.ones_like(x))
        split = last(None)
        assert torch.isfinite(noop).all()
        checks.append(dict(id=r["id"], last=tok.decode(x[0,-1:]), target=tok.decode([ins.cot_ids[k]]),
                           full_split_max=float((full-split).abs().max()), mask_max=float((noop-split).abs().max()),
                           top1=[int(y.argmax()) for y in (full, split, noop)],
                           result=tok.decode([i for i,v in zip(ins.cot_ids[:k],ins.cot_role[:k]) if v==RID["RES"]]),
                           kv=[list(layer.keys.shape) for layer in cache.layers]))
        save("checks.json", checks)
    info["check_count"] = len(checks)


try:
    model, tok = prepare()
    if stage == "pilot":
        pilot(model, tok)
    else:
        from exp3.run import run
        run(model, tok, out, stage, info)
    info["status"] = "complete"
except Exception:
    info["status"] = "failed"
    (out / "error.txt").write_text(traceback.format_exc())
    print(traceback.format_exc()[-2000:])
finally:
    info["finished"] = time.time()
    info["wall_s"] = info["finished"] - start
    save("state.json", info)
    (out / "SHA256SUMS").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " +
        str(p.relative_to(out)) + "\n" for p in sorted(out.rglob("*")) if p.is_file() and
        not any(part.startswith(".") or part == "__pycache__" for part in p.parts)))
    print("EXP3", info["status"], info["wall_s"], flush=True)
