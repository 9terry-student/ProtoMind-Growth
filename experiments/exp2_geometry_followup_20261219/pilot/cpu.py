"""GP1 single-host CPU pilot. Run with pinned transformers on PYTHONPATH."""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

from ledger import Blocked, CPU_LIMIT, Ledger, digest, encode

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "exp2_training_free_latent/code"
sys.path.insert(0, str(CODE))
OUT = HERE.parent / "gp1_cpu"
DB = Path.home() / "EXP2_TRAINING_FREE_LATENT/gp1.sqlite3"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SPLIT = "gp1_cpu"
FULL = ["A", "E:0.25:fixed", "F:0.25:fixed", "G:0.25:fixed", "B", "C", "D", "H:0.25:fixed"]
DEPTH = ["normal", "NR2", "Rotate", "Pause16", "Reverse", "PL2", "NR1",
         "Scale2", "Reinject2", "Preserve2", "PL1", "PL4", "NR4"]
LOCAL = ["N:0.5", "N:0.25", "N:0.75", "TokenRawNorm",
         *[f"R:{q}:{j}" for q in (.25, .5, .75, 1) for j in range(4)],
         "S", "Token:0.5", "Native:0.5", "Token:2", "Native:2", "NativeRawNorm",
         "Soft", "Dot", "E:0.25:raw", "F:0.25:raw", "G:0.25:raw"]
S = LOCAL.index("S")
ORDER = ["structure", "gate1", "gate2", FULL[0], *DEPTH[:4], *FULL[1:4], *DEPTH[4:10], *FULL[4:],
         *LOCAL[:S], "bank", *LOCAL[S:], *DEPTH[10:]]


def immutable(path, data):
    if not path.exists():
        part = path.with_name(path.name + ".part")
        with part.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.rename(part, path)
        except FileExistsError:
            part.unlink()
    if path.read_bytes() != data:
        raise Blocked(f"artifact mismatch: {path.name}")


def dataset(split=SPLIT, n=16, accepted=()):
    """`accepted` are earlier GP1 rows; their expressions and exchange-normal forms are excluded too."""
    from exp2 import data
    from scripts.check_results import canonical
    manifest = json.loads((CODE / "data/MANIFEST.json").read_bytes())["splits"]
    seen, forms = set(), set()
    for name, info in manifest.items():
        raw = (CODE / f"data/{name}.jsonl").read_bytes()
        if digest(raw) != info["sha256"]:
            raise Blocked(name)
        for line in raw.splitlines():
            row = json.loads(line)
            seen.add(row["original_expression"])
            forms.add(canonical(row["expression_tree"]))
    if len(manifest) != 11:
        raise Blocked("old splits")
    for row in accepted:
        seen.add(row["original_expression"])
        forms.add(canonical(row["expression_tree"]))
    rng = random.Random(int(digest(f"42:{split}".encode())[:16], 16))
    data.SPLITS[split] = (42, n)
    rows = []
    for row in data.examples(split, sys.maxsize, rng, manifest["dev"]["constraints"], seen):
        tree = canonical(row["expression_tree"])
        if tree not in forms:
            rows.append(row)
            forms.add(tree)
        if len(rows) == n:
            break
    return rows


def protocol(rows, arms=ORDER, files=("cpu.py",), **fields):
    import torch
    import transformers
    files = [HERE / f for f in ("PREREG_KO.md", "f1.py", "f2.py", *files, "ledger.py")]
    files += [CODE / f for f in ("exp2/engine.py", "exp2/data.py", "exp2/policies.py",
                                 "scripts/check_results.py", "data/MANIFEST.json")]
    return dict(revision=REV, sha={p.relative_to(HERE.parents[1]).as_posix(): digest(p.read_bytes())
                                  for p in files}, seed=42, dtype="float32", arms=arms, rows=rows,
                versions=dict(torch=torch.__version__, transformers=transformers.__version__), **fields)


def target(arm, r):
    """Expected (input norm / token norm, cos(token, input)); None where PREREG fixes no geometry."""
    k, *x = arm.split(":")
    th = r["theta"]
    c, s = math.cos(th), r["post_norm"] / r["token_norm"]
    if k in ("E", "F", "G", "H"):
        a = float(x[0])
        return (1 if x[1] == "fixed" else math.hypot(1, a)), 1 / math.hypot(1, a)
    if k in ("N", "R"):
        return 1, math.cos(float(x[0]) * th)
    if k in ("Token", "Native"):
        return float(x[0]), 1 if k == "Token" else c
    return dict(A=(1, 1), B=(1, c), C=(s * abs(c), math.copysign(1, c)), D=(1, 0), S=(1, math.cos(th / 2)),
                TokenRawNorm=(s, 1), NativeRawNorm=(s, c)).get(k)


def verify_rows(arm, values, ids, previous):
    if [r["example_id"] for r in values] != ids or any(r["arm"] != arm for r in values):
        raise Blocked("row coverage")
    if arm in DEPTH:
        return
    for i, r in enumerate(values):
        if not r["eligible"]:
            continue
        ref = r if arm == "A" else previous["A"]["result"]["data"][i]
        if any(r[k] != ref[k] for k in ("position", "token_id", "original_next_id")):
            raise Blocked("first-digit reference")
        t = target(arm, r)
        if t and max(abs(r["norm"] / r["token_norm"] / t[0] - 1),
                     abs(r["angle"] - math.acos(max(-1, min(1, t[1]))))) > 1e-6:
            raise Blocked(f"recipient geometry {arm} {r['example_id']}")


def structure(model, R):
    """Weight-sharing, freeze and RMSNorm facts of the loaded model; callers stop unless `ok`."""
    import torch
    import transformers
    s = dict(tie=model.config.tie_word_embeddings, same_object=R.E is R.W,
             same_storage=R.E.untyped_storage().data_ptr() == R.W.untyped_storage().data_ptr(),
             same_view=R.E.data_ptr() == R.W.data_ptr() and R.E.stride() == R.W.stride(),
             shape=list(R.E.shape), no_bias=model.get_output_embeddings().bias is None,
             frozen=not model.training and not any(p.requires_grad for p in model.parameters()),
             torch=torch.__version__, transformers=transformers.__version__)
    rn, g = R.E.detach().norm(dim=1).cpu(), R.base.norm.weight.detach().cpu()
    q = torch.tensor([0, .01, .5, .99, 1])
    s.update(embedding_row_norm=dict(zip(("min", "q01", "median", "q99", "max"), torch.quantile(rn, q).tolist()),
                                     mean=float(rn.mean()), std=float(rn.std())),
             final_norm_weight=dict(zip(("min", "q01", "median", "q99", "max"), torch.quantile(g, q).tolist()),
                                    mean=float(g.mean()), std=float(g.std())))
    x = torch.randn(4, R.E.shape[1], generator=torch.Generator().manual_seed(42))
    ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + model.config.rms_norm_eps) * g
    with torch.inference_mode():
        y = R.base.norm(x.to(R.device)).cpu()
    s.update(rms_norm_eps=model.config.rms_norm_eps, rmsnorm_formula_max_abs=float((y - ref).abs().max()),
             rmsnorm_formula_rel=float((y - ref).abs().max() / ref.abs().max()),
             rmsnorm_direction_cos=float(torch.nn.functional.cosine_similarity(x, y).mean()))
    s["rmsnorm_formula"] = s["rmsnorm_formula_rel"] <= 1e-5
    s["ok"] = all(s[k] for k in ("tie", "same_object", "same_storage", "same_view", "no_bias", "frozen",
                                 "rmsnorm_formula"))
    return s


def counter(R):
    """[decoder-layer calls, row*token*layer applications], reset by the caller per arm."""
    counts = [0, 0]

    def count(layer, inputs, output):
        counts[0] += 1
        counts[1] += output.shape[0] * output.shape[1]

    for layer in R.layers:
        layer.register_forward_hook(count)
    return counts


def compute(R, arm, rows, dev, bank=None):
    import f1
    import f2
    if arm in ("gate1", "gate2"):
        data = (f1 if arm == "gate1" else f2).gate(R, dev)
        if not data.get("ok", data.get("passed")):
            raise Blocked(str(data))
        return data
    if arm == "bank":
        return f1.bank(R, dev)
    if arm in DEPTH:
        return f2.run(R, rows, arm)
    if arm in FULL:
        return f1.run(R, rows, arm)
    return f1.local(R, rows, arm, bank if arm == "S" else None)


def worker(a, run):
    import psutil
    import torch
    import transformers
    from exp2.engine import Runner, load_frozen, REVISION
    import f2
    torch.set_num_threads(6)
    if transformers.__version__ != "5.20.2" or REVISION != REV:
        raise Blocked("model stack")
    ledger = Ledger(DB)
    end, = ledger.db.execute("SELECT started+seconds FROM attempts WHERE id=?", (a,)).fetchone()
    timer = threading.Timer(end - time.time(), os._exit, (124,))
    timer.daemon = True
    timer.start()
    spec = json.loads((OUT / "protocol.json").read_bytes())
    rows = spec["rows"]
    if run != digest(encode(protocol(rows))) or run != digest(encode(spec)):
        raise Blocked("protocol drift")
    dev = [json.loads(x) for x in (CODE / "data/dev.jsonl").read_bytes().splitlines()[:16]]
    prior = ledger.recovered(run)
    t0 = time.monotonic()
    model, tok = load_frozen(device="cpu")
    load_wall = time.monotonic()-t0
    R = Runner(model, tok)
    facts = dict(structure(model, R), load_wall=load_wall)
    if not facts.pop("ok"):
        raise Blocked("weight sharing or freeze mismatch")
    process = psutil.Process()
    counts = counter(R)

    def need(arm):
        group = next((g for g in (FULL, DEPTH, LOCAL) if arm in g), ())
        size = (lambda x: 28 + 8 * f2.REPEATS[x]) if group is DEPTH else (lambda x: 1)
        return max([prior[x]["result"]["wall"] * size(arm) / size(x) for x in group if x in prior], default=1)

    skipped = []
    with torch.inference_mode():
        for arm in ORDER:
            if arm in prior:
                continue
            remaining = end - time.time()
            if need(arm) > remaining or (arm == "S" and "bank" not in prior):
                skipped.append(arm)
                continue
            ledger.admit(a, 0, need(arm), remaining)
            ids = ledger.items(a, arm)
            start, cpu = time.monotonic(), time.process_time()
            counts[:] = [0, 0]
            if arm == "structure":
                data = facts
            else:
                bank = prior["bank"]["result"]["data"] if arm == "S" else None
                data = compute(R, arm, rows, dev, bank)
                if arm == "bank" and (not data or any(r["example_id"] not in ids for r in data)):
                    raise Blocked("donor bank")
                if arm not in ("gate1", "gate2", "bank"):
                    verify_rows(arm, data, ids, prior)
            payload = dict(data=data, wall=time.monotonic()-start, cpu=time.process_time()-cpu,
                           process_peak_bytes=process.memory_info().peak_wset,
                           block_calls=counts[0], row_token_layers=counts[1])
            ledger.checkpoint(a, arm, ids, payload)
            prior[arm] = ledger.verify(a, arm)
            mirror(arm, prior[arm])
            print(arm, round(payload["wall"], 3), flush=True)
    if skipped:
        print("skipped", *skipped, flush=True)
        raise SystemExit(2)


def mirror_name(arm):
    return f"{ORDER.index(arm):02d}_{arm.replace(':','_')}.json"


def mirror(arm, item):
    immutable(OUT / mirror_name(arm), encode(item))


def main():
    OUT.mkdir(exist_ok=True)
    rows = dataset()
    spec = protocol(rows)
    if spec["versions"]["transformers"] != "5.20.2":
        raise Blocked("model stack")
    spec = encode(spec)
    immutable(OUT / "protocol.json", spec)
    run = digest(spec)
    if sys.argv[1:] == ["prepare"]:
        print(run, len(rows), len(set(ORDER)))
        return
    if sys.argv[1:] != ["execute"]:
        raise Blocked("use prepare or execute")
    ledger = Ledger(DB)
    prior = ledger.recovered(run)
    for arm, item in prior.items():
        mirror(arm, item)
    if len(list(OUT.glob("[0-9][0-9]_*.json"))) != len(prior):
        raise Blocked("Drive/ledger mismatch")
    if len(prior) == len(ORDER):
        print("already complete")
        return
    ids = [r["example_id"] for r in rows]
    dev = [json.loads(x)["example_id"] for x in (CODE / "data/dev.jsonl").read_bytes().splitlines()[:16]]
    groups = dict(structure=[REV], gate1=dev[:4], gate2=dev[:2], bank=dev)
    scope = {arm: groups.get(arm, ids) for arm in ORDER if arm not in prior}
    used, = ledger.db.execute("SELECT coalesce(sum(charge),0) FROM attempts WHERE lane='cpu'").fetchone()
    limit = CPU_LIMIT-used
    start = time.monotonic()
    a = ledger.reserve(run, "cpu", limit, 0, scope)
    end, = ledger.db.execute("SELECT started+seconds FROM attempts WHERE id=?", (a,)).fetchone()
    ledger.begin(a)
    ref = f"local:{a}"
    ledger.receipt(a, ref)
    rc = None
    try:
        p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "child", str(a), run],
                           timeout=end - time.time(),
                           env=dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
                                    TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6"))
        rc = p.returncode
    finally:
        elapsed = time.monotonic()-start
        ledger.settle(a, ref, min(limit, math.ceil(elapsed)), rc == 0)
        immutable(OUT / f"attempt_{a}.json", encode(dict(run=run, attempt=a, wall=elapsed, rc=rc,
                  reserved=limit, gpu_seconds=0, finished=list(ledger.recovered(run)))))
    raise SystemExit(rc)


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        worker(int(sys.argv[2]), sys.argv[3])
    else:
        main()
