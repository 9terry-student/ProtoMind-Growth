"""In-kernel GP1 runner: one launcher per Kaggle session, one worker process per device.

Every finished (arm, 16-row unit) is written atomically to the session output directory, then its sha and
store time are appended to that device's event log. Nothing runs after `timeout - GRACE` seconds from
script start (PREREG 부록 A internal exit)."""
import array
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

GRACE = 10


def pack(bank):
    """Donor bank with each post vector as base64 float32 bytes (posts are float32 values)."""
    return None if bank is None else [
        dict(r, post=base64.b64encode(array.array("f", r["post"]).tobytes()).decode()) for r in bank]


def unpack(bank):
    return None if bank is None else [
        dict(r, post=[float(x) for x in array.array("f", base64.b64decode(r["post"]))]) for r in bank]


def name(key):
    return "u_" + key.replace(":", "_").replace("#", ".").replace("@", ".") + ".json"


def write(path, data):
    part = path.with_name(path.name + ".part")
    with part.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def append(path, value):
    with path.open("a") as f:
        f.write(json.dumps(value, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def workdir():
    return Path(os.environ.get("GP1_WORK", "/kaggle/working"))


def _load(src):
    from ledger import digest, encode
    job = json.loads((src / "job.json").read_bytes())
    spec = job["protocol"]
    if digest(encode(spec)) != job["run"] or any(
            digest((src / path).read_bytes()) != spec["sha"][key] for path, key in job["files"].items()):
        raise SystemExit("protocol drift")
    return job


def launch(src, t0):
    src = Path(src)
    sys.path[:0] = [str(src / "pilot"), str(src / "code")]
    from ledger import encode
    work = workdir()
    work.mkdir(parents=True, exist_ok=True)
    job = _load(src)
    deadline = t0 + job["timeout"] - GRACE
    procs, lock = {}, threading.Lock()

    def event(kind, **fields):
        append(work / "session.jsonl", dict(kind=kind, elapsed=time.time() - t0, **fields))

    def final(reason, code):
        with lock:
            for p in procs.values():
                if p.poll() is None:
                    p.kill()
            write(work / "final.json", encode(dict(
                run=job["run"], attempt=job["attempt"], nonce=job["nonce"], reason=reason,
                elapsed=time.time() - t0, rcs={str(d): p.poll() for d, p in procs.items()})))
            sys.stdout.flush()
            os._exit(code)

    timer = threading.Timer(max(0, deadline - time.time()), final, ("deadline", 0))
    timer.daemon = True
    timer.start()
    event("start", run=job["run"], attempt=job["attempt"], nonce=job["nonce"], timeout=job["timeout"])
    with (work / "provision.log").open("ab") as log:
        for cmd in job["provision"]:
            cmd = [sys.executable if c == "python" else c for c in cmd]
            start = time.time()
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            event("provision", cmd=cmd, rc=rc, wall=time.time() - start)
            if rc:
                final("provision failed", 1)
    for d in range(job["devices"]):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
        if job["device"] == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = str(d)
        with (work / f"log_d{d}.txt").open("ab") as log:
            procs[d] = subprocess.Popen([sys.executable, "-B", str(src / "pilot/kernel.py"), "worker", str(src),
                                         str(d), repr(t0)], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=src)
        event("spawn", device=d)
    done = set()
    while len(done) < len(procs):
        for d, p in procs.items():
            if d not in done and p.poll() is not None:
                done.add(d)
                (src / f"exit_d{d}").touch()
                event("exit", device=d, rc=p.returncode)
        time.sleep(0.5)
    final("done", 0 if all(p.returncode == 0 for p in procs.values()) else 1)


def _peak():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset


def worker(src, d, t0):
    src, d, t0 = Path(src), int(d), float(t0)
    sys.path[:0] = [str(src / "pilot"), str(src / "code")]
    job = _load(src)
    timer = threading.Timer(max(0, t0 + job["timeout"] - GRACE - time.time()), os._exit, (124,))
    timer.daemon = True
    timer.start()
    import importlib.util
    import torch
    import transformers
    import cpu
    from exp2 import engine
    from ledger import digest, encode
    work, spec, cuda = workdir(), job["protocol"], job["device"] == "cuda"
    torch.set_num_threads(job["threads"])
    events = work / f"ev_d{d}.jsonl"
    claims = src / "claims"
    claims.mkdir(exist_ok=True)

    def emit(key, ids, result):
        body = encode(dict(run=job["run"], attempt=job["attempt"], nonce=job["nonce"], key=key, ids=ids,
                           result=result))
        write(work / name(key), body)
        append(events, dict(key=key, device=d, sha=digest(body), stored=time.time() - t0))

    def measure(fn):
        start, s, c = time.time() - t0, time.monotonic(), time.process_time()
        counts[:] = [0, 0]
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            data = fn()
        if cuda:
            torch.cuda.synchronize()
        return dict(data=data, wall=time.monotonic() - s, cpu=time.process_time() - c, process_peak_bytes=_peak(),
                    block_calls=counts[0], row_token_layers=counts[1], device=d, start=start,
                    cuda_peak_bytes=torch.cuda.max_memory_allocated() if cuda else None, elapsed=time.time() - t0)

    checks = job["checks"][str(d)]
    counts = [0, 0]
    if job["loader"]:
        mod = importlib.util.spec_from_file_location("gp1_loader", src / job["loader"])
        loader = importlib.util.module_from_spec(mod)
        mod.loader.exec_module(loader)
        load = loader.load_frozen
    else:
        load = engine.load_frozen

    def facts():
        stack = transformers.__version__ == "5.20.2" and engine.REVISION == spec["revision"]
        model, tok = load(device="cuda" if cuda else "cpu")
        R = engine.Runner(model, tok)
        s = dict(cpu.structure(model, R), stack=stack, loader=job["loader"] or "exp2.engine.load_frozen",
                 cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if cuda else None,
                 allow_tf32=torch.backends.cuda.matmul.allow_tf32)
        s["ok"] = s["ok"] and stack
        return R, s

    first = checks[0]
    assert first["arm"] == "structure"
    holder = {}
    result = measure(lambda: holder.setdefault("s", facts())[1])
    R = holder["s"][0]
    emit(first["key"], first["ids"], result)
    if not result["data"]["ok"]:
        raise SystemExit(3)
    counts = cpu.counter(R)
    for c in checks[1:]:
        def gate():
            try:
                return cpu.compute(R, c["arm"], None, job["dev"])
            except Exception as e:
                return dict(ok=False, error=f"{type(e).__name__}: {e}"[:4000])
        result = measure(gate)
        emit(c["key"], c["ids"], result)
        if not result["data"].get("ok"):
            raise SystemExit(3)

    bank = unpack(job["bank"])
    bank_job = next((j for j in job["jobs"] if j["arm"] == "bank"), None)

    def owner(j):
        path = claims / name(j["key"])
        return int(path.read_text() or -1) if path.exists() else j["device"]

    def claim(j):
        try:
            fd = os.open(claims / name(j["key"]), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, str(d).encode())
        os.close(fd)
        return True

    pending = [j for j in job["jobs"] if j["device"] in (None, d)]
    while pending:
        ran = False
        for j in list(pending):
            if j["arm"] == "S" and bank is None:
                path = work / name(bank_job["key"]) if bank_job else None
                if path and path.exists():
                    bank = json.loads(path.read_bytes())["result"]["data"]
                elif not bank_job or (owner(bank_job) not in (None, d) and (src / f"exit_d{owner(bank_job)}").exists()):
                    pending.remove(j)
                    continue
                else:
                    continue
            pending.remove(j)
            if not claim(j):
                continue
            rows = job["dev"] if j["arm"] == "bank" else job["units"][str(j["unit"])]
            try:
                result = measure(lambda: cpu.compute(R, j["arm"], rows, job["dev"], bank))
                if j["arm"] == "S":
                    result["bank_sha"] = digest(encode(bank))
                emit(j["key"], j["ids"], result)
            except Exception as e:
                append(events, dict(key=j["key"], device=d, error=f"{type(e).__name__}: {e}"[:4000],
                                    stored=time.time() - t0))
                raise
            ran = True
            break
        if not ran and pending:
            time.sleep(1)


if __name__ == "__main__" and sys.argv[1:2] == ["worker"]:
    worker(*sys.argv[2:5])
