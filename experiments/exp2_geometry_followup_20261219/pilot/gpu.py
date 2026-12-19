"""GP1 Kaggle T4x2 lanes (PREREG 부록 A) through the single-host ledger. Run with pinned transformers.

  python gpu.py prepare               freeze gp1_f1/gp1_f2 rows and the timing (dev 0:16) protocol
  python gpu.py submit LANE --user U  reserve -> begin -> push -> receipt -> watch -> verify -> checkpoint -> settle
  python gpu.py collect LANE ATTEMPT  resume watching/collecting a RUNNING attempt after a host restart
  python gpu.py n                     fix N from timing time fields, then freeze the F1 and F2 protocols
  python gpu.py status
"""
import argparse
import base64
import io
import json
import math
import re
import subprocess
import time
import uuid
import zipfile

import cpu
from cpu import CODE, DEPTH, FULL, HERE, LOCAL, ORDER, REV, immutable, verify_rows
from ledger import Blocked, LIMITS, Ledger, digest, encode
import kernel

ROOT = HERE.parent / "gp1_gpu"
DB = cpu.DB
DEVICES = 2
TOTAL = 14400
WALL = {lane: LIMITS[lane] // DEVICES for lane in LIMITS}
MARGIN = 75
INTERVAL = 15
UNIT = 16
LOADER = "exp2.engine.load_frozen"
ACCELERATOR = "NvidiaTeslaT4"
CHECKS = ("structure", "gate1", "gate2")
TERMINAL = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED")
STATUS = re.compile(r'has status "(?:\w+\.)?([A-Z_]+)"')
FILES = ("cpu.py", "gpu.py", "kernel.py")
# Largest script Kaggle accepted in the size probes; 1,254,076 bytes got 400 Bad Request (gp1_provider_probe).
MAX_SCRIPT = 899_970
PROVISION = [["python", "-m", "pip", "install", "-q", "--no-cache-dir", "transformers==5.20.2"],
             ["python", "-c", "import sys; from huggingface_hub import snapshot_download as s; "
              "s(sys.argv[1], revision=sys.argv[2])", "Qwen/Qwen3-1.7B", REV]]
KERNEL = dict(device="cuda", threads=2, provision=PROVISION, loader=None)
PAYLOAD = {f"pilot/{f}": HERE / f for f in ("kernel.py", "cpu.py", "ledger.py", "f1.py", "f2.py")}
PAYLOAD.update({f"code/exp2/{f}": CODE / "exp2" / f for f in ("__init__.py", "engine.py", "policies.py")})
RUNPY = """import base64, io, os, sys, tempfile, time, zipfile
T0 = time.time()
PAYLOAD = "{payload}"
SRC = os.path.join(tempfile.gettempdir(), "gp1src_{nonce}")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(SRC)
sys.path.insert(0, os.path.join(SRC, "pilot"))
import kernel
kernel.launch(SRC, T0)
"""


def kaggle(args, timeout):
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)


def rel(path):
    return path.relative_to(HERE.parents[1]).as_posix()


def dev_rows():
    raw = (CODE / "data/dev.jsonl").read_bytes()
    if digest(raw) != json.loads((CODE / "data/MANIFEST.json").read_bytes())["splits"]["dev"]["sha256"]:
        raise Blocked("dev split")
    return [json.loads(x) for x in raw.splitlines()[:UNIT]]


def lane_arms(lane, bank_reused=False):
    if lane == "timing":
        return [a for a in ORDER if a not in CHECKS]
    if lane == "F1":
        return [a for a in ORDER if a in FULL or a in LOCAL or (a == "bank" and not bank_reused)]
    return [a for a in ORDER if a == "A" or a in DEPTH]


def gates(arms):
    return ["structure", *(["gate1"] if any(a not in DEPTH for a in arms) else []),
            *(["gate2"] if any(a in DEPTH for a in arms) else [])]


def make(lane, rows, arms, **fields):
    spec = cpu.protocol(rows, arms, FILES, lane=lane, unit=UNIT, devices=DEVICES, accelerator=ACCELERATOR,
                        provision=PROVISION, **fields)
    if spec["versions"]["transformers"] != "5.20.2":
        raise Blocked("model stack")
    return spec


def freeze(lane, spec):
    path = ROOT / lane / "protocol.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    immutable(path, encode(spec))
    return digest(encode(spec))


def recorded(lane):
    """A frozen protocol as recorded; for reading lanes that already ran."""
    path = ROOT / lane / "protocol.json"
    if not path.exists():
        raise Blocked(f"{lane} protocol not frozen")
    spec = json.loads(path.read_bytes())
    return digest(encode(spec)), spec


def frozen(lane):
    """A frozen protocol whose code hashes still match the files that would execute it."""
    run, spec = recorded(lane)
    if spec["sha"] != cpu.protocol([], files=FILES)["sha"]:
        raise Blocked("protocol drift")
    return run, spec


def datasets():
    """gp1_f1 then gp1_f2, 64 rows each, excluding the 11 old splits, gp1_cpu and each other."""
    cpu_rows = json.loads((cpu.OUT / "protocol.json").read_bytes())["rows"]
    if cpu.dataset() != cpu_rows:
        raise Blocked("gp1_cpu rows do not regenerate")
    f1 = cpu.dataset("gp1_f1", 64, cpu_rows)
    f2 = cpu.dataset("gp1_f2", 64, cpu_rows + f1)
    ROOT.mkdir(parents=True, exist_ok=True)
    data = encode(dict(gp1_f1=f1, gp1_f2=f2))
    immutable(ROOT / "datasets.json", data)
    return json.loads(data), digest(data)


def plan(spec):
    rows = spec["rows"]
    units = [rows[i:i + UNIT] for i in range(0, len(rows), UNIT)]
    shared = spec["lane"] == "timing"
    jobs = []
    for arm in spec["arms"]:
        if arm == "bank":
            jobs.append(dict(key="bank#dev", arm=arm, unit="dev", ids=[r["example_id"] for r in dev_rows()],
                             device=None if shared else 0))
            continue
        for u, part in enumerate(units):
            jobs.append(dict(key=f"{arm}#{u}", arm=arm, unit=u, ids=[r["example_id"] for r in part],
                             device=None if shared else u % DEVICES))
    return jobs, units


def budget(ledger, lane):
    """Largest wall reservation for one T4x2 session that keeps lane and total device-s within PREREG."""
    used = dict(ledger.db.execute("SELECT lane,coalesce(sum(charge),0) FROM attempts WHERE lane!='cpu' "
                                  "GROUP BY lane"))
    return min(WALL[lane], (LIMITS[lane] - used.get(lane, 0)) // DEVICES,
               (TOTAL - sum(used.get(k, 0) for k in LIMITS)) // DEVICES)


def need(lane, spec):
    """Session wall for F1/F2 from the frozen N record: the N-fit wall need, at least the in-kernel need plus
    margin and grace; the timing lane uses its lane wall."""
    if lane == "timing":
        return WALL[lane]
    body = (ROOT / "N.json").read_bytes()
    if digest(body) != spec["n_record"]:
        raise Blocked("N record changed")
    x = json.loads(body)["lanes"][lane]["need"][str(spec["n"])]
    return math.ceil(max(x["wall"], x["in_kernel"] + MARGIN + kernel.GRACE))


def session_bank(ledger, spec, prior):
    if "bank#dev" in prior:
        return prior["bank#dev"]["result"]["data"]
    if spec.get("bank"):
        data = ledger.recovered(spec["bank"]["run"])["bank#dev"]["result"]["data"]
        if digest(encode(data)) != spec["bank"]["sha"]:
            raise Blocked("timing bank changed")
        return data
    return None


def folder(lane, a):
    return ROOT / lane / "kernels" / f"a{a}"


def open_session(lane, user):
    """Reserve only unfinished arm-units and build the kernel folder; returns the attempt or None if done."""
    run, spec = frozen(lane)
    ledger = Ledger(DB)
    prior = ledger.recovered(run)
    jobs, units = plan(spec)
    todo = [j for j in jobs if j["key"] not in prior]
    if not todo:
        return None
    seconds = min(budget(ledger, lane), need(lane, spec))
    timeout = seconds - MARGIN
    if timeout - kernel.GRACE <= 0:
        raise Blocked(f"no usable {lane} budget ({seconds} s wall)")
    nonce = uuid.uuid4().hex[:12]
    dev = dev_rows()
    ids = dict(structure=[REV], gate1=[r["example_id"] for r in dev[:4]], gate2=[r["example_id"] for r in dev[:2]])
    checks = {str(d): [dict(key=f"{arm}@{nonce}d{d}", arm=arm, ids=ids[arm]) for arm in gates(spec["arms"])]
              for d in range(DEVICES)}
    bank = session_bank(ledger, spec, prior)
    if bank is not None and encode(kernel.unpack(kernel.pack(bank))) != encode(bank):
        raise Blocked("donor bank does not round-trip through float32")
    scope = {j["key"]: j["ids"] for j in todo}
    scope.update((c["key"], c["ids"]) for cs in checks.values() for c in cs)
    a = ledger.reserve(run, lane, seconds, DEVICES, scope)
    try:
        slug = f"{user}/gp1-{lane.lower()}-a{a}"
        files = {k: rel(p) for k, p in PAYLOAD.items() if rel(p) in spec["sha"]}
        job = dict(run=run, lane=lane, attempt=a, nonce=nonce, slug=slug, seconds=seconds, timeout=timeout,
                   devices=DEVICES, device=KERNEL["device"], threads=KERNEL["threads"],
                   provision=KERNEL["provision"], loader="loader.py" if KERNEL["loader"] else None,
                   protocol=spec, files=files, dev=dev, jobs=todo, checks=checks, bank=kernel.pack(bank),
                   units={str(u): units[u] for u in sorted({j["unit"] for j in todo if j["unit"] != "dev"})})
        sources = dict(PAYLOAD, **({"loader.py": KERNEL["loader"]} if KERNEL["loader"] else {}))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for arc, path in sorted(sources.items()):
                data = path.read_bytes()
                if arc in files and digest(data) != spec["sha"][files[arc]]:
                    raise Blocked("protocol drift")
                z.writestr(zipfile.ZipInfo(arc, (1980, 1, 1, 0, 0, 0)), data)
            z.writestr(zipfile.ZipInfo("job.json", (1980, 1, 1, 0, 0, 0)), encode(job))
        script = RUNPY.format(payload=base64.b64encode(buf.getvalue()).decode(), nonce=nonce).encode()
        if len(script) > MAX_SCRIPT:
            raise Blocked(f"kernel script {len(script)} bytes > {MAX_SCRIPT}")
        out = folder(lane, a)
        (out / "push").mkdir(parents=True)
        immutable(out / "job.json", encode(job))
        immutable(out / "push/run.py", script)
        immutable(out / "push/kernel-metadata.json", json.dumps(dict(
            id=slug, title=slug.split("/")[1], code_file="run.py", language="python", kernel_type="script",
            is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=[],
            competition_sources=[], kernel_sources=[], model_sources=[]), indent=1).encode())
    except BaseException:
        ledger.release(a)
        raise
    return a


def observations(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def push(lane, a):
    """A push whose success line is not seen leaves the attempt UNKNOWN, which blocks all later GPU reservations."""
    ledger = Ledger(DB)
    out = folder(lane, a)
    job = json.loads((out / "job.json").read_bytes())
    ledger.begin(a)
    t0, text, rc = time.time(), "", None
    try:
        p = kaggle(["kernels", "push", "-p", str(out / "push"), "-t", str(job["timeout"]),
                    "--accelerator", ACCELERATOR], 600)
        text, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except Exception as e:
        text = f"{type(e).__name__}: {e}"
    m = re.search(r"Kernel version (\d+) successfully pushed", text)
    ref = f"kaggle:{job['slug']}:v{m.group(1)}" if rc == 0 and m else None
    kernel.append(out / "observations.jsonl", dict(kind="push", t0=t0, t1=time.time(), rc=rc, out=text[-2000:],
                                                   interval=INTERVAL, ref=ref))
    ledger.receipt(a, ref)
    if not ref:
        raise Blocked(f"attempt {a}: push response not confirmed; UNKNOWN blocks further GPU submissions")
    return ref


def watch(slug, path):
    while not any(o.get("status") in TERMINAL for o in observations(path)):
        t0 = time.time()
        try:
            p = kaggle(["kernels", "status", slug], 120)
            text, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
        except Exception as e:
            text, rc = f"{type(e).__name__}: {e}", None
        m = STATUS.search(text) if rc == 0 else None
        status = m.group(1) if m else None
        kernel.append(path, dict(kind="status", t0=t0, t1=time.time(), status=status, rc=rc, out=text[-300:]))
        if status not in TERMINAL:
            time.sleep(max(0, INTERVAL - (time.time() - t0)))


def wall(obs):
    """(seconds, RUNNING observed). Observed RUNNING->terminal + 2 watch intervals, never less than the span
    from the last pre-RUNNING observation (or the push) to the first terminal observation."""
    push_ = next(o for o in obs if o["kind"] == "push")
    seen = [o for o in obs if o.get("status")]
    end = next(i for i, o in enumerate(seen) if o["status"] in TERMINAL)
    running = next((i for i, o in enumerate(seen[:end]) if o["status"] == "RUNNING"), None)
    before = seen[:end if running is None else running]
    t = seen[end]["t1"] - (before[-1]["t0"] if before else push_["t0"])
    if running is not None:
        t = max(t, seen[end]["t1"] - seen[running]["t0"] + 2 * push_["interval"])
    return math.ceil(t), running is not None


def provider_end(raw, slug):
    """Last provider-clock time (s since session start) in Kaggle's own stream log; None if absent or unreadable."""
    p = next(raw.rglob(slug.split("/")[1] + ".log"), None)
    try:
        return max(e["time"] for e in json.loads(p.read_bytes()))
    except (AttributeError, ValueError, KeyError, TypeError):
        return None


def passed(arm, data):
    if arm == "structure":
        return data.get("ok") is True and data.get("loader") == LOADER and data.get("transformers") == "5.20.2"
    return data.get("ok") is True


def verify(ledger, a, job, raw):
    """Accepted {key: result} and skipped keys; raises Blocked on anything that is not a clean partial session."""
    files = {}
    for p in raw.rglob("*"):
        if p.is_file():
            if p.name in files:
                raise Blocked(f"duplicate output {p.name}")
            files[p.name] = p
    events = {}
    for d in range(job["devices"]):
        lines = files[f"ev_d{d}.jsonl"].read_text().splitlines() if f"ev_d{d}.jsonl" in files else []
        for i, line in enumerate(lines):
            try:
                e = json.loads(line)
            except ValueError:
                if i == len(lines) - 1:
                    continue
                raise Blocked(f"corrupt event log d{d}")
            if "error" in e:
                raise Blocked(f"device {d} failed in {e['key']}: {e['error'][:500]}")
            if e["key"] in events or e["device"] != d:
                raise Blocked(f"duplicate event {e['key']}")
            events[e["key"]] = e
    if "final.json" in files:
        final = json.loads(files["final.json"].read_bytes())
        if (final["run"], final["attempt"], final["nonce"]) != (job["run"], a, job["nonce"]):
            raise Blocked("foreign session output")
    reserved = {k: ledger.items(a, k) for k, in ledger.db.execute(
        "SELECT DISTINCT arm FROM units WHERE attempt=?", (a,))}
    names = {kernel.name(k): k for k in reserved}
    stray = [n for n in files if n.startswith("u_") and n.endswith(".json") and n not in names]
    if stray:
        raise Blocked(f"unreserved outputs {stray[:5]}")
    results = {}
    for key, ids in reserved.items():
        p, e = files.get(kernel.name(key)), events.get(key)
        if not p or not e:
            continue
        body = p.read_bytes()
        if digest(body) != e["sha"]:
            raise Blocked(f"sha mismatch {key}")
        item = json.loads(body)
        if (item["run"], item["attempt"], item["nonce"], item["key"], item["ids"]) != (job["run"], a, job["nonce"],
                                                                                     key, ids):
            raise Blocked(f"scope mismatch {key}")
        r = item["result"]
        if r["device"] != e["device"] or not 0 <= r["start"] <= r["elapsed"] <= e["stored"] <= job["timeout"]:
            raise Blocked(f"elapsed or device {key}")
        results[key] = dict(r, store=e["stored"] - r["elapsed"])
    accepted, ready = {}, {}
    for d in range(job["devices"]):
        got = [(c, results.get(c["key"])) for c in job["checks"][str(d)]]
        failed = [c["arm"] for c, r in got if r and not passed(c["arm"], r["data"])]
        if failed:
            raise Blocked(f"device {d} failed {failed}")
        accepted.update((c["key"], r) for c, r in got if r)
        if all(r for _, r in got):
            ready[d] = max(r["elapsed"] + r["store"] for _, r in got)
    units = {j["key"]: j for j in job["jobs"]}
    prior = ledger.recovered(job["run"])
    bank = kernel.unpack(job["bank"]) if job["bank"] is not None else results.get("bank#dev", {}).get("data")
    skipped = []
    for key, r in results.items():
        if key not in units:
            continue
        j, d = units[key], r["device"]
        if d not in ready or r["start"] < ready[d] or j["device"] not in (None, d):
            raise Blocked(f"{key} from an unverified device")
        if j["arm"] == "bank":
            if not r["data"] or any(x["example_id"] not in j["ids"] for x in r["data"]):
                raise Blocked("donor bank")
        else:
            ref = r if j["arm"] == "A" else results.get(f"A#{j['unit']}") or prior.get(f"A#{j['unit']}", {}).get("result")
            if ref is None and j["arm"] not in DEPTH:
                skipped.append(key)
                continue
            verify_rows(j["arm"], r["data"], j["ids"], {"A": {"result": ref}})
            if j["arm"] == "S" and (bank is None or r.get("bank_sha") != digest(encode(bank))):
                raise Blocked(f"{key} used an unverified bank")
        accepted[key] = r
    return accepted, skipped


def combine(arm, items):
    """cpu.py mirror envelope {attempt, arm, ids, result}; result sums/maxes unit costs and lists the units."""
    attempts = sorted({i["attempt"] for i in items})
    rs = [i["result"] for i in items]
    result = dict(data=[x for r in rs for x in r["data"]],
                  wall=sum(r["wall"] for r in rs), cpu=sum(r["cpu"] for r in rs),
                  process_peak_bytes=max(r["process_peak_bytes"] for r in rs),
                  block_calls=sum(r["block_calls"] for r in rs), row_token_layers=sum(r["row_token_layers"] for r in rs),
                  units=[dict({k: v for k, v in i["result"].items() if k != "data"}, attempt=i["attempt"], key=i["arm"],
                              ids=i["ids"]) for i in items])
    return dict(attempt=attempts[0] if len(attempts) == 1 else attempts, arm=arm,
                ids=[x for i in items for x in i["ids"]], result=result)


def merge(lane, run, spec, ledger):
    """Write per-arm mirrors once every unit of the arm is checkpointed; per-device checks go to checks/."""
    out = ROOT / lane
    prior = ledger.recovered(run)
    for key, item in prior.items():
        if "@" in key:
            arm, tag = key.split("@")
            (out / "checks").mkdir(parents=True, exist_ok=True)
            immutable(out / "checks" / f"{cpu.mirror_name(arm)[:-5]}_a{item['attempt']}_{tag}.json", encode(item))
    jobs, _ = plan(spec)
    for arm in spec["arms"]:
        keys = [j["key"] for j in jobs if j["arm"] == arm]
        if all(k in prior for k in keys):
            immutable(out / cpu.mirror_name(arm), encode(combine(arm, [prior[k] for k in keys])))


def collect(lane, a):
    """부록 B: charge the observed rule and provider log end when RUNNING was seen and the observed span fits;
    otherwise (RUNNING unseen, watch gap past the reservation, or releasing a hold) the full reservation.
    An overrun is a provider log time past the reservation or no provider log."""
    ledger = Ledger(DB)
    run, lane_, seconds, devices, status, ref = ledger.db.execute(
        "SELECT run,lane,seconds,devices,status,receipt FROM attempts WHERE id=?", (a,)).fetchone()
    out = folder(lane, a)
    job = json.loads((out / "job.json").read_bytes())
    if (lane_ != lane or status not in ("RUNNING", "OVERRUN") or ref.split(":")[1] != job["slug"]
            or job["run"] != run):
        raise Blocked(f"attempt {a} is {status}")
    watch(job["slug"], out / "observations.jsonl")
    observed, seen = wall(observations(out / "observations.jsonl"))
    raw = out / f"output_{time.time_ns()}"
    raw.mkdir()
    p = kaggle(["kernels", "output", job["slug"], "-p", str(raw)], 1800)
    if p.returncode:
        raise Blocked(f"download failed, rerun collect: {(p.stdout or '')[-300:]} {(p.stderr or '')[-300:]}")
    end = provider_end(raw, job["slug"])
    full = status == "OVERRUN" or ledger.held(a, "OVERRUN") or not seen or end is None or observed > seconds
    w = seconds if full else max(observed, math.ceil(end))
    record = dict(run=run, attempt=a, lane=lane, ref=ref, reserved=seconds, timeout=job["timeout"],
                  devices=devices, observed_wall=observed, running_observed=seen, provider_end=end, charge_wall=w)
    if end is None or end > seconds:
        if status == "RUNNING":
            ledger.hold(a, ref, "OVERRUN")
        immutable(ROOT / lane / f"attempt_{a}_OVERRUN_{raw.name}.json", encode(dict(record, status="OVERRUN")))
        raise Blocked(f"attempt {a}: observed {observed} s, provider end {end} s, reserved {seconds} s; "
                      "not settled, GPU submissions blocked")
    if status == "OVERRUN":
        ledger.reopen(a, ref)
    try:
        accepted, skipped = verify(ledger, a, job, raw)
    except Blocked as e:
        ledger.hold(a, ref, "HALTED")
        immutable(ROOT / lane / f"attempt_{a}_HALTED_{raw.name}.json",
                  encode(dict(record, status="HALTED", reason=str(e))))
        raise
    for key, result in accepted.items():
        if not ledger.db.execute("SELECT 1 FROM checkpoints WHERE attempt=? AND arm=?", (a, key)).fetchone():
            ledger.checkpoint(a, key, ledger.items(a, key), result)
    reserved = {k for k, in ledger.db.execute("SELECT DISTINCT arm FROM units WHERE attempt=?", (a,))}
    complete = reserved == set(accepted)
    immutable(ROOT / lane / f"attempt_{a}.json", encode(dict(
        record, status="COMPLETE" if complete else "STOPPED", charged=w * devices, accepted=sorted(accepted),
        skipped=skipped, missing=sorted(reserved - set(accepted)))))
    ledger.settle(a, ref, w * devices, complete)
    merge(lane, run, job["protocol"], ledger)
    return complete


def abandon(lane, a):
    """Close a HALTED attempt, or an UNKNOWN push shown not to have landed, at its full reserved charge with
    nothing accepted, so other work can proceed."""
    ledger = Ledger(DB)
    row = ledger.db.execute("SELECT status,receipt,charge FROM attempts WHERE id=? AND lane=? AND status IN "
                            "('HALTED','UNKNOWN') AND NOT EXISTS (SELECT 1 FROM checkpoints WHERE attempt=?)",
                            (a, lane, a)).fetchone()
    if row is None:
        raise Blocked(f"attempt {a} is not a HALTED or UNKNOWN {lane} attempt without checkpoints")
    status, ref, charge = row
    pushed = [o for o in observations(folder(lane, a) / "observations.jsonl") if o["kind"] == "push"]
    if status == "UNKNOWN" and not any(o["rc"] not in (0, None) for o in pushed):
        raise Blocked(f"attempt {a}: UNKNOWN push without a recorded error exit; it may have landed")
    immutable(ROOT / lane / f"attempt_{a}_ABANDONED.json", encode(dict(attempt=a, lane=lane, status=status, ref=ref,
                                                                        charged=charge, push=pushed)))
    ledger.abandon(a, ref)


def submit(lane, user):
    a = open_session(lane, user)
    if a is None:
        run, spec = frozen(lane)
        merge(lane, run, spec, Ledger(DB))
        print(lane, "already complete")
        return True
    push(lane, a)
    return collect(lane, a)


def times(ledger, run):
    """Time fields of the verified timing checkpoints; result rows (accuracy, predictions) are not returned."""
    return {key: dict(attempt=item["attempt"], **{k: item["result"][k] for k in ("wall", "start", "elapsed",
                                                                                "store", "device")})
            for key, item in ledger.recovered(run).items()}


def decide(ledger, run):
    """부록 A N: per lane the largest multiple of 16 (<=64) with start/load (+gates) + per-device sum of
    (longest observed unit time of each arm + longest store) + observed end/provider overhead <= lane wall,
    and the in-kernel part <= the internal exit; N is the minimum over F1 and F2. No imputation."""
    t = times(ledger, run)
    if not t:
        raise Blocked("no timing observations")
    arm_of = lambda key: re.split("[#@]", key)[0]
    longest = {}
    for key, v in t.items():
        longest[arm_of(key)] = max(longest.get(arm_of(key), 0), v["wall"])
    store = max(v["store"] for v in t.values())
    overhead = 0
    for a in {v["attempt"] for v in t.values()}:
        charge, n = ledger.db.execute("SELECT charge,devices FROM attempts WHERE id=?", (a,)).fetchone()
        overhead = max(overhead, charge / n - max(v["elapsed"] + v["store"] for v in t.values() if v["attempt"] == a))
    ready = max(v["elapsed"] + v["store"] for k, v in t.items() if arm_of(k) == "structure")
    bank_reused = "bank" in longest
    record = dict(timing=run, store=store, overhead=overhead, ready=ready, longest=longest,
                  bank_reused=bank_reused, lanes={},
                  overhead_source="ledger charge per device minus the last in-kernel store; an attempt settled at "
                                  "its full reservation (부록 B) overstates provider overhead")
    for lane in ("F1", "F2"):
        arms = lane_arms(lane, bank_reused)
        need = gates(arms) + arms
        missing = [x for x in need if x not in longest]
        info = record["lanes"][lane] = dict(arms=arms, missing=missing, n=0, need={})
        if missing:
            continue
        start = ready + sum(longest[g] + store for g in gates(arms)[1:])
        for n in (16, 32, 48, 64):
            work = [0.0] * DEVICES
            for arm in arms:
                for u in ([0] if arm == "bank" else range(n // UNIT)):
                    work[u % DEVICES] += longest[arm] + store
            inside = start + max(work)
            info["need"][n] = dict(in_kernel=inside, wall=inside + overhead)
            if inside + overhead <= WALL[lane] and inside <= WALL[lane] - MARGIN - kernel.GRACE:
                info["n"] = n
    record["N"] = min(record["lanes"][k]["n"] for k in ("F1", "F2"))
    return record


def fix_n():
    run_t, _ = recorded("timing")
    ledger = Ledger(DB)
    record = decide(ledger, run_t)
    missing = {k: v["missing"] for k, v in record["lanes"].items() if v["missing"]}
    if missing:
        raise Blocked(f"unmeasured arms, N not fixed: {missing}")
    if not record["N"]:
        raise Blocked(f"core arms do not fit a lane; no expansion: {record['lanes']}")
    immutable(ROOT / "N.json", encode(record))
    sets, sha = datasets()
    bank = None
    if record["bank_reused"]:
        data = ledger.recovered(run_t)["bank#dev"]["result"]["data"]
        bank = dict(run=run_t, sha=digest(encode(data)))
    n_sha = digest((ROOT / "N.json").read_bytes())
    for lane, split in (("F1", "gp1_f1"), ("F2", "gp1_f2")):
        freeze(lane, make(lane, sets[split][:record["N"]], lane_arms(lane, bank is not None), split=split,
                          n=record["N"], timing=run_t, n_record=n_sha, datasets=sha,
                          bank=bank if lane == "F1" else None))
    return record


def prepare():
    _, sha = datasets()
    return freeze("timing", make("timing", dev_rows(), lane_arms("timing"), split="dev[0:16]", datasets=sha))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "submit", "collect", "abandon", "n", "status"))
    p.add_argument("lane", nargs="?", choices=tuple(LIMITS))
    p.add_argument("attempt", nargs="?", type=int)
    p.add_argument("--user")
    x = p.parse_args()
    if x.command == "prepare":
        print("timing run", prepare())
    elif x.command == "submit":
        if not (x.lane and x.user):
            p.error("submit LANE --user U")
        raise SystemExit(0 if submit(x.lane, x.user) else 2)
    elif x.command == "collect":
        raise SystemExit(0 if collect(x.lane, x.attempt) else 2)
    elif x.command == "abandon":
        abandon(x.lane, x.attempt)
    elif x.command == "n":
        r = fix_n()
        print("N", r["N"], {k: v["n"] for k, v in r["lanes"].items()})
    else:
        for row in Ledger(DB).db.execute("SELECT id,run,lane,seconds,devices,status,charge,receipt FROM attempts"):
            print(*row)
        for lane in LIMITS:
            print(lane, "next reservation", budget(Ledger(DB), lane), "s wall")


if __name__ == "__main__":
    main()
