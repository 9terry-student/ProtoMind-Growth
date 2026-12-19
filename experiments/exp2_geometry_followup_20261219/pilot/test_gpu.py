"""Offline GP1 GPU-lane tests: mocked kaggle CLI; a tiny tied 28-layer Qwen3 on CPU stands in for the T4s."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

import cpu
import gpu
import kernel
from ledger import Blocked, Ledger, digest, encode

TINY = '''
import time
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
import cpu
import exp2.engine as engine

if {slow_s}:
    _compute = cpu.compute

    def compute(R, arm, rows, dev, bank=None):
        if arm == "S":
            time.sleep(1000)
        return _compute(R, arm, rows, dev, bank)

    cpu.compute = compute


def load_frozen(device="cpu"):
    tok = AutoTokenizer.from_pretrained(engine.MODEL_ID, revision=engine.REVISION, local_files_only=True)
    config = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=24, num_hidden_layers=28,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         pad_token_id=tok.pad_token_id, attn_implementation="sdpa", tie_word_embeddings=True)
    torch.random.default_generator.manual_seed(42)
    model = Qwen3ForCausalLM(config).eval()
    engine.freeze(model)
    digits = [tok.convert_tokens_to_ids(str(i)) for i in range(10)]
    with torch.no_grad():
        model.get_input_embeddings().weight[digits] *= 30
    return model.to(device), tok
'''


def done(rc, out):
    return subprocess.CompletedProcess([], rc, out, "")


class Kaggle:
    """Stands in for the kaggle CLI. `session` writes outputs synchronously; otherwise run.py really runs."""

    def __init__(self, root, session=None, push_error=None, log_end=None, push_reject=None):
        self.root, self.session, self.push_error, self.log_end = root, session, push_error, log_end
        self.push_reject = push_reject
        self.kernels, self.calls = {}, []

    def __call__(self, args, timeout):
        self.calls.append(args)
        if args[1] == "push":
            if self.push_error:
                raise self.push_error
            if self.push_reject:
                return done(1, self.push_reject)
            push = Path(args[3])
            slug = json.loads((push / "kernel-metadata.json").read_text())["id"]
            work = self.root / slug.replace("/", "_")
            work.mkdir(parents=True)
            proc = None
            if self.session:
                self.session(json.loads((push.parent / "job.json").read_bytes()), work)
            else:
                proc = subprocess.Popen([sys.executable, str(push / "run.py")], cwd=work, env=dict(
                    os.environ, GP1_WORK=str(work), TEMP=str(self.root), TMP=str(self.root)))
            self.kernels[slug] = dict(proc=proc, start=time.time(), timeout=int(args[5]), work=work, polls=0)
            return done(0, "Kernel version 1 successfully pushed.  Please check progress at https://example")
        k = self.kernels[args[2]]
        if args[1] == "status":
            k["polls"] += 1
            p = k["proc"]
            if k["polls"] == 1:
                status = "QUEUED"
            elif p is None:
                status = "COMPLETE"
            elif p.poll() is None:
                status = "RUNNING"
                if time.time() - k["start"] > k["timeout"] + 5:
                    p.kill()
                    p.wait()
                    status = "CANCEL_ACKNOWLEDGED"
            else:
                status = "COMPLETE" if p.returncode == 0 else "ERROR"
            return done(0, f'{args[2]} has status "KernelWorkerStatus.{status}"\n')
        shutil.copytree(k["work"], args[4], dirs_exist_ok=True)
        if self.log_end != "missing":
            end = self.log_end if self.log_end is not None else time.time() - k["start"]
            (Path(args[4]) / (args[2].split("/")[1] + ".log")).write_text(json.dumps(
                [dict(stream_name="stdout", time=end, data="x\n")]))
        return done(0, "Output file downloaded")


@pytest.fixture
def lane(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "ROOT", tmp_path / "gp1_gpu")
    monkeypatch.setattr(gpu, "DB", tmp_path / "state.sqlite3")
    monkeypatch.setattr(gpu, "INTERVAL", 0.5)
    monkeypatch.setattr(gpu, "LOADER", "loader.py")
    loader = tmp_path / "tiny.py"
    loader.write_text(TINY.format(slow_s=False))
    monkeypatch.setattr(gpu, "KERNEL", dict(device="cpu", threads=1, provision=[], loader=loader))
    return tmp_path


def rows(n, start=16):
    return [json.loads(x) for x in (cpu.CODE / "data/dev.jsonl").read_bytes().splitlines()[start:start + n]]


def freeze(lane_name, arms, n=32):
    fields = {}
    if lane_name != "timing":
        path = gpu.ROOT / "N.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(encode(dict(lanes={x: dict(need={str(k): dict(in_kernel=1.0, wall=float(gpu.WALL[x]))
                                                              for k in (16, 32, 48, 64)}) for x in ("F1", "F2")})))
        fields = dict(n=n, n_record=digest(path.read_bytes()))
    gpu.freeze(lane_name, gpu.make(lane_name, rows(n), arms, **fields))
    return gpu.frozen(lane_name)


def synthetic(mutate=None):
    """Kernel-format outputs without a model: DEPTH arms only need row coverage."""
    def session(job, work):
        t = [1.0]

        def emit(key, ids, data, d):
            r = dict(data=data, wall=1.0, cpu=1.0, process_peak_bytes=1, block_calls=1, row_token_layers=1,
                     device=d, start=t[0], elapsed=t[0] + 1, cuda_peak_bytes=None)
            if mutate == "elapsed" and key.startswith("NR2#"):
                r.update(start=job["timeout"], elapsed=job["timeout"] + 1)
            t[0] += 2
            body = encode(dict(run=job["run"], attempt=job["attempt"], nonce=job["nonce"], key=key, ids=ids, result=r))
            kernel.write(work / kernel.name(key), body)
            kernel.append(work / f"ev_d{d}.jsonl", dict(key=key, device=d, sha=digest(body),
                                                        stored=r["elapsed"] + .5))
            if mutate == "sha" and key.startswith("normal#"):
                (work / kernel.name(key)).write_bytes(body.replace(b'"wall":1.0', b'"wall":0.5'))

        for d in range(gpu.DEVICES):
            for c in job["checks"][str(d)]:
                ok = not (mutate == "gate" and c["arm"] == "gate2" and d == 1)
                emit(c["key"], c["ids"], dict(ok=ok, loader="loader.py", transformers="5.20.2"), d)
        for j in job["jobs"]:
            emit(j["key"], j["ids"], [dict(example_id=i, arm=j["arm"]) for i in j["ids"]], j["device"] or 0)
        kernel.write(work / "final.json", encode(dict(run=job["run"], attempt=job["attempt"], nonce=job["nonce"],
                                                      reason="done", elapsed=t[0], rcs={})))
    return session


def status(a):
    return Ledger(gpu.DB).db.execute("SELECT status,charge FROM attempts WHERE id=?", (a,)).fetchone()


def test_budget_per_lane(lane):
    l = Ledger(gpu.DB)
    probe = l.reserve("probe", "timing", 300, 2, {"p": ["t120"]})
    l.begin(probe)
    l.receipt(probe, "kaggle:probe:v1")
    l.settle(probe, "kaggle:probe:v1", 332, False)
    assert gpu.budget(l, "timing") == 734
    for name, wall, first in (("timing", 734, 734), ("F1", 3150, 3150), ("F2", 3150, 3150)):
        assert gpu.budget(l, name) == first
        with pytest.raises(Blocked, match="budget"):
            l.reserve(name, name, wall + 1, 2, {"x": ["a"]})
        a = l.reserve(name, name, wall, 2, {"x": ["a"]})
        l.begin(a)
        l.receipt(a, "r")
        l.settle(a, "r", wall * 2, False)
        assert gpu.budget(l, name) == 0
    assert l.db.execute("SELECT sum(charge) FROM attempts WHERE lane!='cpu'").fetchone() == (14400,)
    freeze("F2", ["normal"])
    with pytest.raises(Blocked, match="no usable F2 budget"):
        gpu.open_session("F2", "u")


def test_lost_push_is_unknown_and_blocks(lane, monkeypatch):
    freeze("F2", ["normal"])
    monkeypatch.setattr(gpu, "kaggle", Kaggle(lane / "k", push_error=subprocess.TimeoutExpired("kaggle", 600)))
    with pytest.raises(Blocked, match="UNKNOWN"):
        gpu.submit("F2", "u")
    assert status(1) == ("UNKNOWN", 2 * gpu.WALL["F2"])
    freeze("F1", ["A"])
    with pytest.raises(Blocked, match="unresolved"):
        gpu.open_session("F1", "u")
    with pytest.raises(Blocked, match="may have landed"):
        gpu.abandon("F2", 1)
    assert status(1) == ("UNKNOWN", 2 * gpu.WALL["F2"])


def test_rejected_push_is_abandoned_at_full_charge(lane, monkeypatch):
    freeze("F2", ["normal"])
    monkeypatch.setattr(gpu, "kaggle", Kaggle(lane / "k", push_reject="400 Client Error: Bad Request"))
    with pytest.raises(Blocked, match="UNKNOWN"):
        gpu.submit("F2", "u")
    gpu.abandon("F2", 1)
    assert status(1) == ("STOPPED", 2 * gpu.WALL["F2"])
    record = json.loads((gpu.ROOT / "F2/attempt_1_ABANDONED.json").read_bytes())
    assert record["status"] == "UNKNOWN" and record["push"][0]["rc"] == 1
    freeze("F1", ["A"])
    assert gpu.open_session("F1", "u") == 2


def test_script_size_guard_releases_reservation(lane, monkeypatch):
    freeze("F2", ["normal"])
    monkeypatch.setattr(gpu, "MAX_SCRIPT", 1000)
    with pytest.raises(Blocked, match="kernel script"):
        gpu.open_session("F2", "u")
    assert status(1) == ("STOPPED", 0)


def test_bank_pack_is_exact_for_float32_only():
    import array
    exact = [float(x) for x in array.array("f", [0.1, -3.5, 1e-7, 12345.678])]
    bank = [dict(example_id="d", token_id=3, position=0, post=exact)]
    packed = kernel.pack(bank)
    assert isinstance(packed[0]["post"], str) and kernel.unpack(packed) == bank
    assert kernel.unpack(kernel.pack([dict(bank[0], post=[0.1])])) != [dict(bank[0], post=[0.1])]


def test_wall_rule():
    push = dict(kind="push", t0=0, interval=15)
    obs = lambda *s: [push] + [dict(kind="status", t0=a, t1=b, status=c) for a, b, c in s]
    assert gpu.wall(obs((1880, 1881, "QUEUED"), (1895, 1896, "RUNNING"),
                        (2015, 2016, "RUNNING"), (2030, 2030.7, "CANCEL_ACKNOWLEDGED"))) == (166, True)
    assert gpu.wall(obs((1700, 1701, "QUEUED"), (1895, 1896, "RUNNING"), (2030, 2030.7, "COMPLETE"))) == (331, True)
    assert gpu.wall(obs((100, 101, "QUEUED"), (300, 300.2, "COMPLETE"))) == (201, False)


def seen_session(lane, monkeypatch, log_end, gap):
    """RUNNING observed, then no observation for `gap` seconds, then COMPLETE."""
    run, _ = freeze("F2", ["normal"])
    monkeypatch.setattr(gpu, "kaggle", Kaggle(lane / "k", session=synthetic(), log_end=log_end))
    a = gpu.open_session("F2", "u")
    gpu.push("F2", a)
    t = time.time()
    path = gpu.folder("F2", a) / "observations.jsonl"
    kernel.append(path, dict(kind="status", t0=t, t1=t + 1, status="RUNNING"))
    kernel.append(path, dict(kind="status", t0=t + gap, t1=t + gap + 1, status="COMPLETE"))
    return run, a


def test_provider_overrun_is_held_unsettled_and_blocks(lane, monkeypatch):
    run, a = seen_session(lane, monkeypatch, log_end=3200.0, gap=3200)
    with pytest.raises(Blocked, match="observed 320[23] s, provider end 3200.0"):
        gpu.collect("F2", a)
    assert status(a) == ("OVERRUN", 6300)
    assert not Ledger(gpu.DB).recovered(run)
    gpu.kaggle.log_end = "missing"
    with pytest.raises(Blocked, match="provider end None"):
        gpu.collect("F2", a)
    assert status(a) == ("OVERRUN", 6300)
    assert len(list((gpu.ROOT / "F2").glob(f"attempt_{a}_OVERRUN_*.json"))) == 2
    freeze("F1", ["A"])
    with pytest.raises(Blocked, match="unresolved"):
        gpu.open_session("F1", "u")


def test_watch_gap_after_running_charges_full_reservation(lane, monkeypatch):
    run, a = seen_session(lane, monkeypatch, log_end=140.0, gap=3601)
    assert gpu.collect("F2", a)
    assert status(a) == ("COMPLETE", 6300)


def test_seen_run_charges_observed_and_provider_end(lane, monkeypatch):
    run, a = seen_session(lane, monkeypatch, log_end=140.4, gap=100)
    assert gpu.collect("F2", a)
    assert status(a) == ("COMPLETE", 2 * 141)


def test_reservation_sized_from_n_record(lane):
    path = gpu.ROOT / "N.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(dict(lanes={"F2": dict(need={"32": dict(in_kernel=300.0, wall=700.2)})})))
    gpu.freeze("F2", gpu.make("F2", rows(32), ["normal"], n=32, n_record=digest(path.read_bytes())))
    a = gpu.open_session("F2", "u")
    job = json.loads((gpu.folder("F2", a) / "job.json").read_bytes())
    assert (job["seconds"], job["timeout"]) == (701, 626)
    path.write_bytes(b"{}")
    with pytest.raises(Blocked, match="N record changed"):
        gpu.open_session("F2", "u")


def test_halted_attempt_abandoned_at_full_charge(lane, monkeypatch):
    run, _ = freeze("F2", ["normal", "NR2"])
    monkeypatch.setattr(gpu, "kaggle", Kaggle(lane / "k", session=synthetic("gate")))
    with pytest.raises(Blocked, match="device 1 failed"):
        gpu.submit("F2", "u")
    assert status(1)[0] == "HALTED"
    gpu.abandon("F2", 1)
    assert status(1) == ("STOPPED", 6300)
    assert not Ledger(gpu.DB).recovered(run)
    with pytest.raises(Blocked, match="not a HALTED or UNKNOWN F2"):
        gpu.abandon("F2", 1)
    freeze("F1", ["A"])
    assert gpu.open_session("F1", "u") == 2


def test_interrupted_release_still_charges_full(lane, monkeypatch):
    run, a = seen_session(lane, monkeypatch, log_end="missing", gap=100)
    with pytest.raises(Blocked, match="provider end None"):
        gpu.collect("F2", a)
    gpu.kaggle.log_end = 140.0
    real = gpu.verify

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(gpu, "verify", interrupted)
    with pytest.raises(KeyboardInterrupt):
        gpu.collect("F2", a)
    assert status(a)[0] == "RUNNING"
    monkeypatch.setattr(gpu, "verify", real)
    assert gpu.collect("F2", a)
    assert status(a) == ("COMPLETE", 6300)


def unseen_session(lane, monkeypatch, log_end):
    """QUEUED, then status errors (no RUNNING) for longer than the reservation, then COMPLETE."""
    run, _ = freeze("F2", ["normal"])
    monkeypatch.setattr(gpu, "kaggle", Kaggle(lane / "k", session=synthetic(), log_end=log_end))
    a = gpu.open_session("F2", "u")
    gpu.push("F2", a)
    t = time.time()
    path = gpu.folder("F2", a) / "observations.jsonl"
    kernel.append(path, dict(kind="status", t0=t, t1=t + 1, status="QUEUED"))
    kernel.append(path, dict(kind="status", t0=t + 800, t1=t + 801, status=None, rc=1))
    kernel.append(path, dict(kind="status", t0=t + 4000, t1=t + 4001, status="COMPLETE"))
    return run, a


def test_unobserved_run_charges_full_reservation(lane, monkeypatch):
    run, a = unseen_session(lane, monkeypatch, log_end=140.0)
    assert gpu.collect("F2", a)
    assert status(a) == ("COMPLETE", 2 * gpu.WALL["F2"])
    record = json.loads((gpu.ROOT / f"F2/attempt_{a}.json").read_bytes())
    assert not record["running_observed"] and record["provider_end"] == 140.0 and record["observed_wall"] > 3150
    assert {k for k in Ledger(gpu.DB).recovered(run) if "@" not in k} == {"normal#0", "normal#1"}


def test_provider_log_past_reservation_or_missing_is_overrun(lane, monkeypatch):
    _, a = unseen_session(lane, monkeypatch, log_end=gpu.WALL["F2"] + 1.0)
    with pytest.raises(Blocked, match="provider end 3151.0"):
        gpu.collect("F2", a)
    assert status(a) == ("OVERRUN", 6300)
    gpu.kaggle.log_end = 140.0
    assert gpu.collect("F2", a)
    assert status(a) == ("COMPLETE", 6300)


def test_held_overrun_reopens_only_at_full_charge(lane, monkeypatch):
    run, a = unseen_session(lane, monkeypatch, log_end=140.0)
    Ledger(gpu.DB).hold(a, f"kaggle:u/gp1-f2-a{a}:v1", "OVERRUN")
    assert gpu.collect("F2", a)
    assert status(a) == ("COMPLETE", 6300)


@pytest.mark.parametrize("mutate,match", [("sha", "sha mismatch normal#"), ("elapsed", "elapsed or device NR2#"),
                                          ("gate", "device 1 failed")])
def test_collected_results_verified_before_checkpoint(lane, monkeypatch, mutate, match):
    run, _ = freeze("F2", ["normal", "NR2"])
    monkeypatch.setattr(gpu, "kaggle", Kaggle(lane / "k", session=synthetic(mutate)))
    with pytest.raises(Blocked, match=match):
        gpu.submit("F2", "u")
    assert status(1)[0] == "HALTED"
    assert not Ledger(gpu.DB).recovered(run)
    freeze("F1", ["A"])
    with pytest.raises(Blocked, match="unresolved"):
        gpu.open_session("F1", "u")


def test_clean_synthetic_session_settles_and_merges(lane, monkeypatch):
    run, spec = freeze("F2", ["normal", "NR2"])
    monkeypatch.setattr(gpu, "kaggle", Kaggle(lane / "k", session=synthetic()))
    assert gpu.submit("F2", "u")
    st, charge = status(1)
    assert st == "COMPLETE" and 0 < charge <= 2 * gpu.WALL["F2"] and charge % 2 == 0
    job = json.loads((gpu.folder("F2", 1) / "job.json").read_bytes())
    assert job["timeout"] == gpu.WALL["F2"] - 75 and job["seconds"] == gpu.WALL["F2"]
    assert [j["device"] for j in job["jobs"]] == [0, 1, 0, 1]
    meta = json.loads((gpu.folder("F2", 1) / "push/kernel-metadata.json").read_bytes())
    assert meta["enable_internet"] and meta["enable_gpu"] and meta["id"] == "u/gp1-f2-a1"
    assert gpu.open_session("F2", "u") is None


def test_n_reads_only_time_fields_and_never_imputes(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "DB", tmp_path / "x")

    def timing(path, poison, drop=()):
        l = Ledger(path)
        arms = [x for x in gpu.lane_arms("timing") if x not in drop]
        keys = {f"{x}#0" if x != "bank" else "bank#dev": x for x in arms}
        keys.update({f"{g}@nd{d}": g for g in gpu.CHECKS for d in range(2)})
        a = l.reserve("timing-run", "timing", 734, 2, {k: ["i"] for k in keys})
        l.begin(a)
        l.receipt(a, "r")
        wall = lambda x: dict(structure=190, gate1=10, gate2=20, bank=4, A=170).get(
            x, 170 if x in cpu.FULL else 5 if x in cpu.LOCAL else 10)
        for k, x in keys.items():
            l.checkpoint(a, k, ["i"], dict(data=poison, wall=wall(x), start=0, elapsed=wall(x) + 10 * (x == "structure"),
                                           store=.5, device=0, pred=poison))
        l.settle(a, "r", 2 * 700, True)
        return gpu.decide(l, "timing-run")

    one = timing(tmp_path / "a", {"pred": 7, "correct": True})
    two = timing(tmp_path / "b", "POISON")
    assert one == two
    assert one["ready"] == 200.5 and one["overhead"] == 700 - 200.5 and one["bank_reused"]
    assert (one["lanes"]["F1"]["n"], one["lanes"]["F2"]["n"], one["N"]) == (32, 64, 32)
    gap = timing(tmp_path / "c", 0, drop=("D",))
    assert gap["lanes"]["F1"]["missing"] == ["D"] and gap["lanes"]["F1"]["n"] == 0 and gap["N"] == 0


def test_two_devices_deadline_resume_and_mirror(lane, monkeypatch):
    """Session 1 is cut by the in-kernel deadline inside S; session 2's payload holds only the S units."""
    arms = ["A", "normal", "N:0.5", "bank", "S"]
    run, spec = freeze("F1", arms)
    monkeypatch.setattr(gpu, "WALL", dict(gpu.WALL, F1=120))
    slow = lane / "slow.py"
    slow.write_text(TINY.format(slow_s=True))
    fast = gpu.KERNEL["loader"]
    monkeypatch.setattr(gpu, "KERNEL", dict(gpu.KERNEL, loader=slow))
    fake = Kaggle(lane / "k")
    monkeypatch.setattr(gpu, "kaggle", fake)
    assert gpu.submit("F1", "u") is False
    st, charge = status(1)
    assert st == "STOPPED" and 0 < charge <= 240
    work = fake.kernels["u/gp1-f1-a1"]["work"]
    final = json.loads((work / "final.json").read_bytes())
    assert final["reason"] == "deadline" and 45 - 10 <= final["elapsed"] < 45 - 10 + 3
    outputs = sorted(p.name for p in work.glob("u_*"))
    assert not [p for p in outputs if p.endswith(".part")]
    devices = {}
    for p in work.glob("u_*.json"):
        item = json.loads(p.read_bytes())
        assert 0 < item["result"]["elapsed"] <= 45
        devices[item["key"]] = item["result"]["device"]
    assert {k: v for k, v in devices.items() if "@" not in k} == {
        "A#0": 0, "A#1": 1, "normal#0": 0, "normal#1": 1, "N:0.5#0": 0, "N:0.5#1": 1, "bank#dev": 0}
    record = json.loads((gpu.ROOT / "F1/attempt_1.json").read_bytes())
    assert record["missing"] == ["S#0", "S#1"] and record["status"] == "STOPPED"
    mirrors = sorted(p.name for p in (gpu.ROOT / "F1").glob("[0-9][0-9]_*.json"))
    assert mirrors == sorted(cpu.mirror_name(x) for x in arms if x != "S")

    monkeypatch.setattr(gpu, "KERNEL", dict(gpu.KERNEL, loader=fast))
    assert gpu.submit("F1", "u") is True
    job = json.loads((gpu.folder("F1", 2) / "job.json").read_bytes())
    assert [j["key"] for j in job["jobs"]] == ["S#0", "S#1"] and job["bank"] is not None
    assert set(job["units"]) == {"0", "1"}
    assert status(2)[0] == "COMPLETE"
    ids = [r["example_id"] for r in spec["rows"]]
    for x in arms:
        body = (gpu.ROOT / "F1" / cpu.mirror_name(x)).read_bytes()
        item = json.loads(body)
        assert encode(item) == body and set(item) == {"attempt", "arm", "ids", "result"} and item["arm"] == x
        assert set(item["result"]) >= {"data", "wall", "cpu", "process_peak_bytes", "block_calls", "row_token_layers"}
        if x != "bank":
            assert item["ids"] == ids and [r["example_id"] for r in item["result"]["data"]] == ids
        assert item["attempt"] == (2 if x == "S" else 1)
    assert len(list((gpu.ROOT / "F1/checks").glob("*.json"))) == 2 * 3 * 2
    assert gpu.open_session("F1", "u") is None
