"""Platform audit: re-execute frozen v3.4 csiRep001 and csiGuard003 lives on linux and compare
with the archived win32 records event by event. No v3.4 file is modified; outputs go to runs/."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

from common_sri import CSI, STUDY, dump, run_path, sha
import numpy as np

ARCHIVE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/claude/v34in/cpu/runs")
CKPT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/claude/ckpt/runs")


def compare_arms(a, b, ck_a, ck_b):
    out = {}
    for arm in b["arms"]:
        A, B = a["arms"][arm], b["arms"][arm]
        ev_a = [(e["event"], e.get("seen"), e.get("kind"), e.get("rank")) for e in A["events"]]
        ev_b = [(e["event"], e.get("seen"), e.get("kind"), e.get("rank")) for e in B["events"]]
        held_a = np.array([r["mse"] if isinstance(r, dict) else r for r in A["held"]])
        held_b = np.array([r["mse"] if isinstance(r, dict) else r for r in B["held"]])
        basis = []
        for j, _ in enumerate(B["witnesses"]):
            k = f"{arm}/frame{j}/basis"
            if ck_a is not None and ck_b is not None and k in ck_a and k in ck_b:
                x, y = ck_a[k], ck_b[k]
                # bases are defined up to column sign from SVD
                basis.append(float(min(np.abs(x - y).max(), np.abs(x + y).max(),
                                       np.abs(np.abs(x) - np.abs(y)).max())))
        out[arm] = {"events_identical": ev_a == ev_b, "n_events": len(ev_b),
                    "commits_identical": len(A["witnesses"]) == len(B["witnesses"]),
                    "held_max_abs": float(np.abs(held_a - held_b).max()) if len(held_b) else 0.,
                    "basis_max_abs": max(basis) if basis else None}
    return out


def rep_job(path):
    import life_csi as L
    b = json.loads(path.read_bytes())
    thr = json.loads((CSI / "TARGETS_FROZEN.json").read_bytes())["thresholds"]
    with tempfile.TemporaryDirectory() as d:
        L.study_job("replication", b["family"], b["root"], Path(d), thr[b["family"]])
        p = Path(d) / path.name
        a = json.loads(p.read_bytes())
        with np.load(p.with_suffix(".npz")) as za, np.load(CKPT / "csiRep001" / path.with_suffix(".npz").name) as zb:
            ca = {k: za[k] for k in za.files if k.endswith("basis")}
            cb = {k: zb[k] for k in zb.files if k.endswith("basis")}
            stream = float(np.abs(za["stream_y"] - zb["stream_y"]).max())
    return {"run": "csiRep001", "family": b["family"], "root": b["root"],
            "train_sha_identical": a["train_sha"] == b["train_sha"], "stream_y_max_abs": stream,
            "arms": compare_arms(a, b, ca, cb)}


def guard_job(path):
    import guard_csi as G
    b = json.loads(path.read_bytes())
    with tempfile.TemporaryDirectory() as d:
        G.experiment(b["family"], b["root"], Path(d))
        p = Path(d) / path.name
        a = json.loads(p.read_bytes())
        with np.load(p.with_suffix(".npz")) as za, np.load(CKPT / "csiGuard003" / path.with_suffix(".npz").name) as zb:
            ca = {k: za[k] for k in za.files if k.endswith("basis")}
            cb = {k: zb[k] for k in zb.files if k.endswith("basis")}
    return {"run": "csiGuard003", "family": b["family"], "root": b["root"],
            "train_sha_identical": a["train_sha"] == b["train_sha"], "arms": compare_arms(a, b, ca, cb)}


if __name__ == "__main__":
    out = run_path("sriParity001", "linux re-execution of frozen v3.4 lives", ["parity_sri.py", "common_sri.py"],
                   [CSI / "src/life_csi.py", CSI / "src/guard_csi.py"])
    reps = sorted((ARCHIVE / "csiRep001").glob("*__*.json"))
    guards = sorted((ARCHIVE / "csiGuard003").glob("*__*.json"))
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(rep_job, reps)) + list(ex.map(guard_job, guards))
    summary = {}
    for run in ("csiRep001", "csiGuard003"):
        r = [x for x in rows if x["run"] == run]
        arms = [a for x in r for a in x["arms"].values()]
        summary[run] = {"lives": len(r), "train_sha_identical": sum(x["train_sha_identical"] for x in r),
                        "arm_lives": len(arms), "events_identical": sum(a["events_identical"] for a in arms),
                        "commits_identical": sum(a["commits_identical"] for a in arms),
                        "held_max_abs": max(a["held_max_abs"] for a in arms),
                        "basis_max_abs": max([a["basis_max_abs"] for a in arms if a["basis_max_abs"] is not None] or [0.]),
                        "non_identical": [(x["family"], x["root"], k) for x in r for k, a in x["arms"].items()
                                          if not a["events_identical"]]}
    dump(out / "raw.json", rows)
    dump(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))
