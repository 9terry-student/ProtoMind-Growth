"""Phase G: same-stream resource comparison. A direct learner reinvests the CPU that the SRIK bank spent
(v3.4 resource_csi.Reinvestment search over dictionaries/windows/penalties, strictly past validation),
on the identical recorded stream of each Phase B replication life. Exposure is identical by construction;
CPU is matched; outputs are paired with the Phase B arms. Usage: python resource_sri.py <phaseB_run> <run_id>"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from common_sri import CSI, STUDY, array_hash, dump, run_path, sha
import numpy as np

from core_csi import mse, reg
from resource_csi import Reinvestment
from world_csi import design
from world_sri import make


def job(path):
    rec = json.loads(path.read_bytes())
    ck = path.with_suffix(".npz")
    assert sha(ck.read_bytes()) == rec["checkpoint"]["sha256"]
    with np.load(ck) as z:
        x, y = z["stream_x"], z["stream_y"]
    assert array_hash([x, y]) == rec["train_sha"]
    world = make(rec["family"], rec["root"])
    budget = float(sum(rec["arms"]["SRIK"]["cpu"].values()))
    core = Reinvestment()
    packets = (len(y) + 7) // 8
    held = []
    for j, i in enumerate(range(0, len(y), 8)):
        if i % 32 == 0:
            k = world.schedule[sum(i >= b for b in world.edges[1:])][1]
            q, tq = world.panel(1600 + i, k, 64, True)
            u, tu = world.panel(2600 + i, k, 64)
            held.append({"seen": i, "mse": mse(core.predict(q), tq), "ordinary": mse(core.predict(u), tu)})
        core.observe(x[i:i + 8], y[i:i + 8])
        core.invest(budget * (j + 1) / packets)
    novel = []
    kind, _, pen = core.pick if core.pick is not None else ("nonlinear", 0, .25)
    for p in (13, 14, 15, 16, 17):
        tr, ty = world.panel(881 + p, p, 16)
        q, t = world.panel(919 + p, p, 128, True)
        novel.append({n: mse(design(q, kind) @ reg(design(tr[:n], kind), ty[:n], pen), t) for n in (4, 8, 16)})
    return {"family": rec["family"], "root": rec["root"], "cpu": float(sum(core.cpu.values())), "cpu_target": budget,
            "cpu_categories": dict(core.cpu), "held": held, "novel": novel, "pick": list(core.pick) if core.pick else None,
            "candidates_evaluated": core.evaluated, "source_sha": sha(path.read_bytes())}


if __name__ == "__main__":
    src, run = sys.argv[1], sys.argv[2]
    out = run_path(run, "Phase G CPU-matched direct reinvestment on Phase B streams", ["common_sri.py", "resource_sri.py"],
                   [CSI / "src/resource_csi.py"])
    paths = sorted((STUDY / "runs" / src).glob("*__*.json"))
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(job, paths))
    dump(out / "raw.json", rows)
    print(len(rows))
