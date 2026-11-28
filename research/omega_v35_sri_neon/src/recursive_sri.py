"""Phase D: self-confirmation of recursive structure updating. Researcher intervention injects a wrong
first structure (labelled; never pooled with natural lives); v3.4 update rules then run unchanged:
Fixed (never updates), Flat (raw segment fits), Recursive (fits regularised toward the live frame),
Combined (equal average of raw and assisted fits). Evaluator-only truth measures where structures move.
Usage: python recursive_sri.py <stage> <run_id> [families] [roots]"""
from concurrent.futures import ProcessPoolExecutor
import sys
import time

from common_sri import STUDY, array_hash, check_root, dump, roots, run_path, seed, sha
import numpy as np

from core_csi import Core, Frame, flat, mse
from guard_csi import matched_iso
from world_csi import KINDS, design, dims
from world_sri import make
from audit_sri import oracle_subspace, coverage

FAMILIES = ("linear", "nonlinear", "partial")
INJECT = ("none", "orthogonal", "random", "half")
ARMS = ("Fixed", "Flat", "Recursive", "Combined")


class Combined(Core):
    def __init__(self):
        super().__init__("Recursive")

    def end_segment(self, point):
        n = self.segment_count
        super().end_segment(point)
        if self.segment_count > n:
            s = self.segments[-1]
            s["assisted"] = {k: .5 * (s["fits"][k] + s["assisted"][k]) for k in KINDS}


def make_core(arm):
    return {"Fixed": lambda: Core("First"), "Flat": lambda: Core("Flat"), "Recursive": lambda: Core("Recursive"),
            "Combined": Combined}[arm]()


def wrong_frame(kind, truth, how, rng):
    D, r = truth.shape
    comp = np.linalg.qr(np.concatenate((truth, rng.normal(size=(D, D))), axis=1))[0][:, r:]
    if how == "orthogonal":
        b = comp[:, :r]
    elif how == "random":
        b = np.linalg.qr(rng.normal(size=(D, r)))[0]
    else:  # half: one true direction kept, the rest replaced by orthogonal directions
        b = np.concatenate((truth[:, :1], comp[:, :r - 1]), axis=1)
    b = np.ascontiguousarray(b); b.flags.writeable = False
    return Frame(kind, b, 0, "INJECTED")


def job(stage, family, root, out):
    check_root(stage, root)
    world = make(family, root)
    truth = {}
    for k in KINDS:
        vt, s, en = oracle_subspace(world, k)
        truth[k] = vt[:(2 if family == "linear" else 3)].T
    inj_kind = "linear" if family == "linear" else "nonlinear"
    stream = list(world.packet())
    x = np.stack([a for a, _ in stream]); y = np.array([b for _, b in stream])
    rng = np.random.default_rng(seed("sri-inject", root, family))
    wrongs = {h: wrong_frame(inj_kind, truth[inj_kind], h, rng) for h in INJECT[1:]}
    cores = {("none", a): make_core(a) for a in ARMS}
    for h, w in wrongs.items():
        for a in ARMS:
            c = make_core(a)
            c.live = w
            cores[(h, a)] = c
    cores[("none", "Direct")] = Core("Direct")
    held = {k: [] for k in cores}
    for i in range(0, len(y), 8):
        if i % 32 == 0:
            k = world.schedule[sum(i >= b for b in world.edges[1:])][1]
            q, tq = world.panel(1600 + i, k, 64, True)
            for key, c in cores.items():
                held[key].append(mse(c.predict(q), tq))
        for c in cores.values():
            c.observe(x[i:i + 8], y[i:i + 8])
    res = {"family": family, "root": root, "stage": stage, "train_sha": array_hash([x, y]), "lives": {}}
    arrays = {}
    for (h, a), c in cores.items():
        frames = []
        W = wrongs.get(h)
        for j, f in enumerate(c.archive):
            row = {"seen": f.created, "kind": f.kind, "rank": f.rank, "parent": f.parent, **coverage(f.basis, truth[f.kind])}
            if W is not None and f.kind == W.kind:
                row["wrong_retained"] = float(np.trace(W.basis.T @ f.basis @ f.basis.T @ W.basis) / W.rank)
            frames.append(row)
            arrays[f"{h}/{a}/frame{j}"] = f.basis
        live = c.live
        assay = []
        for p in (13, 14, 15, 16, 17):
            tr, ty = world.panel(881 + p, p, 16)
            q, tq = world.panel(919 + p, p, 128, True)
            kk = live.kind if live is not None else inj_kind
            row = {"task": p, "group": world.group(p)}
            for n in (4, 8, 16):
                d = flat(tr[:n], ty[:n], q, kk)
                row[n] = {"live": mse(d if live is None else live.predict(tr[:n], ty[:n], q), tq),
                          "iso": mse(d if live is None else matched_iso(live, tr[:n], ty[:n], q), tq),
                          "direct": mse(d, tq)}
            assay.append(row)
        live_cov = None if live is None else {**coverage(live.basis, truth[live.kind]),
                                               **({"wrong_retained": float(np.trace(W.basis.T @ live.basis @ live.basis.T @ W.basis) / W.rank)}
                                                  if W is not None and live.kind == W.kind else {})}
        res["lives"][f"{h}/{a}"] = {"inject": h, "arm": a, "commits": frames, "final_live": live_cov,
                                    "final_is_injected": live is not None and live.parent == "INJECTED",
                                    "held_mean": float(np.mean(held[(h, a)])), "assay": assay,
                                    "parent_use": sum(f.parent not in (None, "INJECTED") for f in c.archive),
                                    "cpu": dict(c.cpu)}
    for h, w in wrongs.items():
        arrays[f"injected/{h}"] = w.basis
        res.setdefault("injected", {})[h] = coverage(w.basis, truth[inj_kind])
    ck = out / f"{family}__{root}.npz"
    np.savez_compressed(ck, **arrays) if arrays else np.savez_compressed(ck, empty=np.zeros(1))
    res["checkpoint"] = {"file": ck.name, "sha256": sha(ck.read_bytes())}
    dump(out / f"{family}__{root}.json", res)
    return family, root


if __name__ == "__main__":
    stage, run = sys.argv[1], sys.argv[2]
    fams = sys.argv[3].split(",") if len(sys.argv) > 3 else FAMILIES
    rr = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(roots(stage))
    extra = [STUDY / "contracts/RECURSIVE_CONTRACT.json"] if (STUDY / "contracts/RECURSIVE_CONTRACT.json").exists() else []
    out = run_path(run, f"Phase D recursive self-confirmation ({stage})", ["common_sri.py", "world_sri.py", "audit_sri.py", "recursive_sri.py"], extra)
    jobs = [(stage, f, r, out) for r in rr for f in fams]
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        for res in ex.map(job, *zip(*jobs)):
            print(*res, flush=True)
    dump(out / "completion.json", {"jobs": len(jobs), "failed": 0, "elapsed": time.perf_counter() - t})
