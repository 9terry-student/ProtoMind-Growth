"""Phase F: continuous life with autonomous boundaries, questions and natural memory formation.
Usage: python life_edi.py <stage> <run> [roots]"""
from concurrent.futures import ProcessPoolExecutor
import sys
import time

from common_edi import dump, roots, run_path, seed, sha
import numpy as np

from core_edi import Core, Env
from core_mdi import features
from learn_akt import centred
from life_akt import CTX, schedule
from world_akt import D, Laws, PANEL, POLICY

ARMS = {"True_Passive": ("true", "Passive", None), "True_EDI": ("true", "EDIA", None),
        "Auto_Passive_Plain": ("auto", "Passive", "plain"), "Auto_EDI_PV": ("auto", "EDIA", "pv"),
        "Auto_EDI_Plain": ("auto", "EDIA", "plain"), "Auto_Passive_PV": ("auto", "Passive", "pv")}
STORE_MIN = 48       # F4: a context model becomes knowledge only after >= 48 rows
Q = 8


def run(arm, seq, root):
    boundary, kind, det = ARMS[arm]
    n = CTX * len(seq)
    env = Env(("edi-life", root), n, lambda t: seq[t // CTX][1], POLICY, tuple(range(5)))
    P = features(PANEL)
    bank, store_log, alarms = [], [], []
    mk = lambda start: Core([None] + [b["fit"] for b in bank], tuple(range(5)), (root, arm, start))
    core, start = mk(0), 0
    log = []                       # every observed row [t,a,s1,s2,y,asked]
    S = 0.; last_zero = 0; sel = [False, False]; asked_at = []; s2 = .004; Ainv = np.eye(D) / .65; w = np.zeros(D); centre = 0
    panel = {i: [] for i in range(len(seq))}
    cpu = 0
    for t in range(n):
        tk = time.process_time_ns()
        if t % 8 == 0:             # packet start: refresh model, scale, selection
            if len(core.C) > 1 and ((core.n >= 16 and not sel[0]) or (core.n >= 24 and not sel[1])):
                centre = core.probe_select(); sel = [core.n >= 16, core.n >= 24]
            w = core.model(centre) if core.n else (np.zeros(D) if centre == 0 else core.C[centre])
            if core.n >= 2:
                Ainv = np.linalg.inv(core.XtX + .65 * np.eye(D))
                rss = core.yy - 2 * w @ core.Xty + w @ core.XtX @ w
                s2 = max(.0025, rss / max(1., core.n - float(np.trace(Ainv @ core.XtX))))
            k = t // CTX
            if t - k * CTX < 64:
                panel[k].append(float(np.mean((np.clip(P @ w, -1, 1) - P @ seq[k][1]) ** 2)))   # evaluator only
        s = env.sensors(t); a0 = env.default(t)
        slot = core.n - 16
        a, asked = core.choose(kind, s, a0, slot, Q) if (kind != "Passive" and 0 <= slot < Q) else (a0, False)
        x = features(np.array([[a, s[0], s[1]]], float))[0]
        pred = float(np.clip(x @ w, -1, 1))
        y = env.act(t, a)
        core.observe(t, a, s, y, asked); core.asks += asked
        if asked:
            asked_at.append((t, start))
        log.append(core.rows[-1])
        cut = None
        if boundary == "true":
            if (t + 1) % CTX == 0 and t + 1 < n:
                cut = t + 1
        elif core.n >= 32:
            z = (y - pred) ** 2 / (s2 * (1 + (x @ Ainv @ x if det == "pv" else 0.))) - 3.
            S = max(0., S + z)
            if S == 0.:
                last_zero = t + 1
            if S >= 25.:
                cut = max(last_zero, start + 24)
                alarms.append([t + 1, cut])
        if cut is not None:
            old = [r for r in log if start <= r[0] < cut]
            if len(old) >= STORE_MIN:
                xs = features(np.array(old, float)[:, 1:4]); ys = np.array(old, float)[:, 4]
                fit = centred(xs, ys, None if centre == 0 else core.C[centre])
                labs = [r[0] // CTX for r in old]
                bank.append({"fit": fit})
                store_log.append({"t": t + 1, "rows": len(old), "majority_share": max(labs.count(v) for v in set(labs)) / len(labs),
                                  "label": seq[max(set(labs), key=labs.count)][0], "parent": int(centre)})
            start = cut
            core = mk(start)
            for r in log:
                if r[0] >= start:
                    core.observe(r[0], r[1], (r[2], r[3]), r[4], r[5])
            S, last_zero, centre, sel = 0., start, 0, [False, False]
        cpu += time.process_time_ns() - tk
    changes = [k * CTX for k in range(1, len(seq))]
    hit = lambda a: any(c <= a[0] < c + 32 for c in changes)
    return {"panel_ctx": {k: float(np.mean(v)) for k, v in panel.items()}, "alarms": alarms,
            "false_alarms": sum(not hit(a) for a in alarms), "missed": None if boundary == "true" else sum(not any(c <= a[0] < c + 32 for a in alarms) for c in changes),
            "stored": store_log, "contaminated": sum(e["majority_share"] < .75 for e in store_log),
            "asks": int(sum(r[5] for r in log)), "asks_outside_estimated_context": int(sum(t // CTX != st // CTX for t, st in asked_at)), "cpu_ns": cpu}


def job(stage, root, out):
    laws = Laws(root, tag="edi-laws-life")
    g = np.random.default_rng(seed("edi-life-schedule", root))
    seq, parent_of = schedule(laws, g)
    assert all(laws.check(w) for _, w in seq)
    res = {"root": root, "stage": stage, "schedule": [s for s, _ in seq], "arms": {a: run(a, seq, root) for a in ARMS}}
    arrays = {f"law_{i}": w for i, (_, w) in enumerate(seq)}
    ck = out / f"root_{root}.npz"
    np.savez_compressed(ck, **arrays)
    res["checkpoint"] = {"file": ck.name, "sha256": sha(ck.read_bytes()), "content": "evaluator laws only"}
    dump(out / f"root_{root}.json", res)
    return root


if __name__ == "__main__":
    stage, run_id = sys.argv[1], sys.argv[2]
    rr = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(roots(stage))
    out = run_path(run_id, f"EDI continuous life ({stage})", ["common_edi.py", "core_edi.py", "life_edi.py"])
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        done = list(ex.map(job, [stage] * len(rr), rr, [out] * len(rr)))
    dump(out / "completion.json", {"roots": done, "elapsed": time.perf_counter() - t})
