
"""Numeric cold-start prototype with residual-triggered memory and route ablation."""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0] = ["/repo", "/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check, digest, encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
import numpy as np

ARMS = ("branch", "route_block", "growth_block", "overwrite", "frozen", "polynomial", "rff_replay")
LIMITS = {"distance": .55, "mismatch": .30, "candidate_min": 4, "slots": 2, "reg": .12, "window": 18}
history = []
current = []
branches = []
buffer = []
events = []
seed = None
cache = {}


def basis(rows, kind):
    x = np.asarray([r[0] for r in rows], dtype=float)
    u, v, z = x.T
    base = np.column_stack((0*u+1, u, v, u*v, u*u, v*v))
    if kind == "rff":
        g = np.random.default_rng(seed)
        wave = np.cos(x @ g.normal(0, 1.5, (3, 32)) + g.uniform(0, 6.28, 32)) / 4
        return np.column_stack((base, z, z[:, None]*base, wave))
    if kind == "poly":
        return np.column_stack((base, z[:, None]*base, z*z))
    return base


def fit(rows, kind):
    ans = []
    for action in (0, 1):
        filtered = [r for r in rows if r[1] == action]
        if not filtered:
            ans.append(None)
            continue
        design = basis(filtered, kind)
        target = np.asarray([r[2] for r in filtered])
        cov = design.T @ design + LIMITS["reg"]*np.eye(design.shape[1])
        ans.append(np.linalg.solve(cov, design.T @ target).tolist())
    return ans


def weights():
    if not cache:
        cache.update(growth_block=fit(history, "plain"), overwrite=fit(history[-LIMITS["window"]:], "plain"),
                     frozen=fit(history[:24], "plain"), polynomial=fit(history, "poly"),
                     rff_replay=fit(history, "rff"), slots=[fit(b["rows"], "plain") for b in branches])
    return cache


def predictions(xs):
    probe = [[x] for x in xs]
    model = weights()
    p = {}
    for name, kind in (("growth_block", "plain"), ("overwrite", "plain"), ("frozen", "plain"),
                       ("polynomial", "poly"), ("rff_replay", "rff")):
        design = basis(probe, kind)
        p[name] = np.column_stack([np.zeros(len(xs)) if c is None else design @ np.asarray(c)
                                  for c in model[name]])
    base = basis(probe, "plain")
    slots = [np.column_stack([np.zeros(len(xs)) if c is None else base @ np.asarray(c) for c in coefs])
             for coefs in model["slots"]]
    if slots:
        distances = np.abs(np.asarray([x[2] for x in xs])[:, None] - [b["center"] for b in branches])
        choice = np.argmin(distances, axis=1)
        p["branch"] = np.asarray(slots)[choice, np.arange(len(xs))]
        p["route_block"] = np.mean(slots, axis=0)
        near = distances[np.arange(len(xs)), choice]
        low_margin = (np.abs(distances[:, 0]-distances[:, 1]) < .17) if len(slots) == 2 else np.zeros(len(xs), dtype=bool)
        flags = (near > LIMITS["distance"]) | low_margin
    else:
        p["branch"] = p["route_block"] = p["growth_block"]
        choice = np.zeros(len(xs), dtype=int)
        flags = np.ones(len(xs), dtype=bool)
    return {"values": {k: v.tolist() for k, v in p.items()},
            "route": choice.tolist(), "abstention_flags": flags.tolist()}


def update(row):
    x, a, y = row
    err = abs(predictions([x])["values"]["branch"][0][a]-y)
    history.append(row)
    cache.clear()
    if not branches:
        branches.append({"center": x[2], "rows": [row]})
        return
    slot = min(range(len(branches)), key=lambda k: abs(branches[k]["center"]-x[2]))
    if len(branches) == 1 and len(history) > 12 and abs(branches[slot]["center"]-x[2]) > LIMITS["distance"]:
        buffer.append([row, err, len(history)-1])
        if len(buffer) >= LIMITS["candidate_min"]:
            window = buffer[-LIMITS["candidate_min"]:]
            if sum(k[1] for k in window) / len(window) >= LIMITS["mismatch"]:
                promoted = [k[0] for k in buffer]
                branches.append({"center": float(np.mean([x[0][2] for x in promoted])), "rows": promoted})
                events.append({"revision": len(history), "event": "PROMOTE", "row_indices": [k[2] for k in buffer],
                               "candidate_abs_errors": [k[1] for k in window]})
                buffer.clear()
            elif len(buffer) > 12:
                buffer.pop(0)
        return
    selected = branches[slot]
    selected["rows"].append(row)
    n = len(selected["rows"])
    selected["center"] += (x[2]-selected["center"]) / n


def snapshot():
    return {"seed": seed, "history": history, "branches": branches, "buffer": buffer, "events": events,
            "weights": weights(), "rng": {"kind": "fixed_uniform_rff_seed", "seed": seed},
            "revision": len(history)}


def call(op, m):
    global seed, history, branches, buffer, events
    if op == "start":
        seed = m["seed"]
        return True
    if op == "boundary":
        check(sys.flags.isolated and not Path("/vault").exists() and not Path("/mnt/c").exists()
              and not Path("/repo/wdg_c6/world.py").exists()
              and len(Path("/proc/net/route").read_text().splitlines()) == 1, "role boundary not established")
        return {"mount": os.readlink("/proc/self/ns/mnt"), "world_source_absent": True, "network_absent": True}
    if op == "predict":
        return predictions(m["observations"])
    if op == "observe":
        update(m["row"])
        return {"revision": len(history), "history_sha": digest(history), "events": events}
    if op == "snapshot":
        return snapshot()
    if op == "restore":
        data = Path("/incoming/state.json").read_bytes()
        check(sha256(data).hexdigest() == m["sha256"], "state checksum mismatch")
        state = json.loads(data)
        seed, history, branches, buffer, events = (state[k] for k in ("seed", "history", "branches", "buffer", "events"))
        cache.clear()
        check(snapshot() == state, "state weight or lineage mismatch")
        return digest(state)
    raise ValueError("unknown operation")


for line in sys.stdin.buffer:
    try:
        msg = json.loads(line)
        op = msg.pop("operation")
        audit_core_ingress(msg)
        result = {"value": call(op, msg), "cpu": process_time(), "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as ex:
        result = {"error": type(ex).__name__ + ": " + str(ex)}
    sys.stdout.buffer.write(encode(result)+b"\n")
