"""Post hoc H002 archive replay; historical seeds and data stay outside H003."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from p18_open_concept_h002.core import begin, predict
from p18_open_concept_h002.evaluator import PrivateWorld
from .study import byte_hash, persist

ROOT = "p18_open_concept_h002/"
FAMILY = "UNRELATED_NEGATIVE"


def reconstruction(seed, source, replace):
    world = PrivateWorld(seed, FAMILY)
    initial_x = world.observation(48)
    pools = [world.observation(32) for _ in range(6)]
    vx = world.observation(48)
    tx = world.observation(128)
    rows = [{"x": x.tolist(), "action": i % 2, "y": world.respond(x, i % 2)}
            for i, x in enumerate(initial_x)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 233, replace]))
    choices = []
    for rnd, pool in enumerate(pools):
        available = list(range(len(pool)))
        for question in source["probes"][rnd * 8:(rnd + 1) * 8]:
            action = question["action"]
            idx = int(rng.choice(available)) if replace else question["index"]
            x = pool[idx]
            choices.append({"action": action, "index": idx, "x": x.tolist()})
            rows.append({"x": x.tolist(), "action": action, "y": world.respond(x, action)})
            available.remove(idx)
    va = np.arange(len(vx)) % 2
    vy = np.asarray([world.respond(x, int(a)) for x, a in zip(vx, va)])
    return rows, choices, tx, vx, va, vy


def measure_coverage(rows, test):
    train = np.asarray([r["x"] for r in rows])
    actions = np.asarray([r["action"] for r in rows])
    nearest = []
    for action in (0, 1):
        d = np.linalg.norm(test[:, None, :] - train[actions == action][None, :, :], axis=2)
        nearest.append(float(d.min(axis=1).mean()))
    return nearest


def replay(seed, source, output):
    specs = [(0, 60, 0), (0, 240, 0)]
    specs.extend((draw, 60, 0) for draw in range(1, 9))
    specs.extend((0, 60, init_shift) for init_shift in (101, 202, 303))
    result = []
    for replace, steps, init_shift in specs:
        rows, choices, test, vx, va, vy = reconstruction(seed, source, replace)
        replay_error = None
        if not replace:
            original = source["train_rows"]
            for key in ("x", "action"):
                np.testing.assert_array_equal([r[key] for r in rows], [r[key] for r in original])
            replay_error = float(np.max(np.abs(np.asarray([r["y"] for r in rows]) -
                                               np.asarray([r["y"] for r in original]))))
            np.testing.assert_allclose([r["y"] for r in rows], [r["y"] for r in original],
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(vy, source["validation_y"], rtol=0, atol=1e-12)
            rows = original
            vy = np.asarray(source["validation_y"])
        elif [q["action"] for q in choices] != [p["action"] for p in source["probes"]]:
            raise ValueError("action schedule drift")
        models = begin(seed + 3 + init_shift, rows, steps=steps)
        val = [float(((predict(m, vx)[np.arange(len(va)), va] - vy) ** 2).mean()) for m in models]
        route = int(val[0] > 0.95 * val[1])
        pred = [predict(m, test) for m in models]
        name = f"{seed}-{replace}-{steps}-{init_shift}"
        lock_hash = persist(output / (name + ".lock.json"), {
            "scope": "historical H002 post hoc intervention; known data, no new confirmation",
            "replace_draw": replace, "steps": steps, "initialization_shift": init_shift,
            "seed": seed, "rows": rows, "choices": choices,
            "selected": route, "validation_mse": val, "test_x": test.tolist(),
            "predictions": [p.tolist() for p in pred]})
        truth = np.asarray(source["unseen_evaluator_truth"])
        held = [float(((p - truth) ** 2).mean()) for p in pred]
        result.append({"seed": seed, "replace_draw": replace, "steps": steps,
                       "initialization_shift": init_shift, "test_mse": held, "route": route,
                       "selected_mse": held[route], "nearest_train_by_action": measure_coverage(rows, test),
                       "abs_probe_max_coordinate_mean": float(np.abs(np.asarray([r["x"] for r in choices])).max(axis=1).mean()),
                       "action_counts": np.bincount([r["action"] for r in rows]).tolist(),
                       "lock_sha256": lock_hash, "historical_response_reconstruction_max_abs": replay_error, "archived_mse": source["result"]["heldout_mse"]["selected"]})
    return result


def archive_diagnostics(archive):
    hist = []
    for seed in range(1, 5):
        for policy in ("RIVAL_ACTIVE", "ACTION_ONLY", "RANDOM"):
            d = json.loads(archive.read(f"{ROOT}dev_runs/{FAMILY}-{seed}-{policy}.json"))
            obs = np.asarray([p["x"] for p in d["probes"]])
            r = d["result"]
            hist.append({"seed": seed, "policy": policy, "action_counts": r["action_counts"],
                         "probe_abs_coordinate_max_mean": float(np.abs(obs).max(axis=1).mean()),
                         "archived_validation": r["validation_mse"], "archived_holdout": r["heldout_mse"],
                         "selected_theory": r["selected_theory"]})
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with ZipFile(args.archive) as z:
        original = json.loads(z.read(ROOT + "MANIFEST.json"))["files"]
        import hashlib
        for member, fee in original.items():
            data = z.read(ROOT + member)
            if len(data) != fee["bytes"] or hashlib.sha256(data).hexdigest() != fee["sha256"]:
                raise ValueError(f"archive manifest mismatch {member}")
        historical = archive_diagnostics(z)
        diagnostics = []
        for seed in range(1, 5):
            source = json.loads(z.read(f"{ROOT}dev_runs/{FAMILY}-{seed}-RIVAL_ACTIVE.json"))
            diagnostics.extend(replay(seed, source, args.out))
            print(f"historical H002 world {seed} replayed", flush=True)
    persist(args.out / "summary.json", {
        "archive_sha256": byte_hash(args.archive), "archive_members_verified": len(original),
        "historical": historical, "interventions": diagnostics,
        "state": "POSTHOC_H002_FORENSICS_ONLY", "h003_confirmation_use": False})


if __name__ == "__main__":
    main()
