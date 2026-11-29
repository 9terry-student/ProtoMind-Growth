"""Verify predecessor artifacts and read the old evaluator geometry without world replay."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path

from runner import digest, hash_bytes, put
import numpy as np

DKI = "95af0cfe817f219e16b48779d32cd1b83a7c5cfb"
ROOT = "research/omega_v40_dki_neon"
IMPORTANT = ("OMEGA_V40_DKI_DEV_CONTRACT.json", "FOLLOWUP_DEV_CONTRACT.json", "REUSE_DEV_CONTRACT.json",
             "core.py", "linear.py", "dynamic.py", "novel.py", "reuse.py", "mechanism.py", "diagnose.py",
             "monitor.py", "MATH_KO.md", "AUDIT_V39_KO.md", "RESEARCH_LEDGER_KO.md", "evidence/VERIFICATION.json")


def blob(path):
    return subprocess.check_output(["git", "show", f"{DKI}:{ROOT}/{path}"], cwd=Path(__file__).parent)


def verify_source(p):
    manifest = json.loads((p / "SHA256_MANIFEST.json").read_bytes())
    receipt = json.loads((p.parent / "PUBLICATION_RECEIPT.json").read_bytes())
    lookup = {m["name"]: m["sha256"] for m in receipt["drive"]["files"]}
    files = ["SHA256_MANIFEST.json", "DKI_SOURCE_REPORTS.zip", "DKI_DEV_FOLLOWUPS.zip", "VERIFICATION.json"]
    checks = {name: digest(p / name) for name in files}
    assert all(checks[n] == lookup[n] for n in files)
    with zipfile.ZipFile(p / "DKI_SOURCE_REPORTS.zip") as z:
        for name in IMPORTANT:
            content = z.read("omega_v40_dki_neon/" + name)
            assert content == blob(name)
            assert hash_bytes(content) == manifest["files"][name]["sha256"]
    return checks


def design_arrays(root):
    # Independently reconstruct the evaluator's numeric arrays for the archived
    # delayed world. No old environment, Core, or action routine is instantiated.
    seeds = np.random.SeedSequence([root, 0, 403]).spawn(8)
    shape, task, _, _, _, observations, _, _ = map(np.random.default_rng, seeds)
    left = shape.normal(size=(5, 3))
    right = shape.normal(size=(5, 3))
    raw = np.tanh(1.4 * left[:, None, :] * right[None, :, :]).reshape(25, 3)
    phi = np.c_[raw, np.prod(raw[:, :2], axis=-1)]
    early = np.c_[np.zeros(5), .25 * np.tanh(left[:, 1:]), left[:, 1] * .10]
    phi = np.r_[early, phi]
    shared = task.normal(0, .25, 4)
    weights = shared + task.normal(0, .13, (16, 4))
    weights[:, 0] += .62 * np.repeat([-1., 1.], 8)
    mean = weights @ phi.T
    observations = mean[:, :, None] + observations.normal(0, .17, (16, 30, 3))
    return left, right, observations[:, 5:].mean(axis=2)


def residual_arrays(root, kind, left, right, source):
    rng = np.random.default_rng(np.random.SeedSequence([root, kind == "related", 406]))
    base = source.mean(axis=0) + rng.normal(0, .4, len(source)) @ (source - source.mean(axis=0)) / 4
    feature = np.outer(np.tanh(left[:, 0]), np.tanh(right[:, 1])).ravel()
    feature /= max(.01, np.sqrt(np.mean(feature ** 2)))
    if kind == "unrelated":
        feature = rng.normal(size=25)
    innovation = rng.choice([-1, 1]) * rng.uniform(.34, .50) * feature
    return base, innovation, rng.normal(0, .17, (24, 25))


def align(x, y):
    return float(abs(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def reuse_raw(p):
    audit = {}
    with zipfile.ZipFile(p / "DKI_DEV_FOLLOWUPS.zip") as z:
        comp = json.loads(z.read("runs/dkiReuse001/COMPLETE.json"))
        for rid, expected in comp["witness"].items():
            binary = z.read(f"runs/dkiReuse001/root-{rid}.json")
            assert hash_bytes(binary) == expected
            raw = json.loads(binary)
            root = int(rid)
            left, right, source = design_arrays(root)
            run = {}
            for kind, tab in raw.items():
                base, innovation, noise = residual_arrays(root, kind, left, right, source)
                for arm in tab["arms"].values():
                    for trial, (a, b, _, outcome) in enumerate(arm["rows"]):
                        index = a * 5 + b
                        assert abs(outcome - (base + innovation)[index] - noise[trial, index]) < 1e-12
                child = np.array(tab["birth"]["features"]["counterexample"])
                lin = np.linalg.svd(source, full_matrices=False)[2][:4].T
                projection = lin @ (lin.T @ child)
                orthogonal = child - projection
                nontrivial = float(np.linalg.norm(orthogonal) / np.linalg.norm(child))
                target = innovation - lin @ (lin.T @ innovation)
                run[kind] = {"feature_residual_alignment": align(child, innovation), "conditional_alignment": align(orthogonal, target),
                             "feature_outside_source_fraction": nontrivial, "accepted": tab["accepted_birth"]}
            audit[root] = run
    return audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("readback", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    verification = verify_source(a.readback)
    data = reuse_raw(a.readback)
    summaries = {kind: {key: float(np.mean([r[kind][key] for r in data.values()]))
                        for key in next(iter(data.values()))[kind]} for kind in ("related", "unrelated")}
    put(a.output, {"id": "afiAuditDKI001", "frozen_source_blobs": len(IMPORTANT), "sha256": verification,
                   "read_only_previous_roots": len(data), "verified_observed_rows": len(data)*2*9*24,
                   "summary": summaries, "raw_alignment": data})


if __name__ == "__main__":
    main()
