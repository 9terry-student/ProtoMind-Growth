"""Read-only discovery of Kaggle inputs with byte-level validation."""
import hashlib
import json
import os
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import srpd_kaggle_runner as V2
from srpd_v3_gate import (APATH, QPATH, QZIP, RESEARCH, TRANSPORT, Hold, check_tau,
                          digest, require, tau_frozen, validate_qualify)

QUALIFY_ZIP = dict(bytes=232917451, sha256=QZIP, name="SRPD_QUALIFY_RESULTS.zip")
CANONICAL_TAU = dict(bytes=378553750, sha256=TRANSPORT, name="TAU_EXTRACTED_TRANSPORT.zip")


class Inventory:
    def __init__(self, roots, exclusions=()):
        self.sizes = defaultdict(list)
        self.names = defaultdict(list)
        self.hashes = {}
        self.parts = defaultdict(list)
        seen = set()
        excludes = {Path(p).resolve() for p in exclusions}
        for root in map(Path, roots):
            for directory, children, names in os.walk(root, followlinks=False):
                base = Path(directory)
                children[:] = sorted(n for n in children if n not in {".git", "__pycache__"}
                                     and not n.startswith(".srpd-v3-") and (base / n).resolve() not in excludes)
                for name in sorted(names):
                    p = base / name
                    resolved = p.resolve()
                    if resolved in seen or not p.is_file() or p.is_symlink():
                        continue
                    seen.add(resolved)
                    size = p.stat().st_size
                    self.sizes[size].append(p)
                    self.names[name].append(p)
                    m = re.fullmatch(r"(.+)\.part(\d+)", name, re.I)
                    if m:
                        self.parts[base, m[1]].append((int(m[2]), p, size))

    def sha(self, p):
        if p not in self.hashes:
            self.hashes[p] = V2.sha_file(p)
        return self.hashes[p]

    def pinned(self, name, sha):
        matches = [p for p in self.names[name] if self.sha(p) == sha]
        require(matches, f"missing or mismatched {name}")
        return matches[0]

    def archive(self, spec, dest):
        for p in self.sizes[spec["bytes"]]:
            if self.sha(p) == spec["sha256"]:
                return p, "ORIGINAL_BYTES"
        for parts in self.parts.values():
            parts = sorted(parts)
            if [i for i, _, _ in parts] != list(range(1, len(parts) + 1)):
                continue
            if sum(size for _, _, size in parts) != spec["bytes"]:
                continue
            temp = dest.with_suffix(".assembling")
            try:
                with temp.open("wb") as out:
                    for _, p, _ in parts:
                        with p.open("rb") as source:
                            shutil.copyfileobj(source, out, 1 << 22)
                if V2.sha_file(temp) == spec["sha256"]:
                    os.replace(temp, dest)
                    return dest, "VERIFIED_PARTS"
            finally:
                temp.unlink(missing_ok=True)
        return None, "MISSING_OR_MISMATCHED"


def write_canonical_tau(expected, reader, dest):
    """Match the V2 Auto Input transport byte for byte."""
    temp = dest.with_suffix(".assembling")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED) as z:
            for name, sha in sorted(expected.items()):
                raw = reader(name)
                require(digest(raw) == sha, f"TAU NPZ changed during copy: {name}")
                info = zipfile.ZipInfo(f"tauz/jobs/{name[4:-4]}/{name}", (2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                z.writestr(info, raw)
        actual = V2.sha_file(temp)
        os.replace(temp, dest)
        return actual
    finally:
        temp.unlink(missing_ok=True)


def extracted_tau(inventory, expected, dest):
    selected = {}
    for name, sha in sorted(expected.items()):
        matches = inventory.names[name]
        require(matches, f"TAU NPZ missing: {name}")
        hashes = {inventory.sha(p) for p in matches}
        require(len(hashes) == 1, f"TAU NPZ duplicate conflict: {name}")
        require(hashes == {sha}, f"TAU NPZ SHA mismatch: {name}")
        selected[name] = matches[0]
    return write_canonical_tau(expected, lambda n: selected[n].read_bytes(), dest)


def safe_read(root, name):
    file = root.joinpath(*name.split("/"))
    require(file.resolve().is_relative_to(root.resolve()), f"qualification member outside evidence tree: {name}")
    require(file.is_file() and not file.is_symlink(), f"missing qualification evidence: {name}")
    return file.read_bytes()


def qualification(inv, scratch):
    package, mode = inv.archive(QUALIFY_ZIP, scratch / QUALIFY_ZIP["name"])
    if package:
        with zipfile.ZipFile(package) as z:
            pins = json.loads((RESEARCH / "qualify_members.json").read_bytes())
            require(len(z.namelist()) == len(pins) and set(z.namelist()) == set(pins),
                    "Qualification ZIP member set mismatch")
            return validate_qualify(z.read), dict(mode=mode, original_result_zip_verified=True, sha256=QZIP)
    roots = [p.parent.parent for p in inv.names[Path(QPATH).name] if p.parent.name == "out"]
    roots += [p.parent for p in inv.names[APATH]]
    failures = []
    for root in dict.fromkeys(roots):
        try:
            return validate_qualify(lambda n: safe_read(root, n), extracted=True), dict(mode="EXTRACTED_QUALIFICATION",
                                                                                         original_result_zip_verified=False)
        except (Hold, OSError, ValueError, KeyError, RuntimeError) as e:
            failures.append(str(e))
    require(False, "Qualification evidence unavailable or altered" + (": " + failures[0] if failures else ""))


def discover(inv, scratch):
    r41, r41_mode = inv.archive(V2.R4_1_ZIP, scratch / V2.R4_1_ZIP["name"])
    require(r41 is not None, "R41 missing or SHA mismatch")
    source = V2.verify_r41_source(r41)
    require(source["passed"], "R41 frozen source mismatch")
    tau, mode = inv.archive(V2.TAU_ZIP, scratch / V2.TAU_ZIP["name"])
    if tau is None:
        tau, mode = inv.archive(CANONICAL_TAU, scratch / CANONICAL_TAU["name"])
    if tau is None:
        tau = scratch / CANONICAL_TAU["name"]
        require(extracted_tau(inv, tau_frozen(), tau) == TRANSPORT, "TAU reconstruction SHA mismatch")
        mode = "RECONSTRUCTED_48_NPZ"
    tau_info = check_tau(tau)
    body, q_info = qualification(inv, scratch)
    return r41, body, dict(r41=dict(mode=r41_mode, sha256=V2.R4_1_ZIP_SHA256, source=source),
                           tau=dict(tau_info, delivery=mode), qualification=q_info)
