"""Read-only v2.9 archive reconciliation and matched NumPy/PyTorch parity."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from run_sfk import REPO, STUDY
from infra_v26 import atomic_write_json, sha256_file

for rel in ("omega_v29_kro_neon", "omega_v27_neon", "omega_v28_crg_neon"):
    sys.path.insert(0, str(REPO / "research" / rel / "src"))
import ag
import core_kro as kro
from core_v28 import CRG
from omega_v26_krc_core import FunctionalRevision
from world_kro import K1, experience

ROOT = 97201  # Published v2.9 calibration root, parity audit only.


def digest(content):
    return hashlib.sha256(content).hexdigest()


def archive_audit(mounted):
    source = REPO / "research/omega_v29_kro_neon"
    manifest = json.loads((mounted / "SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    outer = {}
    for rel, expected in manifest["files"].items():
        path = mounted / rel
        if path.is_file():
            found = sha256_file(path)
            outer[rel] = {"expected": expected, "observed": found, "match": found == expected}
    drive_discrepancies = [p for p, record in outer.items() if not record["match"]]
    combined = {}
    pieces = {}
    compressed = sorted(mounted.glob("KRO_CHECKPOINTS_part*.zip"))
    for archive in [mounted / "KRO_CPU_DEV.zip", *compressed]:
        with zipfile.ZipFile(archive) as zf:
            if zf.testzip() is not None:
                raise ValueError(f"Bad v2.9 archive {archive}")
            members = {name: digest(zf.read(name)) for name in zf.namelist() if not name.endswith("/")}
        if members != manifest["zip_entries"][archive.name]:
            raise ValueError(f"The v2.9 member index differs in {archive.name}")
        if archive.name != "KRO_CPU_DEV.zip":
            collisions = set(members).intersection(combined)
            if collisions:
                raise ValueError(f"Duplicated checkpoint entries {sorted(collisions)}")
            combined.update(members)
            pieces[archive.name] = {"outer_sha256": sha256_file(archive), "members": members}
    original = manifest["zip_entries"].get("KRO_CHECKPOINTS.zip")
    original_match = original == combined if original is not None else None
    if original is not None and not original_match:
        raise ValueError("Split checkpoint content differs from original combined member index")
    def checkpoint_references(node):
        if isinstance(node, dict):
            receipt = node.get("checkpoint")
            if isinstance(receipt, dict):
                yield receipt
            for value in node.values():
                yield from checkpoint_references(value)
        elif isinstance(node, list):
            for value in node:
                yield from checkpoint_references(value)

    linked = {}
    with zipfile.ZipFile(mounted / "KRO_CPU_DEV.zip") as raw:
        for job in raw.namelist():
            if "/kroMain001/" not in job or not job.endswith(".json.gz"):
                continue
            for receipt in checkpoint_references(json.loads(gzip.decompress(raw.read(job)))):
                paths = [name for name in combined if Path(name).name == receipt["file"]
                         and combined[name] == receipt["sha256"]]
                if len(paths) != 1 or paths[0] in linked:
                    raise ValueError(f"Ambiguous checkpoint receipt in {job}")
                linked[paths[0]] = job
    if set(linked) != set(combined):
        raise ValueError("Unlinked split checkpoint")
    checkout = {}
    for rel in manifest["files"]:
        if (source / rel).is_file() and (mounted / rel).is_file():
            git_bytes, drive_bytes = [(directory / rel).read_bytes() for directory in (source, mounted)]
            a, b = [data.replace(b"\r\n", b"\n") for data in (git_bytes, drive_bytes)]
            checkout[rel] = {"git_raw_sha256": digest(git_bytes), "drive_raw_sha256": digest(drive_bytes),
                             "git_lf": digest(a), "drive_lf": digest(b), "match": a == b}
    git_discrepancies = [p for p, record in checkout.items() if not record["match"]]
    return {"original_patch_head": "a7680dc7d34def0147165582b8027b547750cc11",
            "restoration_commit": "c2da9f7", "raw_manifest_sha256": sha256_file(mounted / "SHA256_MANIFEST.json"),
            "outer_files": outer, "git_comparison": checkout, "drive_outer_discrepancies": drive_discrepancies,
            "git_content_discrepancies_preserved": git_discrepancies,
            "combined_member_index_matches_all_splits": original_match, "checkpoint_members": len(combined),
            "split_members_union_sha256": digest(json.dumps(combined, sort_keys=True).encode()),
            "links_to_original_job_receipts": linked, "parts": pieces}


def copy_params(source, target):
    assert len(source) == len(target)
    with torch.no_grad():
        for a, b in zip(source, target):
            assert a.data.shape == tuple(b.shape)
            b.copy_(torch.from_numpy(a.data))


class MatchedCRG(CRG):
    def _spawn_revision(self, slot, cid, rev_num, parent_revs, dag_depth, reason):
        old_count = len(self.event_log)
        super()._spawn_revision(slot, cid, rev_num, parent_revs, dag_depth, reason)
        if len(self.event_log) != old_count:
            reference = kro.Revision(self.cfg.rev_rank, self.cfg.ctx_hidden)
            reference.reset(np.random.default_rng(kro.seed_int("kro_revision", self.root_seed, cid, rev_num)))
            copy_params(reference.params(), list(self.revisions[slot].parameters()))


def max_difference(a, b):
    if isinstance(b, torch.Tensor):
        b = b.detach().numpy()
    return float(np.max(np.abs(a - b)))


def basic(np_model, pt_model, obs, act):
    to, ta = torch.from_numpy(obs), torch.from_numpy(act)
    pn = np_model.forward(obs, act)
    pp = pt_model.forward_sequence(to, ta)
    forward = {a: max_difference(pn[a].data if a != "trace" else pn[a], pp[b])
               for a, b in (("mu", "mu"), ("lv", "logvar"), ("mu_aux", "mu_aux_base"),
                            ("mu1", "mu1"), ("mu2", "mu2"), ("trace", "x_trace"))}
    nloss = ag.mean(kro.nll_step(pn["mu"], pn["lv"], obs[:, 1:]))
    tloss = pt_model.gaussian_nll_per_step(pp["mu"], pp["logvar"], to[:, 1:]).mean()
    ag.backward(nloss)
    tloss.backward()
    left, right = np_model.base_params(), pt_model._base_parameters()
    gradient = max(max_difference(n.grad, t.grad) for n, t in zip(left, right) if n.grad is not None)
    if any((n.grad is None) != (t.grad is None) for n, t in zip(left, right)):
        raise RuntimeError("Different active gradient sets")
    np_model.opt.step()
    pt_model._base_opt.step()
    updated = max(max_difference(n.data, t) for n, t in zip(left, right))
    return {"same_weight_forward_max": forward, "gradient_max": gradient, "one_adam_update_max": updated}


def exact_child_pair(np_model, pt_model, data):
    ob, ac = data["obs"], data["act"]
    ob_pt, ac_pt = torch.from_numpy(ob), torch.from_numpy(ac)
    pn = np_model.predict(ob, ac)
    with torch.no_grad():
        pp = pt_model.forward_sequence(ob_pt, ac_pt)
    x, tx = pn["trace"], pp["x_trace"]
    parent_n = kro.Revision()
    parent_n.reset(np.random.default_rng(39))
    parent_n.p["FW"].data.fill(0.15)
    parent_t = FunctionalRevision().double()
    copy_params(parent_n.params(), list(parent_t.parameters()))
    nc, nf, ny = parent_n.forward_np(x)
    with torch.no_grad():
        tc, tf, ty = parent_t.forward_rev(tx)
    nbus = np.concatenate((nc*nf, nc*ny, np.zeros((*x.shape[:-1], 32))), axis=-1)
    tbus = torch.cat((tc*tf, tc*ty, torch.zeros((*x.shape[:-1], 32), dtype=torch.float64)), dim=-1)
    nchild = kro.Revision()
    nchild.reset(np.random.default_rng(4))
    native = {}
    for mode in ("real", "blocked"):
        left, right = copy.deepcopy(nchild), FunctionalRevision().double()
        copy_params(left.params(), list(right.parameters()))
        nopt = ag.Adam(left.params(), 0.008)
        topt = torch.optim.Adam(right.parameters(), lr=0.008)
        curves = []
        for step in range(7):
            c, _, f = left.forward(x, nbus if mode == "real" else None)
            cp, _, fp = right.forward_rev(tx, tbus if mode == "real" else None)
            loss = ag.mean(kro.nll_step(ag.const(pn["mu"].data) + c*f, ag.const(pn["lv"].data), ob[:, 1:]))
            loss_t = pt_model.gaussian_nll_per_step(pp["mu"] + cp*fp, pp["logvar"], ob_pt[:, 1:]).mean()
            curves.append([float(loss.data), float(loss_t.detach())])
            if step < 6:
                nopt.zero_grad()
                topt.zero_grad()
                ag.backward(loss)
                loss_t.backward()
                nopt.step()
                topt.step()
        native[mode] = curves
    return {"fixture": "matched initialized child, fixed backbone, genuine immutable parent call",
            "curves": native, "bus_max_error": max_difference(nbus, tbus),
            "effect_numpy": native["blocked"][-1][0]-native["real"][-1][0],
            "effect_pytorch": native["blocked"][-1][1]-native["real"][-1][1]}


def parity():
    torch.set_num_threads(1)
    start = time.process_time()
    model = kro.Learner(ROOT)
    torch_model = MatchedCRG(ROOT).double()
    copy_params(model.base_params(), torch_model._base_parameters())
    torch_model.replay_rng = copy.deepcopy(model.replay_rng)
    data = experience(K1, ROOT, 101, 0)
    basic_result = basic(copy.deepcopy(model), copy.deepcopy(torch_model), data["obs"], data["act"])
    candidate = exact_child_pair(model, torch_model, data)
    eq = []
    later = []
    native_bce = torch.nn.functional.binary_cross_entropy

    def float64_lifecycle_bce(inputs, target, *args, **kwargs):
        # The inherited lifecycle casts y_ctx to float32 even on a float64 model.
        return native_bce(inputs, target.to(inputs.dtype), *args, **kwargs)

    for b in range(28):
        tr = experience(K1, ROOT, 101, b)
        va = experience(K1, ROOT, 151, b, episodes=3)
        model.train_block(tr["obs"], tr["act"], va["obs"], va["act"])
        with patch("torch.nn.functional.binary_cross_entropy", float64_lifecycle_bce):
            torch_model.train_lifetime_block(*[torch.from_numpy(item) for item in (tr["obs"], tr["act"], va["obs"], va["act"])])
        revs = list(zip(model.revisions, torch_model.revisions))
        base_max = max(max_difference(n.data, t) for n, t in zip(model.base_params(), torch_model._base_parameters()))
        eq.append({"block": b+1, "base_max_error": base_max,
                   "status_agreement": all(a.status == z.status and a.parents == z.parent_revs for a,z in revs),
                   "cert_wealth_max": max(abs(a.e_cert-z.e_cert) for a,z in revs),
                   "archive_keys_match": set(model.archive)==set(torch_model.certified_archive)})
    for tag, events in (("NumPy", model.events), ("PyTorch", torch_model.event_log)):
        objs = [e for e in events if e["action"] in ("SPAWN_REVISION", "PROMOTE_CERTIFIED_IMMUTABLE")]
        later.append({"backend": tag, "events": objs})
    obs, act = data["obs"], data["act"]
    xp = torch_model.forward_sequence(torch.from_numpy(obs), torch.from_numpy(act))
    xn = model.predict(obs, act)
    np_parents = model.select_parents(xn["trace"], obs[:,1:]-xn["mu"].data)
    pt_parents = torch_model._select_parents_autonomously(xp["x_trace"],torch.from_numpy(obs[:,1:])-xp["mu"])
    return {"root": ROOT, "basic": basic_result, "focal": candidate, "lifetimes": eq, "events": later,
            "parent_selection_numpy": np_parents, "parent_selection_pytorch": pt_parents,
            "process_seconds": time.process_time()-start, "matched_initialization": True,
            "float64_audit_only_adapter": "Convert inherited binary context targets to the input dtype before BCE",
            "platforms": {"torch": str(torch.__version__), "numpy": np.__version__}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mounted_archive", type=Path)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    atomic_write_json(STUDY / "reports/v29_archive_audit.json", archive_audit(args.mounted_archive))
    if not args.archive_only:
        result = parity()
        atomic_write_json(STUDY / "reports/v29_platform_parity.json", result)
        print(result["basic"], "final", result["lifetimes"][-1])
