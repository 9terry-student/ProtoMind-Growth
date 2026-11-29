"""Offline audit. Reads frozen artifacts only, with zero model or world executions."""
import argparse
import json
import zipfile
from pathlib import Path

import srpd_kaggle_runner as V2
import srpd_v3_gate as G
from srpd_v3_inputs import write_canonical_tau


def audit(qualify_zip, r41, tau_zip, extracted_tau, v2_zip, old_notebook, auto_notebook, one_cell, output):
    import numpy as np

    V2.env_setup()
    from srpd_driver import verify_env
    from srpd_store import store_ok

    expected = {
        qualify_zip: G.QZIP, r41: V2.R4_1_ZIP_SHA256, tau_zip: V2.TAU_ZIP_SHA256,
        v2_zip: G.V2ZIP, old_notebook: "f5e850a11f5d064bcc916c87dfd353d3b5b4049cb91dba3701990fde023e0955",
        auto_notebook: "0d1799bdbdeff51b883360ad7665068bd1de08f3595a80672d7a22dd4f8bc034",
        one_cell: "a763d132f1e6d4c3cd143724d379a9ae191f7416be9b76633e306839d126720a",
    }
    archives = {p.name: V2.sha_file(p) for p in expected}
    G.require(all(archives[p.name] == h for p, h in expected.items()), "source file hash mismatch")
    v2_man = G.pinned_json(V2.PKG / "PACKAGE_MANIFEST.json", G.V2MAN)
    files = {p.relative_to(V2.PKG).as_posix(): V2.sha_file(p) for p in V2.PKG.rglob("*")
             if p.is_file() and p.name != "PACKAGE_MANIFEST.json"}
    v2_digest = G.digest(json.dumps(files, sort_keys=True).encode())
    G.require(files == v2_man["files"] and v2_digest == v2_man["package_sha256_of_files"] == G.V2DIGEST, "V2 package invalid")
    v2_check = dict(passed=True, n_files=len(files), digest_recomputed=v2_digest, manifest_sha256=G.V2MAN)
    G.require(V2.sha_file(V2.PKG / "data/afrozen/A_FROZEN_FULLFIT_STATE.json") == G.AFROZEN, "A frozen state mismatch")
    G.require(V2.verify_r41_source(r41)["passed"], "R41 source mismatch")
    tau = G.check_tau(tau_zip)
    freeze = G.tau_frozen()
    tau_paths = {name: sorted(extracted_tau.rglob(name)) for name in freeze}
    G.require(all(len(v) == 1 for v in tau_paths.values()), "independent TAU extracted files missing or duplicated")
    tmp = output / "TAU_EXTRACTED_TRANSPORT.zip"
    rebuilt = write_canonical_tau(freeze, lambda n: tau_paths[n][0].read_bytes(), tmp)
    G.require(rebuilt == G.TRANSPORT and G.check_tau(tmp)["npz_verified"] == 48, "reconstructed TAU mismatch")
    path = output / "qualify_for_audit"
    path.mkdir(exist_ok=True)
    with zipfile.ZipFile(qualify_zip) as z:
        names = z.namelist()
        G.require(len(names) == len(set(names)) == 228 and z.testzip() is None, "Qualification ZIP CRC/members")
        pins = {n: G.digest(z.read(n)) for n in names}
        G.require(pins[G.QPATH] == G.QFILE and pins[G.RPATH] == G.QRUN and pins[G.APATH] == G.ADAPTER, "Qualification raw records")
        q = G.validate_q_body(json.loads(z.read(G.QPATH)))
        golden = q["checks"]["Q1_golden_v1_2"]
        base = "out/Q1_golden/"
        results_path = base + "replay/GOLDEN_REPLAY_RESULT.json"
        G.require(pins[results_path] == golden["internal"]["result_sha256"], "Golden result hash mismatch")
        replay = json.loads(z.read(results_path))
        G.require(replay["verdict"] == "SINGLE_RUNTIME_QUALIFIED" and replay["fixture"] is False
                  and replay["worker_identities"] == [G.FP]
                  and golden["internal"]["orchestrator_identity_sha256"] == replay["fingerprint_identity_sha256"]
                  and replay["cross_runtime_status"].startswith("CROSS_RUNTIME_HOLD"), "Golden record scope")
        G.require(json.loads(z.read(base + "Q1_GOLDEN_RECORD.json")) == golden, "Golden two-way record mismatch")
        manifest_path = base + "src/SOURCE_MANIFEST.json"
        source = json.loads(z.read(manifest_path))["files"]
        G.require(len(source) == 28 and pins[manifest_path] == V2.R41_SOURCE_MANIFEST_SHA256, "Golden source manifest")
        for n, h in source.items():
            G.require(pins[base + "src/" + n] == h, f"Golden source hash: {n}")
        for n, h in golden["composition"]["composed_tree"].items():
            G.require(pins[base + "package/" + n] == h, f"Golden composed file hash: {n}")
        import io
        pair_count = arrays = workers = 0
        for job, result in replay["jobs"].items():
            G.require(result["compare"]["state"] == "BIT_EXACT", f"Golden job comparison: {job}")
            for extent in ("canon", "lev", "parents"):
                relative = f"{job}/{extent}_{job}.npz"
                a = z.read(base + "replay/run1/" + relative)
                b = z.read(base + "replay/run2/" + relative)
                G.require(a == b, f"Golden replay mismatch: {relative}")
                with np.load(io.BytesIO(a), allow_pickle=False) as arr:
                    arrays += len(arr.files)
                pair_count += 1
            for run in ("run1", "run2"):
                j = json.loads(z.read(base + f"replay/{run}/{job}/job_{job}.json"))
                G.require(j["worker"]["identity_sha256"] == G.FP and j["optimizer_steps"] == 0, "Golden job identity or optimizer")
                workers += 1
        G.require((pair_count, arrays, workers) == (18, 1662, 12), "Golden evidence counts")
        fp = json.loads(z.read("out/RUNTIME_FINGERPRINT.json"))
        G.require(G.digest(json.dumps(fp["identity"], sort_keys=True, default=str).encode()) == fp["identity_sha256"] == G.FP,
                  "archived worker fingerprint identity hash")
        q6_path = "out/Q6_preflight/pre/SRPD_LIVE_PREFLIGHT_RESULTS.json"
        G.require(pins[q6_path] == q["checks"]["Q6_preflight_target_runtime"]["results_sha256"], "Q6 result digest")
        envs = {}
        for f in ("W1", "W2"):
            prefix = f"out/q5_{f}/"
            d = path / f
            d.mkdir(exist_ok=True)
            for n in names:
                if n.startswith(prefix):
                    (d / Path(n).name).write_bytes(z.read(n))
            checkpoint = json.loads((d / "ENV_RESULT.json").read_bytes())["body"]
            key = q["checks"][f"Q5_live_env_{f}"]
            cfg = dict(env_tag=checkpoint["env_tag"], store_sha256=key["store_sha256"],
                       tau_z=q["contract"]["common_tau_z"], family=f, contract="SRPD qualification Q5",
                       gs=list(V2.DESIGN["gs"]), laws=list(V2.DESIGN["laws"]), ranges=V2.Q5_RANGES)
            ok, why, summary = verify_env(d, cfg)
            G.require(ok and store_ok(d / "store.npz") and summary["head"] == key["ledger_head"], f"Q5 {f}: {why}")
            G.require(summary["records"] == 3077 and sum(summary["facts_per_stage"].values()) == 1536,
                      f"Q5 {f}: ledger evidence count mismatch")
            envs[f] = summary
    result = dict(status="PASS", evidence_tier="ACTUAL_KAGGLE_ARCHIVED_BYTES_OFFLINE_RECHECK",
                  source_archives=archives, v2_package=v2_check, a_frozen_sha256=G.AFROZEN,
                  r41_source_manifest_sha256=V2.R41_SOURCE_MANIFEST_SHA256,
                  tau=dict(npz_verified=48, independent_extracted_npz_verified=48,
                           original_zip_verified_by_codex=tau["original_zip_verified"],
                           original_zip_verified_by_qualification=False, transport_sha256=rebuilt),
                  qualify=dict(record_sha256=G.QFILE, body_sha256=G.QBODY, run_record_sha256=G.QRUN, adapter_sha256=G.ADAPTER,
                               qualifier_approval_sha256=G.QAPP, qualifier_approval_evidence="Qualification record binding",
                               root_nonce_commitment_sha256=G.NONCE, original_status=G.STATUS, checks=len(G.EXPECTED),
                               members=len(pins), zip_crc_pass=True),
                  golden=dict(source_files=len(source), byte_identical_npz_pairs=pair_count,
                              compared_arrays=arrays, worker_fingerprints=workers, identity_sha256=G.FP),
                  q5=envs, q6_result_sha256=pins[q6_path], cross_runtime_status="CROSS_RUNTIME_HOLD",
                  official_status="NOT_EXECUTED", independent_confirmation_access=0, training=0, optimizer_steps=0,
                  new_roots=0, new_probe_accesses=0)
    (output / "QUALIFICATION_EVIDENCE_RECHECK.json").write_bytes(G.json_bytes(result))
    (output / "qualify_members.json").write_bytes(G.json_bytes(pins))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("qualify_zip", "r41", "tau_zip", "extracted_tau", "v2_zip", "old_notebook", "auto_notebook", "one_cell", "output"):
        parser.add_argument("--" + key.replace("_", "-"), required=True, type=Path)
    audit(**vars(parser.parse_args()))
