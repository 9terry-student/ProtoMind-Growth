"""Build the R004 evidence package in a NEW directory OUT (required; the script stops if OUT exists, it deletes nothing):
docs, registry, analysis, source zip, runs zip (raw results + checkpoints), git bundle, evidence manifest, status JSON,
SHA256SUMS. The repository is the one containing this script. Usage: package_r004.py OUT"""
import os, sys, json, glob, hashlib, shutil, subprocess, zipfile, datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BRANCH = "research/nous-jepa-f004-koopman-jepa-loom"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: package_r004.py OUT   (OUT must not exist)")
    OUT = os.path.abspath(sys.argv[1])
    if os.path.exists(OUT):
        sys.exit(f"refusing to touch existing path: {OUT}")
    if subprocess.check_output(["git", "-C", REPO, "status", "--porcelain"]).strip():
        sys.exit("work tree has uncommitted files: commit first so that the source archive and bundle contain everything")
    os.makedirs(OUT)
    os.makedirs(os.path.join(OUT, "registry")); os.makedirs(os.path.join(OUT, "analysis"))
    files = []
    for p in sorted(glob.glob(os.path.join(REPO, "NOUS_JEPA_R004_*.md"))):
        shutil.copy(p, OUT); files.append(os.path.basename(p))
    for p in sorted(glob.glob(os.path.join(REPO, "registry_r004", "*"))):
        shutil.copy(p, os.path.join(OUT, "registry")); files.append("registry/" + os.path.basename(p))
    for n in ("FROZEN_THRESHOLDS_P1.json", "FROZEN_THRESHOLDS_P1.sha256"):    # R003 frozen rule family cited by the R004 documents
        shutil.copy(os.path.join(REPO, "registry", n), os.path.join(OUT, "registry")); files.append("registry/" + n)
    for p in sorted(glob.glob(os.path.join(REPO, "analysis_r004", "*"))):
        shutil.copy(p, os.path.join(OUT, "analysis")); files.append("analysis/" + os.path.basename(p))
    for extra in ("R004_HYPOTHESES_AND_VERDICTS.json",):
        if os.path.exists(os.path.join(REPO, extra)):
            shutil.copy(os.path.join(REPO, extra), OUT); files.append(extra)
    # source zip (tracked files at HEAD)
    src = os.path.join(OUT, "NOUS_JEPA_F004_source.zip")
    subprocess.check_call(["git", "-C", REPO, "archive", "--format=zip", "-o", src, "HEAD"]); files.append(os.path.basename(src))
    # git bundle of the independent research branch (full lineage incl. R003 commit)
    bun = os.path.join(OUT, "NOUS_JEPA_F004_branch.bundle")
    subprocess.check_call(["git", "-C", REPO, "bundle", "create", bun, BRANCH], stderr=subprocess.DEVNULL)
    files.append(os.path.basename(bun))
    # raw runs (+ checkpoints)
    rz = os.path.join(OUT, "runs_FOUNDATION_004.zip")
    with zipfile.ZipFile(rz, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(os.path.join(REPO, "runs_r004")):
            for f in sorted(fs):
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, REPO))
        for lg in sorted(glob.glob(os.path.join(REPO, "*.log"))):
            z.write(lg, "logs/" + os.path.basename(lg))
        for q in sorted(glob.glob(os.path.join(REPO, "queue*.sh"))):
            z.write(q, "logs/" + os.path.basename(q))
    files.append(os.path.basename(rz))
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(REPO, "runs_r004", "*")))
    status = jload(os.path.join(REPO, "NOUS_JEPA_R004_RESEARCH_STATUS.json"))
    shutil.copy(os.path.join(REPO, "NOUS_JEPA_R004_RESEARCH_STATUS.json"), OUT); files.append("NOUS_JEPA_R004_RESEARCH_STATUS.json")
    raw = {}
    for root, _, fs in os.walk(os.path.join(REPO, "runs_r004")):
        for f in sorted(fs):
            p = os.path.join(root, f)
            raw[os.path.relpath(p, REPO).replace(os.sep, "/")] = sha(p)
    head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()
    manifest = dict(study="NOUS-JEPA-FOUNDATION-004", created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    provenance="EXTERNAL_RESEARCH_AGENT", git_branch=BRANCH, git_head=head,
                    recovery=dict(source_archive="NOUS_JEPA_FOUNDATION_004_FULL.zip", source_archive_bytes=1147757, source_archive_entries=476,
                                  source_archive_sha256="412439d25678f9f49c915f5a02e5d467da568916fd3ae94dc58c36f3c4e2a29c",
                                  pre_recovery_head="d712fcf78573e014f8ac9d7ce4359ccfbcf94a34", execution_note="registry/R004_RECOVERY_EXECUTION_NOTE_1.json",
                                  model_checkpoints="none were present in the recovered workspace; .npz files in the runs zip were written by the B-5 jobs run at recovery"),
                    execution_status=status["execution_status"], raw_files_sha256=raw,
                    parent_lineage=dict(R003_branch="research/nous-jepa-f003-loom0", R003_commit="38fa83ac8a6da5613f19375e6deeda844699973e",
                                        R003_bundle_sha256="bb3a1f89574457d0f1bf741c378ca4c3b41c893b211d1c976c324c999bff98a2",
                                        R003_sha256sums_verified="59/59 OK (as recorded by the original study; not re-verified at recovery)"),
                    runs=runs, files={f: sha(os.path.join(OUT, f)) for f in files},
                    information_boundary="learners receive Core episodes dict(O, A, prop) only; evaluator outputs never feed fitting/selection; EVALUATOR_ONLY fields are labelled",
                    official_state_modified=False, confirmation_verdicts=0)
    with open(os.path.join(OUT, "NOUS_JEPA_R004_EVIDENCE_MANIFEST.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n") as f:
        for root, ds, fs in os.walk(OUT):
            ds.sort()
            for fn in sorted(fs):
                if fn == "SHA256SUMS.txt":
                    continue
                p = os.path.join(root, fn)
                f.write(f"{sha(p)}  ./{os.path.relpath(p, OUT).replace(os.sep, '/')}\n")
    print(OUT); print(len(files), "files;", sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(OUT) for x in fs) / 1e6, "MB")


if __name__ == "__main__":
    main()
