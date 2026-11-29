"""Build the R004 evidence package in OUT (default /mnt/user-data/outputs/FOUNDATION_004_KOOPMAN_JEPA_LOOM):
docs, registry, analysis, source zip, runs zip (raw results + checkpoints), git bundle, evidence manifest, status JSON,
SHA256SUMS. Usage: package_r004.py [OUT]"""
import os, sys, json, glob, hashlib, shutil, subprocess, zipfile, datetime

REPO = "/home/claude/r004"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/outputs/FOUNDATION_004_KOOPMAN_JEPA_LOOM"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    os.makedirs(os.path.join(OUT, "registry")); os.makedirs(os.path.join(OUT, "analysis"))
    files = []
    for p in sorted(glob.glob(os.path.join(REPO, "NOUS_JEPA_R004_*.md"))):
        shutil.copy(p, OUT); files.append(os.path.basename(p))
    for p in sorted(glob.glob(os.path.join(REPO, "registry_r004", "*"))):
        shutil.copy(p, os.path.join(OUT, "registry")); files.append("registry/" + os.path.basename(p))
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
    subprocess.check_call(["git", "-C", REPO, "bundle", "create", bun, "research/nous-jepa-f004-koopman-jepa-loom"], stderr=subprocess.DEVNULL)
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
    head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()
    manifest = dict(study="NOUS-JEPA-FOUNDATION-004", created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    provenance="EXTERNAL_RESEARCH_AGENT", git_branch="research/nous-jepa-f004-koopman-jepa-loom", git_head=head,
                    parent_lineage=dict(R003_branch="research/nous-jepa-f003-loom0", R003_commit="38fa83ac8a6da5613f19375e6deeda844699973e",
                                        R003_bundle_sha256="bb3a1f89574457d0f1bf741c378ca4c3b41c893b211d1c976c324c999bff98a2",
                                        R003_sha256sums_verified="59/59 OK"),
                    runs=runs, files={f: sha(os.path.join(OUT, f)) for f in files},
                    information_boundary="learners receive Core episodes dict(O, A, prop) only; evaluator outputs never feed fitting/selection; EVALUATOR_ONLY fields are labelled",
                    official_state_modified=False, confirmation_verdicts=0)
    json.dump(manifest, open(os.path.join(OUT, "NOUS_JEPA_R004_EVIDENCE_MANIFEST.json"), "w"), ensure_ascii=False, indent=1)
    if os.path.exists(os.path.join(REPO, "NOUS_JEPA_R004_RESEARCH_STATUS.json")):
        shutil.copy(os.path.join(REPO, "NOUS_JEPA_R004_RESEARCH_STATUS.json"), OUT)
    with open(os.path.join(OUT, "SHA256SUMS.txt"), "w") as f:
        for root, _, fs in os.walk(OUT):
            for fn in sorted(fs):
                if fn == "SHA256SUMS.txt":
                    continue
                p = os.path.join(root, fn)
                f.write(f"{sha(p)}  ./{os.path.relpath(p, OUT)}\n")
    print(OUT); print(len(files), "files;", sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(OUT) for x in fs) / 1e6, "MB")


if __name__ == "__main__":
    main()
