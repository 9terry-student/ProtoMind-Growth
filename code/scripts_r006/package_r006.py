"""Build the R006 evidence package in a NEW directory OUT (the script stops if OUT exists; it deletes nothing).
Contents: documents, registry, analysis, source zip (git archive HEAD), branch bundle, runs zip (every raw result,
failed originals, queue logs; model states are inside the raw JSON files), evidence manifest (sha256 of every raw
file), research status, SHA256SUMS.  Usage: package_r006.py OUT"""
import datetime, glob, hashlib, json, os, shutil, subprocess, sys, zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BRANCH = "research/nous-jepa-f006-recursive-discovery"
BASE = "e039eb5f00d858fd0da824319312cbd93c1fb56e"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: package_r006.py OUT   (OUT must not exist)")
    OUT = os.path.abspath(sys.argv[1])
    if os.path.exists(OUT):
        sys.exit(f"refusing to touch existing path: {OUT}")
    if subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"]).strip():
        sys.exit("tracked files have uncommitted changes: commit first")
    os.makedirs(os.path.join(OUT, "registry")); os.makedirs(os.path.join(OUT, "analysis"))
    files = []
    for p in sorted(glob.glob(os.path.join(REPO, "NOUS_JEPA_R006_*.md"))) + [os.path.join(REPO, n) for n in
             ("R006_HYPOTHESES_AND_VERDICTS.json", "R006_RESUME_HANDOFF_KO.md", "R006_EXECUTION_STATE.json")]:
        if os.path.exists(p):
            shutil.copy(p, OUT); files.append(os.path.basename(p))
    for p in sorted(glob.glob(os.path.join(REPO, "registry_r006", "*"))):
        shutil.copy(p, os.path.join(OUT, "registry")); files.append("registry/" + os.path.basename(p))
    for p in sorted(glob.glob(os.path.join(REPO, "analysis_r006", "*"))):
        shutil.copy(p, os.path.join(OUT, "analysis")); files.append("analysis/" + os.path.basename(p))
    src = os.path.join(OUT, "NOUS_JEPA_F006_source.zip")
    subprocess.check_call(["git", "-C", REPO, "archive", "--format=zip", "-o", src, "HEAD", "--", "code", "registry_r006",
                           "R006_RESUME_HANDOFF_KO.md", "R006_EXECUTION_STATE.json"] + [os.path.basename(p) for p in glob.glob(os.path.join(REPO, "NOUS_JEPA_R006_*.md"))])
    files.append(os.path.basename(src))
    bun = os.path.join(OUT, "NOUS_JEPA_F006_branch.bundle")
    subprocess.check_call(["git", "-C", REPO, "bundle", "create", bun, f"{BASE}..{BRANCH}"], stderr=subprocess.DEVNULL)
    files.append(os.path.basename(bun))
    rz = os.path.join(OUT, "R006_runs.zip"); raw = {}
    with zipfile.ZipFile(rz, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(os.path.join(REPO, "runs_r006")):
            for f in sorted(fs):
                p = os.path.join(root, f); rel = os.path.relpath(p, REPO).replace(os.sep, "/")
                z.write(p, rel); raw[rel] = sha(p)
    files.append(os.path.basename(rz))
    head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()
    st = os.path.join(REPO, "R006_EXECUTION_STATE.json")
    manifest = dict(study="NOUS-JEPA-FOUNDATION-006", created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    provenance="EXTERNAL_RESEARCH_AGENT", git_branch=BRANCH, git_head=head,
                    base_commit="e039eb5f00d858fd0da824319312cbd93c1fb56e (R005)", bundle_range="R006 commits only (e039eb5..HEAD). Prerequisite: R005 bundle R005_branch_e039eb5.bundle (Drive FOUNDATION_005_KC_LOOM_INTEGRATION). The local workspace is a partial clone (blob:none) inherited from the R005 workspace, so a full-history bundle cannot be made locally; the full history is on GitHub.",
                    execution_state=json.load(open(st, encoding="utf-8")) if os.path.exists(st) else None,
                    raw_files_sha256=raw, n_raw_files=len(raw),
                    n_job_results={e: sum(1 for k in raw if k.startswith(f"runs_r006/{e}/") and k.count("/") == 2 and k.endswith(".json") and not k.endswith("FAILED.json"))
                                   for e in ("P0", "P1E1", "P1E6", "E1", "E2", "E3", "E4", "E5", "E6")},
                    model_states="inside each raw JSON under result.states (KC v2 parameters, GRU parameters, closed-form statistics where saved)",
                    files={f: sha(os.path.join(OUT, f)) for f in files},
                    information_boundary="hcd Core modules never import evaluator modules (P0 static scan); evaluator outputs never feed Core decisions",
                    official_state_modified=False, confirmation_verdicts=0)
    with open(os.path.join(OUT, "R006_EVIDENCE_MANIFEST.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n") as f:
        for root, ds, fs in os.walk(OUT):
            ds.sort()
            for fn in sorted(fs):
                if fn == "SHA256SUMS.txt":
                    continue
                p = os.path.join(root, fn)
                f.write(f"{sha(p)}  ./{os.path.relpath(p, OUT).replace(os.sep, '/')}\n")
    print(OUT, len(files) + 2, "files", round(sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(OUT) for x in fs) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
