"""Build the R008 evidence package in a NEW directory OUT (stops if OUT exists; deletes nothing).
Contents: documents, registry, analysis, source zip (git archive HEAD), branch range bundle (e941718..HEAD),
runs zip (every raw result incl. failed originals, P0/P1, queue logs, the early P1 diagnostics written outside the
repository), evidence manifest (sha256 of every raw file), SHA256SUMS.  usage: package_r008.py OUT"""
import datetime, glob, hashlib, json, os, shutil, subprocess, sys, zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXT_RUNS = os.path.abspath(os.path.join(REPO, "..", "runs_r008"))           # early P1 diagnostics (O-R7-1)
BRANCH = "research/nous-jepa-f008-generative-knowledge"
BASE = "e941718e6ab176306f483fb8984a50f42a24c185"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: package_r008.py OUT   (OUT must not exist)")
    OUT = os.path.abspath(sys.argv[1])
    if os.path.exists(OUT):
        sys.exit(f"refusing to touch existing path: {OUT}")
    if subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"]).strip():
        sys.exit("tracked files have uncommitted changes: commit first")
    os.makedirs(os.path.join(OUT, "registry")); os.makedirs(os.path.join(OUT, "analysis"))
    files = []
    docs = sorted(glob.glob(os.path.join(REPO, "NOUS_JEPA_R008_*.md")))
    for p in docs + [os.path.join(REPO, n) for n in ("R008_HYPOTHESES_AND_VERDICTS.json", "R008_RESUME_HANDOFF_KO.md", "R008_EXECUTION_STATE.json", "CLAUDE.md")]:
        if os.path.exists(p):
            shutil.copy(p, OUT); files.append(os.path.basename(p))
    for p in sorted(glob.glob(os.path.join(REPO, "registry_r008", "*"))):
        shutil.copy(p, os.path.join(OUT, "registry")); files.append("registry/" + os.path.basename(p))
    for p in sorted(glob.glob(os.path.join(REPO, "analysis_r008", "*"))):
        shutil.copy(p, os.path.join(OUT, "analysis")); files.append("analysis/" + os.path.basename(p))
    src = os.path.join(OUT, "NOUS_JEPA_F008_source.zip")
    subprocess.check_call(["git", "-C", REPO, "archive", "--format=zip", "-o", src, "HEAD", "--", "code", "registry_r008", "analysis_r008",
                           "R008_RESUME_HANDOFF_KO.md", "R008_EXECUTION_STATE.json", "R008_HYPOTHESES_AND_VERDICTS.json", "CLAUDE.md",
                           "queue_r008.sh", "queue_r008_b.sh"] + [os.path.basename(p) for p in docs])
    files.append(os.path.basename(src))
    head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()
    bun = os.path.join(OUT, f"NOUS_JEPA_F008_branch_{head[:7]}.bundle")
    subprocess.check_call(["git", "-C", REPO, "bundle", "create", bun, f"{BASE}..{BRANCH}"], stderr=subprocess.DEVNULL)
    files.append(os.path.basename(bun))
    rz = os.path.join(OUT, "R008_runs.zip"); raw = {}
    with zipfile.ZipFile(rz, "w", zipfile.ZIP_DEFLATED) as z:
        for base, prefix in ((os.path.join(REPO, "runs_r008"), "runs_r008"), (EXT_RUNS, "runs_r008_outside_repo")):
            for root, _, fs in os.walk(base):
                for f in sorted(fs):
                    p = os.path.join(root, f); rel = prefix + "/" + os.path.relpath(p, base).replace(os.sep, "/")
                    z.write(p, rel); raw[rel] = sha(p)
        for p in sorted(glob.glob(os.path.join(REPO, "q_r008_*.log")) + glob.glob(os.path.join(REPO, "runs_e1_queue.log"))):
            rel = "queue_logs/" + os.path.basename(p); z.write(p, rel); raw[rel] = sha(p)
    files.append(os.path.basename(rz))
    st = os.path.join(REPO, "R008_EXECUTION_STATE.json")
    exps = ("E1", "E1D", "E2", "E3", "E4", "E4M", "E5", "E6", "E7", "E8", "P1", "P0")
    manifest = dict(study="NOUS-JEPA-FOUNDATION-008", created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    provenance="EXTERNAL_RESEARCH_AGENT", git_branch=BRANCH, git_head=head, base_commit=BASE + " (R007 head)",
                    bundle_range=("R008 commits only (e941718..HEAD); NOT self-contained. Restore order: R004 bundle (Drive "
                                  "FOUNDATION_004_KOOPMAN_JEPA_LOOM) -> R005 bundle R005_branch_e039eb5.bundle (FOUNDATION_005_KC_LOOM_INTEGRATION) -> "
                                  "R006 range bundle (FOUNDATION_006_RECURSIVE_DISCOVERY, e039eb5..46afebd) -> R007 range bundle "
                                  "(FOUNDATION_007_KNOWLEDGE_FORMATION/R007_FINAL_20261130T0958Z, 46afebd..e941718) -> this bundle. The full "
                                  "history is on GitHub (branch research/nous-jepa-f008-generative-knowledge)."),
                    execution_state=json.load(open(st, encoding="utf-8")) if os.path.exists(st) else None,
                    raw_files_sha256=raw, n_raw_files=len(raw),
                    n_job_results={e: sum(1 for k in raw if k.startswith(f"runs_r008/{e}/") and k.count("/") == 2 and k.endswith(".json") and not k.endswith("FAILED.json")) for e in exps},
                    n_failed_preserved=sum(1 for k in raw if k.endswith(".FAILED.json")),
                    model_states="closed-form statistics are rebuilt from the raw episodes by seed; the K2 meta-trained state is runs_r008/E4M/k2_meta_state.pt (+ result.state); GKC tables and lineage inside each raw JSON",
                    information_boundary="kcg/kcd Core modules never import evaluator modules (P0 static scan runs_r008/P0/P0_R008_checks.json); evaluator outputs never feed Core decisions",
                    official_state_modified=False, confirmation_verdicts=0)
    with open(os.path.join(OUT, "R008_EVIDENCE_MANIFEST.json"), "w", encoding="utf-8", newline="\n") as f:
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
