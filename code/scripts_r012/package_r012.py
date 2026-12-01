"""R012 evidence package: python scripts_r011/package_r012.py OUT_DIR  (refuses an existing OUT_DIR).
Contents: docs 00-05, verdicts/state/handoff, registry_r012, analysis_r012, R012_runs.zip (runs_r012 without code snapshots,
checkpoints included), a git range bundle b20e4d6..HEAD (NOT self-contained: restores on top of the R011 bundle chain /
any clone containing b20e4d6), and SHA256SUMS over every file. Verifies the zip and the bundle after writing."""
import os, sys, json, glob, shutil, zipfile, hashlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
out = sys.argv[1]
if os.path.exists(out):
    sys.exit(f"refusing existing {out}")
os.makedirs(out)
for f in sorted(glob.glob(os.path.join(REPO, "NOUS_JEPA_R012_*.md"))) + [os.path.join(REPO, x) for x in
        ("R012_HYPOTHESES_AND_VERDICTS.json", "R012_EXECUTION_STATE.json", "R012_RESUME_HANDOFF_KO.md")]:
    if os.path.exists(f):
        shutil.copy2(f, out)
for d in ("registry_r012", "analysis_r012"):
    shutil.copytree(os.path.join(REPO, d), os.path.join(out, d))
z = os.path.join(out, "R012_runs.zip"); n = 0
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for root, dirs, files in os.walk(os.path.join(REPO, "runs_r012")):
        if "/_snap" in root.replace("\\", "/"):
            continue
        for fn in files:
            p = os.path.join(root, fn); f.write(p, os.path.relpath(p, REPO)); n += 1
with zipfile.ZipFile(z) as f:
    assert f.testzip() is None
head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
bundle = os.path.join(out, "R012_range_b20e4d6..HEAD.bundle")
subprocess.check_call(["git", "-C", REPO, "bundle", "create", bundle, f"b20e4d6..research/nous-jepa-f012-generative-learning"])
ver = subprocess.run(["git", "-C", REPO, "bundle", "verify", bundle], capture_output=True, text=True)
sums = []
for root, dirs, files in os.walk(out):
    for fn in sorted(files):
        p = os.path.join(root, fn)
        sums.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, out).replace(os.sep, '/')}")
open(os.path.join(out, "SHA256SUMS"), "w", newline="\n").write("\n".join(sums) + "\n")
meta = dict(head=head, runs_files=n, bundle_verify_rc=ver.returncode, bundle_note="range bundle b20e4d6..HEAD; needs a repository containing b20e4d6 (R011 package or GitHub)",
            files=len(sums))
json.dump(meta, open(os.path.join(out, "PACKAGE_META.json"), "w"), indent=1)
print(json.dumps(meta))
