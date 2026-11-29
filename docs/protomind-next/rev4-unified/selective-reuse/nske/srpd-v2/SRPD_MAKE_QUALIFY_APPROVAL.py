"""Issue the SRPD V2 QUALIFY approval file (run by the USER on their own computer; Python 3, standard library only).

    python SRPD_MAKE_QUALIFY_APPROVAL.py --approved-by "<your name>"

Writes SRPD_QUALIFY_APPROVAL.json and SRPD_ROOT_NONCE_KEEP_SECRET.txt, and prints the approval file's SHA-256.
  * Upload ONLY SRPD_QUALIFY_APPROVAL.json to the private Kaggle Dataset.
  * Paste the printed SHA-256 into QUALIFY_APPROVAL_SHA256 (cell 1 of SRPD_KAGGLE_CPU_QUALIFY_CANDIDATE_V2.ipynb).
  * Keep SRPD_ROOT_NONCE_KEEP_SECRET.txt private and unchanged.  Its SHA-256 is committed inside the approval file; the nonce
    is revealed only in a later OFFICIAL approval (a later release), so nobody can compute the official environment roots
    before QUALIFY has produced its record.  Do not upload it anywhere, do not paste it into a chat.
This approval authorises QUALIFY only (observed DEV roots, probes p < 32, includes the SR-GOLDEN-1 replay).  It does not
authorise OFFICIAL, new roots, new probes, training, optimizer.step, AMD-1 adoption or any change of criteria."""
import argparse, datetime, hashlib, json, secrets
from pathlib import Path

PACKAGE_SHA256_OF_FILES = "85dc6240ca85848b119cd3a871b04f21779b5fdce1b01b4f1b8de19918fc95f2"
PACKAGE_ZIP_SHA256 = "437f8bec223ac2318e5137450514e2d3a0a27794646eaea4dfc4c300723f6264"
NOTEBOOK_SHA256 = "f5e850a11f5d064bcc916c87dfd353d3b5b4049cb91dba3701990fde023e0955"
RUNNER_VERSION = "SRPD-V2-QUALIFY-CANDIDATE"

ap = argparse.ArgumentParser(); ap.add_argument("--approved-by", required=True); ap.add_argument("--out-dir", default=".")
a = ap.parse_args(); d = Path(a.out_dir)
if (d / "SRPD_QUALIFY_APPROVAL.json").exists() or (d / "SRPD_ROOT_NONCE_KEEP_SECRET.txt").exists():
    raise SystemExit("an approval or nonce file already exists here: refusing to overwrite (issue each approval once)")
nonce = secrets.token_hex(32)
appr = dict(approval="SRPD QUALIFY APPROVED", stage="QUALIFY", runner_version=RUNNER_VERSION,
            package_sha256_of_files=PACKAGE_SHA256_OF_FILES, package_zip_sha256=PACKAGE_ZIP_SHA256, notebook_sha256=NOTEBOOK_SHA256,
            golden_replay="SR-GOLDEN-1 APPROVED", root_nonce_commitment_sha256=hashlib.sha256(nonce.encode()).hexdigest(),
            scope="QUALIFY only: observed DEV roots 276001-276008, probes p<32; no new root, probe, training or optimizer.step; OFFICIAL not authorised",
            approved_by=a.approved_by, issued_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
b = json.dumps(appr, indent=1, sort_keys=True).encode()
(d / "SRPD_QUALIFY_APPROVAL.json").write_bytes(b)
(d / "SRPD_ROOT_NONCE_KEEP_SECRET.txt").write_text(nonce + "\n")
print("SRPD_QUALIFY_APPROVAL.json SHA-256:", hashlib.sha256(b).hexdigest())
print("paste it into QUALIFY_APPROVAL_SHA256 in cell 1; keep SRPD_ROOT_NONCE_KEEP_SECRET.txt private")
