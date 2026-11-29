"""Issue a V3 approval locally after the independent audit, using the existing secret nonce."""
import argparse
import getpass
import hashlib
import os
import sys
import tempfile
import zipfile
from pathlib import Path

PACKAGE_ZIP_SHA256 = "12949f26247f4da736e8acd2b702b9fa560f1a7a97b4be34820927c8b1c06690"
PACKAGE_FILE_DIGEST = "8d99af53f1a173cc0eda8444b6cdc3bed2f4d24858af53daa49ee590d7e7a948"
INHERITANCE_SHA256 = "b9536cdd55fb68e47f69685d23111a39db937725276286e28b75ddd2dff30f16"


def make(args):
    path = Path(args.package)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PACKAGE_ZIP_SHA256:
        raise ValueError("V3 ZIP SHA mismatch")
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="srpd-v3-approval-") as d:
        with zipfile.ZipFile(path) as z:
            z.extractall(d)
        sys.path.insert(0, str(Path(d) / "SRPD_EXECUTION_PACKAGE_V3/srpd"))
        import srpd_v3_gate as G
        manifest = G.verify_package(PACKAGE_FILE_DIGEST)
        G.check_inheritance(args.inheritance, INHERITANCE_SHA256, manifest)
        G.check_qualify_approval(args.qualify_approval)
        audit = G.check_audit(args.audit, args.audit_sha256, PACKAGE_FILE_DIGEST, INHERITANCE_SHA256)
        nonce = Path(args.nonce_file).read_text(encoding="utf-8").rstrip("\r\n") if args.nonce_file else getpass.getpass("Existing QUALIFY nonce: ")
        G.check_nonce(nonce)
        fields = G.approval_fields(PACKAGE_FILE_DIGEST, INHERITANCE_SHA256, args.audit_sha256, audit["reference"])
        raw = G.json_bytes(dict(fields, root_nonce=nonce))
        out = Path(args.out)
        if out.name != "SRPD_OFFICIAL_APPROVAL.json":
            raise ValueError("Use the filename SRPD_OFFICIAL_APPROVAL.json")
        # Deterministic bytes, exclusive atomic publication, no timestamp or new nonce.
        fd, temp = tempfile.mkstemp(prefix=".private-approval-", dir=out.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.link(temp, out)
        finally:
            os.unlink(temp)
    print("OFFICIAL_APPROVAL_SHA256 =", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="SRPD_EXECUTION_PACKAGE_V3.zip")
    parser.add_argument("--inheritance", default="QUALIFICATION_INHERITANCE_RECORD.json")
    parser.add_argument("--qualify-approval", default="SRPD_QUALIFY_APPROVAL.json")
    parser.add_argument("--audit", default="SRPD_V3_INDEPENDENT_AUDIT.json")
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--nonce-file")
    parser.add_argument("--out", default="SRPD_OFFICIAL_APPROVAL.json")
    try:
        make(parser.parse_args())
    except (ValueError, RuntimeError, OSError, KeyError) as e:
        parser.exit(2, f"{e}\n")
    except Exception as e:
        parser.exit(2, f"{e}\n")
