"""Build deterministic SRPD V3 package and both Kaggle entry points."""
import argparse
import base64
import difflib
import hashlib
import json
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OVERLAY = HERE / "overlay"
V2 = "SRPD_EXECUTION_PACKAGE_V2"
V3 = "SRPD_EXECUTION_PACKAGE_V3"

CONFIG = '''# User settings. Keep CPU, Internet Off. Start with VERIFY.
STAGE = "VERIFY"
OFFICIAL_APPROVAL_SHA256 = None
INPUT_ROOT = "/kaggle/input"
WORKING_ROOT = "/kaggle/working"
EXTRA_INPUT_ROOTS = []
WORKERS = None
# Optional for a fresh session: (results ZIP, private keys ZIP, results SHA-256, private keys SHA-256)
RESUME_BUNDLE = None
'''


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def document(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def build(base, evidence, release):
    release.mkdir(parents=True, exist_ok=True)
    from_cache = {}
    with zipfile.ZipFile(base) as z:
        for name in z.namelist():
            if not name.endswith("/"):
                from_cache[name.removeprefix(V2 + "/")] = z.read(name)
    old_manifest = from_cache.pop("PACKAGE_MANIFEST.json")
    additions = {f"srpd/{p.name}": p.read_bytes() for p in OVERLAY.glob("srpd_v3_*.py")}
    additions.update({
        "research/V2_PACKAGE_MANIFEST.json": old_manifest,
        "research/QUALIFICATION_EVIDENCE_RECHECK.json": (evidence / "QUALIFICATION_EVIDENCE_RECHECK.json").read_bytes(),
        "research/qualify_members.json": (evidence / "qualify_members.json").read_bytes(),
        "research/SRPD_V3_AMD1_ADOPTION_RECORD.json": (release / "SRPD_V3_AMD1_ADOPTION_RECORD.json").read_bytes(),
    })
    members = from_cache | additions
    files = {name: digest(data) for name, data in members.items()}
    file_digest = digest(json.dumps(files, sort_keys=True).encode())
    manifest = dict(version="SRPD-OFFICIAL-V3", files=files, package_sha256_of_files=file_digest)
    members["PACKAGE_MANIFEST.json"] = document(manifest)
    bundle = release / f"{V3}.zip"
    with zipfile.ZipFile(bundle, "w") as z:
        for n, data in sorted(members.items()):
            info = zipfile.ZipInfo(f"{V3}/{n}", (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    payload = bundle.read_bytes()
    zip_sha = digest(payload)
    with tempfile.TemporaryDirectory(prefix="srpd-build-") as d:
        with zipfile.ZipFile(bundle) as z:
            z.extractall(d)
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(Path(d) / V3 / "srpd"))
        import srpd_v3_gate as G
        G.require(digest(base.read_bytes()) == G.V2ZIP, "V2 base ZIP changed")
        G.verify_package(file_digest)
        inheritance = G.inheritance_fields(manifest)
        raw = G.json_bytes(inheritance)
        (release / "QUALIFICATION_INHERITANCE_RECORD.json").write_bytes(raw)
        audit = G.audit_fields(file_digest, digest(raw))
        audit["decision"] = "PENDING_INDEPENDENT_AUDIT"
        audit["reference"] = ""
        (release / "SRPD_V3_INDEPENDENT_AUDIT_TEMPLATE.json").write_bytes(G.json_bytes(audit))
    approval = (OVERLAY / "approval_template.py").read_text(encoding="utf-8")
    approval = approval.replace("@ZIP@", zip_sha).replace("@TREE@", file_digest).replace("@INHERIT@", digest(raw))
    (release / "SRPD_MAKE_OFFICIAL_APPROVAL.py").write_bytes(approval.encode())
    b64 = base64.b64encode(payload).decode()
    embed = f'PACKAGE_ZIP_SHA256 = "{zip_sha}"\nPACKAGE_FILE_DIGEST = "{file_digest}"\nPACKAGE_B64 = (\n'
    embed += "".join(f'    "{line}"\n' for line in textwrap.wrap(b64, 128)) + ")\n"
    run = (OVERLAY / "kaggle_bootstrap.py").read_text(encoding="utf-8")
    (release / "SRPD_V3_CURRENT_SESSION_ONE_CELL.py").write_bytes((CONFIG + "\n" + embed + "\n" + run).encode())
    cells = [dict(cell_type="markdown", id="intro", metadata={}, source=[
        "# SRPD OFFICIAL V3 · Kaggle CPU\n",
        "기존 Dataset을 연결하세요. CPU와 Internet Off로 시작합니다.\n",
        "독립 감사와 사용자 승인 이후 첫 설정 셀에 승인 SHA-256을 입력하고 OFFICIAL을 선택합니다.\n",
        "기존 working의 파일은 자동 탐색됩니다."
    ])]
    for name, source in (("settings", CONFIG), ("package", embed), ("run", run)):
        cells.append(dict(cell_type="code", id=name, metadata={}, execution_count=None, outputs=[], source=source.splitlines(keepends=True)))
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
                    nbformat=4, nbformat_minor=5)
    (release / "SRPD_V3_KAGGLE_OFFICIAL.ipynb").write_bytes(document(notebook))
    diffs = []
    for n, after in sorted({"PACKAGE_MANIFEST.json": members["PACKAGE_MANIFEST.json"], **additions}.items()):
        before = old_manifest if n == "PACKAGE_MANIFEST.json" else b""
        diffs.extend(difflib.unified_diff(before.decode().splitlines(keepends=True), after.decode().splitlines(keepends=True),
                                         "a/" + n if before else "/dev/null", "b/" + n))
    (release / "SRPD_V2_TO_V3_SOURCE.diff").write_bytes("".join(diffs).encode())
    (release / "V3_PACKAGE_IDENTITIES.json").write_bytes(document(dict(zip_sha256=zip_sha,
        package_sha256_of_files=file_digest, manifest_sha256=digest(members["PACKAGE_MANIFEST.json"]),
        qualification_inheritance_sha256=digest(raw), v2_files_byte_identical=len(from_cache))))
    print(zip_sha, file_digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "evidence", "release"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    build(**vars(parser.parse_args()))
