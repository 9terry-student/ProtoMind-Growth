"""Create and verify the incremental, byte-stable FKC-046 preservation mirror."""
import argparse
from hashlib import sha1, sha256
from pathlib import Path
from shutil import copy2, copytree
from subprocess import check_output
from zipfile import ZipFile

PARENT = "a2cd972adbfa3c743de31b4fd428f0867a5bcbd5"
BRANCH = "refs/heads/research/protomind-fkc-046-autonomous-revision"


def git(*args):
    return check_output(("git", "-c", "core.autocrlf=false", *map(str, args)))


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def readback(mirror, manifest, include_manifest=True):
    for row in manifest.read_text(encoding="ascii").splitlines():
        expected, name = row.split("  ", 1)
        if file_hash(mirror / name) != expected:
            raise ValueError(f"Mirror digest differs: {name}")
    if include_manifest and (mirror / manifest.name).read_bytes() != manifest.read_bytes():
        raise ValueError("Manifest readback differs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("staging", type=Path)
    p.add_argument("mirror_parent", type=Path)
    a = p.parse_args()
    head = git("rev-parse", BRANCH).decode().strip()
    short = head[:7]
    stage = a.staging
    stage.mkdir(parents=True, exist_ok=False)
    zip_path = stage / "export.zip"
    git("archive", "--format=zip", f"--output={zip_path}", head, "fkc046", "protomind_core")
    bundle = stage / f"fkc046_{short}.bundle"
    git("bundle", "create", bundle, BRANCH, f"^{PARENT}")
    git("bundle", "verify", bundle)
    if git("bundle", "list-heads", bundle).decode().strip() != f"{head} {BRANCH}":
        raise ValueError("Incorrect branch in bundle")
    blobs = {}
    for line in git("ls-tree", "-r", head, "--", "fkc046", "protomind_core").decode().splitlines():
        meta, name = line.split("\t")
        blobs[name] = meta.split()[2]
    if git("rev-parse", "--show-object-format").strip() != b"sha1":
        raise ValueError("Unexpected Git object format")
    with ZipFile(zip_path) as z:
        if z.testzip() is not None or {n.filename for n in z.infolist() if not n.is_dir()} != blobs.keys():
            raise ValueError("Archive inventory or CRC differs")
        for name, expected in blobs.items():
            data = z.read(name)
            digest = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if digest != expected:
                raise ValueError(f"Export bytes changed: {name}")
        z.extractall(stage)
    manifest = stage / f"FKC-046_FINAL_{short}_SHA256SUMS.txt"
    files = sorted([*blobs, bundle.name])
    manifest.write_bytes("".join(f"{file_hash(stage / n)}  {n}\n" for n in files).encode("ascii"))
    target = a.mirror_parent / f"protomind_fkc_046_{short}"
    target.mkdir(exist_ok=False)
    for name in ("fkc046", "protomind_core"):
        copytree(stage / name, target / name)
    copy2(bundle, target)
    copy2(manifest, target)
    readback(target, manifest)
    print(f"{head}\n{target}\n{manifest}\n{file_hash(manifest)}\n{len(files)} mirrored files verified")


if __name__ == "__main__":
    main()
