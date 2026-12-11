"""Export exact Git blobs, bundle the increment, and verify the Drive mirror."""
import argparse
from hashlib import sha1
from pathlib import Path
from shutil import copy2, copytree
from zipfile import ZipFile

from fkc046.preserve import file_hash, git, readback

PARENT = "11653f90b048a28bcb07159c86f59e00f6136756"
BRANCH = "refs/heads/research/protomind-fkc-047-developmental-trajectories"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("staging", type=Path)
    p.add_argument("mirror_parent", type=Path)
    a = p.parse_args()
    head = git("rev-parse", BRANCH).decode().strip()
    short = head[:7]
    stage = a.staging
    stage.mkdir(parents=True, exist_ok=False)
    bundle = stage / f"fkc047_{short}.bundle"
    git("bundle", "create", bundle, BRANCH, f"^{PARENT}")
    git("bundle", "verify", bundle)
    if git("bundle", "list-heads", bundle).decode().strip() != f"{head} {BRANCH}":
        raise ValueError("Incorrect bundle branch")
    files = {}
    for line in git("ls-tree", "-r", head, "--", "fkc047", "protomind_core").decode().splitlines():
        meta, name = line.split("\t")
        files[name] = meta.split()[2]
    archive = stage / "export.zip"
    git("archive", "--format=zip", f"--output={archive}", head, "fkc047", "protomind_core")
    if git("rev-parse", "--show-object-format").strip() != b"sha1":
        raise ValueError("Unexpected Git object format")
    with ZipFile(archive) as z:
        if z.testzip() is not None or {x.filename for x in z.infolist() if not x.is_dir()} != files.keys():
            raise ValueError("Export CRC or names changed")
        for n, expected in files.items():
            content = z.read(n)
            if sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != expected:
                raise ValueError(f"Export changed {n}")
        z.extractall(stage)
    manifest = stage / f"FKC-047_FINAL_{short}_SHA256SUMS.txt"
    listing = sorted([*files, bundle.name])
    manifest.write_bytes("".join(f"{file_hash(stage / n)}  {n}\n" for n in listing).encode("ascii"))
    target = a.mirror_parent / f"protomind_fkc_047_{short}"
    target.mkdir(exist_ok=False)
    for n in ("fkc047", "protomind_core"):
        copytree(stage / n, target / n)
    copy2(bundle, target)
    copy2(manifest, target)
    readback(target, manifest)
    print(f"{head}\n{manifest}\n{file_hash(manifest)}\n{len(listing)} mirrored files verified")


if __name__ == "__main__":
    main()
