"""Preserve raw development artifacts with byte-level checks."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    root = Path("dev-out")
    output = Path("archive-out")
    output.mkdir(exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    files.extend(Path(line) for line in subprocess.check_output(
        ["git", "ls-files", "p18_m1d"], text=True).splitlines())
    entries = {p.as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
    hashes = "".join(f"{h}  {name}\n" for name, h in sorted(entries.items())).encode()
    destination = output / "ProtoMind-P18-M1d-Development-20261123.zip"
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p, p.as_posix())
        archive.writestr("SHA256SUMS.txt", hashes)
    with ZipFile(destination) as archive:
        for name, expected in entries.items():
            assert sha256(archive.read(name)).hexdigest() == expected, name
        assert archive.read("SHA256SUMS.txt") == hashes
        assert len(set(archive.namelist())) == len(archive.namelist()) == len(entries) + 1
    print(json.dumps({"path": str(destination.resolve()), "entries_verified": len(entries),
                      "sha256": sha256(destination.read_bytes()).hexdigest(),
                      "manifest_sha256": sha256(hashes).hexdigest(),
                      "size": destination.stat().st_size}))


if __name__ == "__main__":
    main()
