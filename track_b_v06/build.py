"""Deterministic reproducible source and results archiver for ProtoMind Track B v0.6."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


PACKAGES = (
    "track_b_origin",
    "track_b_v02",
    "track_b_v03",
    "track_b_v04",
    "track_b_v05",
    "track_b_v05_relation_diagnostic",
    "track_b_v06",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_source_archive(repo_root: Path, out_zip: Path) -> dict:
    repo_root = Path(repo_root)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for pkg in PACKAGES:
        pkg_dir = repo_root / pkg
        if pkg_dir.exists():
            for p in sorted(pkg_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    files.append(p)
    for extra in ("README.md", "run_v06.ps1"):
        ep = repo_root / extra
        if ep.exists():
            files.append(ep)
    docs_dir = repo_root / "docs"
    if docs_dir.exists():
        for p in sorted(docs_dir.rglob("*.md")):
            if p.is_file():
                files.append(p)

    manifest = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in files:
            rel = fpath.relative_to(repo_root).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(2026, 11, 10, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            data = fpath.read_bytes()
            zf.writestr(info, data)
            manifest.append(
                {
                    "path": rel,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    zip_sha = sha256_file(out_zip)
    manifest_data = {
        "archive": out_zip.name,
        "archive_bytes": out_zip.stat().st_size,
        "archive_sha256": zip_sha,
        "file_count": len(manifest),
        "files": manifest,
    }
    out_zip.with_suffix(".manifest.json").write_text(
        json.dumps(manifest_data, indent=2), encoding="utf-8"
    )
    return manifest_data


def build_results_archive(results_dir: Path, out_zip: Path) -> dict:
    results_dir = Path(results_dir)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(results_dir.rglob("*")):
            if fpath.is_file():
                rel = fpath.relative_to(results_dir).as_posix()
                info = zipfile.ZipInfo(rel, date_time=(2026, 11, 10, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                data = fpath.read_bytes()
                zf.writestr(info, data)
                manifest.append(
                    {
                        "path": rel,
                        "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
    zip_sha = sha256_file(out_zip)
    manifest_data = {
        "archive": out_zip.name,
        "archive_bytes": out_zip.stat().st_size,
        "archive_sha256": zip_sha,
        "file_count": len(manifest),
        "files": manifest,
    }
    out_zip.with_suffix(".manifest.json").write_text(
        json.dumps(manifest_data, indent=2), encoding="utf-8"
    )
    return manifest_data


def main():
    parser = argparse.ArgumentParser(description="Build Track B v0.6 reproducible archives")
    parser.add_argument("--repo", default=Path("."), type=Path)
    parser.add_argument("--source-zip", required=True, type=Path)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--results-zip", type=Path, default=None)
    args = parser.parse_args()

    s_man = build_source_archive(args.repo, args.source_zip)
    print("Source ZIP:", s_man["archive"], "SHA256:", s_man["archive_sha256"], "Files:", s_man["file_count"])
    if args.results_dir and args.results_zip:
        r_man = build_results_archive(args.results_dir, args.results_zip)
        print("Results ZIP:", r_man["archive"], "SHA256:", r_man["archive_sha256"], "Files:", r_man["file_count"])


if __name__ == "__main__":
    main()
