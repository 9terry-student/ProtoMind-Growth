"""Package preserved source/checkpoints and new results with verified SHA-256 manifests."""
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from track_b_origin.persistence import write_json
from track_b_v07.experiment import ROOT


def package():
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    output=ROOT/"dist/v07"
    output.mkdir(parents=True,exist_ok=True)
    source=[]
    for folder in ("track_b_origin","track_b_v02","track_b_v03","track_b_v04","track_b_v05",
                   "track_b_v05_relation_diagnostic","track_b_v06","track_b_v07","tools","docs"):
        source.extend(p for p in (ROOT/folder).rglob('*') if p.is_file()
                      and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.log'))
    source.extend(ROOT/p for p in ("README.md",".gitignore","run_v06.ps1","evidence/manifest.json"))
    # Preserve all official evidence needed for an offline rerun, including the
    # exact three graph checkpoints and the original ZIP provenance.
    source.extend(p for p in (ROOT/"evidence/formal").rglob('graph_checkpoint.pt'))
    source.extend((ROOT/"evidence/downloads").glob('*.zip'))
    results=[p for p in (ROOT/"results").rglob('*') if p.is_file()
             and 'v07_workers' not in p.parts
             and any(part.startswith('v07') for part in p.relative_to(ROOT).parts)]
    results.extend(ROOT.glob('v07_*.log'))
    manifests=[]
    for name,paths in (("Source",source),("Results",results)):
        path=output/f"ProtoMind_TrackB_v07_{name}_20261111.zip"
        if path.exists():
            raise FileExistsError(path)
        manifest=[]
        with ZipFile(path,'x',ZIP_DEFLATED,compresslevel=6) as archive:
            for file in sorted(set(paths)):
                rel=file.relative_to(ROOT).as_posix()
                data=file.read_bytes()
                archive.writestr(rel,data)
                manifest.append(dict(path=rel,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError('ZIP CRC validation failed')
            for row in manifest:
                if hashlib.sha256(archive.read(row['path'])).hexdigest()!=row['sha256']:
                    raise ValueError('ZIP hash mismatch')
        result=dict(archive=path.name,bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    source_commit=commit,files=manifest)
        write_json(path.with_suffix('.manifest.json'),result)
        manifests.append({k:v for k,v in result.items() if k!='files'})
    write_json(output/"release.json",dict(source_commit=commit,archives=manifests,
        report="docs/TRACK_B_V0_7_VERIFIED_REPORT.md",
        original_remote_workspace="untouched; original v0.7 not recovered"))
    print(json.dumps(manifests,indent=2))


if __name__=='__main__':
    package()
