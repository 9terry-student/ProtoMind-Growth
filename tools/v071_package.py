"""Offline source, research data, and checkpoint bundles with verified hashes."""
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED

from track_b_origin.persistence import write_json
from track_b_v071.experiment import ROOT


def main():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    out=ROOT/'dist/v071';out.mkdir(parents=True,exist_ok=True)
    source=[]
    for folder in ('track_b_origin','track_b_v02','track_b_v03','track_b_v04','track_b_v05',
                   'track_b_v05_relation_diagnostic','track_b_v06','track_b_v07','track_b_v071','tools','docs'):
        source.extend(p for p in (ROOT/folder).rglob('*') if p.is_file()
                      and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.log'))
    source.extend(ROOT/p for p in ('README.md','.gitignore','run_v06.ps1','evidence/manifest.json'))
    source.extend((ROOT/'evidence/downloads').glob('*.zip'))
    source.extend((ROOT/'evidence/formal').rglob('graph_checkpoint.pt'))
    research=[p for p in (ROOT/'results').rglob('*') if p.is_file()
              and 'v071_workers' not in p.parts
              and any(part.startswith('v071') for part in p.relative_to(ROOT).parts)]
    checkpoints=[p for p in research if p.suffix=='.pt']
    results=[p for p in research if p.suffix!='.pt']+list(ROOT.glob('v071_*.log'))
    releases=[]
    for label,paths in (('Source',source),('Results',results),('Checkpoints',checkpoints)):
        path=out/f'ProtoMind_TrackB_v071_{label}_20261116.zip'
        if path.exists():raise FileExistsError(path)
        rows=[]
        with ZipFile(path,'x',ZIP_DEFLATED,compresslevel=6) as archive:
            for file in sorted(set(paths)):
                data=file.read_bytes();name=file.relative_to(ROOT).as_posix()
                archive.writestr(name,data)
                rows.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        with ZipFile(path) as archive:
            assert archive.testzip() is None
            for row in rows:assert hashlib.sha256(archive.read(row['path'])).hexdigest()==row['sha256']
        item=dict(name=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  source_commit=commit,files=rows)
        write_json(path.with_suffix('.manifest.json'),item)
        releases.append({k:v for k,v in item.items() if k!='files'})
    write_json(out/'release.json',dict(source_commit=commit,archives=releases,
        fixed_runtime_commit='a29bb40134556fe1b6fdfee9803d27fcd995b21a',
        finalization_date='2026-11-16',new_experiments_on_resume=0,
        baseline='68028d62973eef988c58738e569945ed2b90eeeb',
        report='docs/TRACK_B_V0_7_1_VERIFIED_REPORT.md',
        provenance='Original v0.7 preserved; v071_smoke is a preflight run before primary-metric warmup correction, not policy selection or confirmation.'))
    print(json.dumps(releases,indent=2))


if __name__=='__main__':main()
