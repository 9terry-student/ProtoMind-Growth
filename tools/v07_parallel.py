"""Resume an already locked suite with one independent CPU process per model.

Each worker uses the unchanged experiment module and its own output directory.
Completed runs are copied, never moved or rewritten by a worker.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from track_b_origin.persistence import write_json
from track_b_v07.experiment import ROOT, code_digest, run_suite


def main():
    folder=ROOT/"results/v07_confirmation"
    lock=json.loads((folder/"execution_lock.json").read_text(encoding="utf-8"))
    if lock['code_sha256']!=code_digest() or lock['stage']!='confirmation':
        raise ValueError('Runtime/stage mismatch')
    began=perf_counter()
    def worker(seed):
        target=ROOT/f"results/v07_workers/seed{seed}"
        target.mkdir(parents=True,exist_ok=True)
        sublock=dict(lock,seeds=[seed])
        lf=target/'execution_lock.json'
        if lf.exists() and json.loads(lf.read_text())!=sublock:
            raise ValueError('Worker lock mismatch')
        write_json(lf,sublock)
        reused=0
        for file in (folder/'runs').glob('*.json'):
            row=json.loads(file.read_text())
            if row['seed_index']!=seed:
                continue
            if row['code_sha256']!=lock['code_sha256']:
                raise ValueError('Mixed runtime fingerprints')
            for group,suffix in (('runs','.json'),('checkpoints','.pt'),('checkpoints','.integrity.json')):
                source=folder/group/(file.stem+suffix)
                dest=target/group/source.name
                dest.parent.mkdir(exist_ok=True)
                if dest.exists() and dest.read_bytes()!=source.read_bytes():
                    raise ValueError('Existing worker result differs')
                shutil.copy2(source,dest)
            reused+=1
        command=[sys.executable,'-m','track_b_v07.experiment','--out',str(target),
                 '--stage','confirmation','--seeds',str(seed),'--resume']
        with (ROOT/f'v07_worker_seed{seed}.log').open('w',encoding='utf-8') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(f'Model {seed} completed; reused {reused} runs',flush=True)
        return dict(seed=seed,reused_runs=reused,command=command)
    with ThreadPoolExecutor(max_workers=3) as executor:
        workers=list(executor.map(worker,lock['seeds']))
    for entry in workers:
        target=ROOT/f"results/v07_workers/seed{entry['seed']}"
        for group in ('runs','checkpoints'):
            for source in (target/group).iterdir():
                dest=folder/group/source.name
                if dest.exists() and dest.read_bytes()!=source.read_bytes():
                    raise ValueError('Refusing to overwrite a different completed result: '+dest.name)
                shutil.copy2(source,dest)
    run_suite(folder,'confirmation',ROOT/'evidence/formal',tuple(lock['seeds']),
              tuple(lock['conditions']),tuple(lock['scenarios']),resume=True)
    write_json(folder/'orchestration.json',dict(workers=workers,
        additional_wall_seconds=perf_counter()-began,
        original_completed_runs_reused=sum(x['reused_runs'] for x in workers),
        code_sha256=lock['code_sha256'],
        note='Initial sequential launcher stopped locally between result writes. Incomplete run replayed. Original remote Antigravity process untouched.'))


if __name__=='__main__':
    main()
