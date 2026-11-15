"""One CPU process per frozen model; disjoint worker directories and safe merge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from track_b_origin.persistence import write_json
from track_b_v08.experiment import ROOT,CONDITIONS,SCENARIOS,code_digest,run_suite


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['development','confirmation'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=list(CONDITIONS))
    args=p.parse_args();out=args.out.resolve();began=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    # Delivered archives keep canonical results, not redundant worker copies.
    # Reusing a complete canonical stage must never rerun its experiments.
    canonical=out/'execution_lock.json'
    expected=[f'{name}_seed{seed}_{condition}' for name in SCENARIOS for seed in range(3) for condition in args.conditions]
    complete=canonical.exists() and all((out/'runs'/f'{rid}.json').exists() and
        (out/'checkpoints'/f'{rid}.pt').exists() and (out/'checkpoints'/f'{rid}.integrity.json').exists() for rid in expected)
    if complete:
        lock=json.loads(canonical.read_text(encoding='utf-8'))
        if (lock['code_sha256']!=code_digest() or lock['stage']!=args.stage or
            lock['seeds']!=[0,1,2] or lock['conditions']!=args.conditions or lock['scenarios']!=list(SCENARIOS)):
            raise ValueError('Canonical completed-stage lock mismatch')
        print(f'Reused {len(expected)} complete canonical runs; no experiments or metadata rewritten',flush=True)
        return
    def worker(seed):
        target=ROOT/f'results/v08_workers/{out.name}/seed{seed}'
        command=[sys.executable,'-m','track_b_v08.experiment','--out',str(target),
                 '--stage',args.stage,'--seeds',str(seed),'--conditions',*args.conditions]
        if (target/'execution_lock.json').exists():command.append('--resume')
        with (ROOT/f'v08_{out.name}_seed{seed}.log').open('w',encoding='utf-8') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(f'{args.stage} seed {seed} complete',flush=True)
        return target
    with ThreadPoolExecutor(max_workers=3) as pool:targets=list(pool.map(worker,range(3)))
    # Create a canonical lock without running any new trajectory: all completed
    # results and checkpoints are copied from their corresponding seed worker.
    lock=json.loads((targets[0]/'execution_lock.json').read_text(encoding='utf-8'))
    lock['seeds']=[0,1,2]
    existing=out/'execution_lock.json'
    if existing.exists() and json.loads(existing.read_text())!=lock:raise ValueError('Output lock mismatch')
    write_json(existing,lock)
    for target in targets:
        for group in ('runs','checkpoints'):
            (out/group).mkdir(exist_ok=True)
            for source in (target/group).iterdir():
                dest=out/group/source.name
                if dest.exists() and dest.read_bytes()!=source.read_bytes():raise ValueError('Refusing different result overwrite')
                shutil.copy2(source,dest)
    run_suite(out,args.stage,ROOT/'evidence/formal',(0,1,2),tuple(args.conditions),tuple(SCENARIOS),resume=True)
    write_json(out/'orchestration.json',dict(wall_seconds=perf_counter()-began,
        worker_count=3,code_sha256=code_digest(),model_seeds=[0,1,2]))


if __name__=='__main__':main()
