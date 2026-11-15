"""Portable, lossless round-trip numeric transition CSV export from recorded checkpoints."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import numpy as np
from track_b_origin.persistence import write_json
from track_b_origin.representation import WIDTH,OBS
from track_b_v06.loop import load_v06_checkpoint
from track_b_v08.experiment import ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['development','confirmation'],required=True);a=p.parse_args()
    root=ROOT/f'results/v08_{a.stage}';file=root/'transitions.csv.gz';count=0;runs=0
    columns=['scenario','seed_index','condition','eval_seed','episode','phase','step','goal_action','action']
    columns += [f'h{i:02d}' for i in range(WIDTH)]+[f'y{i}' for i in range(OBS)]
    original=hashlib.sha256()
    with gzip.open(file,'wt',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for path in sorted((root/'checkpoints').glob('*.pt')):
            state=load_v06_checkpoint(path);runs+=1
            # The file identifier contains scenario names with hyphens but no '_seed'.
            scenario=path.stem.split('_seed')[0];seed_index=int(path.stem.split('_seed')[1].split('_')[0])
            for ep,log in zip(state['episodes'],state['episode_logs']):
                for t,(history,action,outcome) in enumerate(zip(ep.histories(),ep.actions,ep.outcomes)):
                    writer.writerow([scenario,seed_index,state['condition'],state['seed'],log['episode_index'],log['phase_index'],
                        t,int(t<log['horizon']),int(action),*[repr(float(x)) for x in history],*[repr(float(x)) for x in outcome]])
                    original.update(np.concatenate((history,outcome)).astype(np.float32).tobytes())
                    count+=1
    # Every row is parsed and checked for finite, round-trippable float32 features.
    read_count=0;roundtrip=hashlib.sha256()
    with gzip.open(file,'rt',encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            values=np.asarray([float(row[c]) for c in columns[9:]],dtype=np.float32)
            assert np.isfinite(values).all();roundtrip.update(values.tobytes());read_count+=1
    assert read_count==count and original.hexdigest()==roundtrip.hexdigest()
    write_json(root/'transitions_schema.json',dict(file=file.name,rows=count,runs=runs,
        bytes=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),columns=columns,
        description='All recorded ONLINE goal and continuation actions/observations; warmup evidence is in monitor/bank state, not duplicated as online rows',
        numeric_format='repr of exact stored float32 promoted to Python float; lossless float32 round trip',
        environment_actions_added=0,readback_rows=read_count,float32_rows_sha256=original.hexdigest(),exact_numeric_roundtrip=True))
    print(a.stage,runs,count,file.stat().st_size)

if __name__=='__main__':main()
