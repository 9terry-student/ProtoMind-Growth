"""Recover preserved models and independently train two new bootstrap replicas on CPU."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import torch
from track_b_origin.persistence import save_checkpoint,write_json
from track_b_origin.world_model import WorldModel
from track_b_v03.experiment import train
from track_b_v05.experiment import COUNTS,build_nodes
from track_b_v05.environment import collect,evidence
from track_b_v05.planning import Prediction
from track_b_v05.core import Relations,propose
ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=ROOT/'evidence/v09';(out/'checkpoints').mkdir(parents=True,exist_ok=True)
    rows=[]
    for i in range(5):
        dest=out/'checkpoints'/f'model{i}.pt'
        if i<3:
            names=('E5-m157-e8101','E5-m283-e9301','E5-m409-e10901')
            source=ROOT.parent/'v07_recovery/evidence/formal'/f'E5_seed{i}'/'runs'/names[i]/'graph_checkpoint.pt'
            if not dest.exists():shutil.copyfile(source,dest)
            if source.exists():assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256(dest.read_bytes()).digest()
            regression=ROOT/'evidence/formal'/f'E5_seed{i}'/'runs'/names[i]/'graph_checkpoint.pt'
            regression.parent.mkdir(parents=True,exist_ok=True)
            if not regression.exists():shutil.copyfile(dest,regression)
            row=dict(index=i,origin='preserved v0.8',model_seed=(157,283,409)[i],environment_seed=(8101,9301,10901)[i])
        else:
            ms,es=((523,13201),(647,15701))[i-3]
            row=dict(index=i,origin='fresh independent bootstrap',model_seed=ms,environment_seed=es)
            if not dest.exists():
                torch.manual_seed(ms);model=WorldModel('cpu')
                pools={role:tuple(collect('E5',es+1000*j,f'bootstrap/{i}/{role}',n,
                           model if role=='edge_fit' else None)) for j,(role,n) in enumerate(COUNTS.items()) if role=='train'}
                train(model,evidence(pools['train']),ms,updates=96)
                for j,(role,n) in enumerate(COUNTS.items()):
                    if role!='train':pools[role]=tuple(collect('E5',es+1000*j,f'bootstrap/{i}/{role}',n,model if role=='edge_fit' else None))
                bank,trace=build_nodes(model,evidence(pools['node_fit']),evidence(pools['node_hold']))
                cells=tuple(bank.live.values());predictor=Prediction(model,cells);graph=Relations()
                _,ranked=propose(cells,predictor.samples(pools['edge_fit']),predictor.samples(pools['edge_hold']),graph)
                save_checkpoint(dest,dict(model=model.state(),bank=bank,graph=graph,protocol=row),'cpu')
                # Preserve every bootstrap observation, not only selected cell evidence.
                arrays={}
                for role,eps in pools.items():
                    arrays[role+'_history']=np.stack([e.history for e in eps]);arrays[role+'_actions']=np.stack([e.actions for e in eps]);arrays[role+'_outcomes']=np.stack([e.outcomes for e in eps])
                np.savez_compressed(out/f'bootstrap{i}_raw.npz',**arrays)
                write_json(out/f'bootstrap{i}_discovery.json',dict(proposals=trace,ranked=ranked,cells=len(cells),relations=len(graph.approved(cells))))
        row.update(path=dest.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size)
        rows.append(row);print(json.dumps(row),flush=True)
    write_json(out/'models.json',dict(device='cpu',models=rows,original_training_protocol='v05 COUNTS; 96 x 32 optimization rows; independent random weight initialization'))

if __name__=='__main__':main()
