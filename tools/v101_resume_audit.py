"""Continue one frozen confirmation checkpoint and compare exact final state."""
import json
import shutil
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, run, restore


def main():
    torch.set_num_threads(1)
    seeds=json.loads((ROOT/'docs/v101_confirmation_seeds.json').read_text())['seeds']
    seed=seeds[0]
    source=ROOT/'results/v101_confirmation/checkpoints'
    dest=ROOT/'dist/v101/resume_audit'
    assert not dest.exists()
    (dest/'checkpoints').mkdir(parents=True)
    label=f's{seed}_growth'
    src=source/f'{label}_ep112.pt'
    target=dest/'checkpoints'/f'{label}.pt'
    shutil.copy2(src,target)
    shutil.copy2(src.with_suffix('.sha256.json'),target.with_suffix('.sha256.json'))
    run('growth',seed,0,dest)
    full=restore(source/f'{label}.pt')
    resumed=restore(target)
    assert full['done']==resumed['done']==144
    g,r=full['learner'],resumed['learner']
    assert g.events==r.events and g.curves==r.curves
    assert g.rng.bit_generator.state==r.rng.bit_generator.state
    assert full['evaluations']==resumed['evaluations']
    for name,weight in g.net.state_dict().items():
        torch.testing.assert_close(weight,r.net.state_dict()[name],rtol=0,atol=0)
    np.testing.assert_array_equal(g.gamma,r.gamma)
    np.testing.assert_array_equal(g.node_lut,r.node_lut)
    write_json(ROOT/'docs/v101_resume_confirmation.json',dict(seed=seed,from_episode=112,to_episode=144,
               exact_weights=True,exact_curves_events=True,exact_evaluations=True,exact_rng=True,exact_gamma_lut=True,
               note='Verification only; frozen policy, seeds and criteria unchanged. Wall-clock timing intentionally excluded.'))
    print('Exact confirmation continuation verified from112 to144.')


if __name__=='__main__':
    main()
