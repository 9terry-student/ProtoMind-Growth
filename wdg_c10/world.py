"""Evaluator-only development lineages."""
import numpy as np
from wdg_c9.world import World

KINDS=("shared","revision","unrelated","simple")
STRUCTURE_ROOTS=[1000182611113+113*i for i in range(40)]
POLICY_ROOTS=[1000236700027+127*i for i in range(24)]


def structural(root,index):
    rng=np.random.default_rng(root)
    kind=KINDS[index//10]
    keys=rng.permutation(7)
    bits=[((np.arange(128)>>int(k))&1)^int(rng.integers(0,2)) for k in keys]
    left=bits[0]^bits[1]
    right=bits[2]&bits[3]
    common=left^right if index%2 else left|right
    nested=common^bits[4]
    if kind=="revision":
        nested=common^(bits[4]&bits[5])
    if kind=="unrelated":
        common=rng.permutation(np.tile(np.arange(2),64))
        nested=rng.permutation(np.tile(np.arange(2),64))
    if kind=="simple":
        common=bits[4]
        nested=bits[5]
    phases=[]
    for i,func in enumerate((left,right,common,nested)):
        order=rng.permutation(128).tolist()
        fit=48 if i<2 else 17
        verify=18 if i<2 else 14
        phases.append({"fit":order[:fit],"validation":order[fit:fit+verify],"hold":order[fit+verify:fit+verify+48],
                       "labels":func.tolist()})
    return kind,phases


def policies(root,index):
    kind=("shared","independent","rare")[index%3]
    w=World(root,kind,"periodic" if index%2 else "polynomial")
    a=w.sample(0,96)
    training={}
    target_step=4 if index%2==0 else 1
    alternative=3
    for mode,step in (("same",target_step),("shift",alternative)):
        training[mode]=[{key:w.sample(step,n) for key,n in (("fit",16),("probe",16),("feedback",24))}
                        for _ in range(5)]
    current={key:w.sample(target_step,n) for key,n in (("fit",16),("probe",16),("guard",12),("hold",48))}
    return kind,a,training,current
