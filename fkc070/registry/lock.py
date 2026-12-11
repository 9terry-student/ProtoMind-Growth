"""Lock the inherited candidate forecasts and exact sources before new mature observations."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from fkc054.run import checksum
from fkc070.controls import run as controls
from fkc070.run import plan_for
from fkc070.source import ROOT,BASE,operational


def lock(pilot,checked,not_yet_run):
    r=ROOT/'registry';d=ROOT/'results';parent=ROOT.parent
    p=json.loads((r/'CONFIRMATORY-DRAFT.json').read_bytes());x,k=[json.loads(a.read_bytes()) for a in (pilot,checked)]
    pp=plan_for('pilot'); two=d/'pilot_forecasts.json',d/'confirmatory_forecasts.json'
    if (x['status']!='PASSED' or not x['complete'] or x['H1_status']!='PILOT_ONLY' or k!=controls()
            or [a['seed'] for a in x['lineages']]!=pp['seeds'] or set(pp['seeds'])&set(p['seeds'])
            or p['status']!='UNLOCKED_NO_EXECUTION' or not_yet_run.exists()
            or not all(a['detached']['forecast_bank_sha256']==checksum(two[0]) for a in x['lineages'])):
        raise ValueError('wrong disjoint pilot, bound bank or already executed held-out future')
    if subprocess.check_output(['git','diff','--name-only',BASE,'--','.',':(exclude)fkc070'],cwd=parent):
        raise ValueError('immutable historical phase changed')
    source={str(s):operational(p,s)[1] for s in p['seeds']}
    held=json.loads(two[1].read_bytes())
    if held['exact_predecessor_commit']!=BASE or held['cohort']!='confirmatory' or \
       {str(a['seed']):a['initial_checkpoint_sha256'] for a in held['lineages']}!=source:
        raise ValueError('unmatched prospective mature bank or initial sources')
    old=json.loads((parent/'fkc069/registry/CONFIRMATORY.json').read_bytes());names=set(old['code_sha256'])|{
        'fkc069/registry/CONFIRMATORY.json','fkc070/registry/PARENT','fkc070/registry/DESIGN.md',
        'fkc070/registry/PILOT.json','fkc070/registry/CONFIRMATORY-DRAFT.json'}
    for cohort in ('confirmatory','pilot'):
        names.update('fkc069/results/'+cohort+'_'+a+'.json' for a in ('verification','archive_receipts','resource_and_scope'))
    names.update(str(f.relative_to(parent)) for f in ROOT.rglob('*.py'))
    names.update(str(f.resolve().relative_to(parent)) for f in (*two,pilot,checked,d/'pilot_archive_receipts.json',d/'pilot_resource_and_scope.json'))
    p.update(status='PREREGISTERED_CONFIRMATORY',locked_utc=datetime.now(timezone.utc).isoformat(),forecast_bank_sha256=checksum(two[1]),
             source_sha256=source,pilot_report_sha256=checksum(pilot),controls_sha256=checksum(checked),
             pilot_seed_disjoint=pp['seeds'],code_sha256={d:sha256((parent/d).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for d in sorted(names)})
    with (r/'CONFIRMATORY.json').open('x') as f:json.dump(p,f,indent=2);f.write('\n')
    plan_for('confirmatory');print('LOCKED FKC-070',p['locked_utc'],len(names),'initial forecast count',held['forecast_count'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('pilot',type=Path);a.add_argument('controls',type=Path)
    a.add_argument('not_yet_run',type=Path);x=a.parse_args();lock(x.pilot,x.controls,x.not_yet_run)
