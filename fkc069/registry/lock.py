"""Freeze disjoint FKC-069 world-pair scope before the six mature worlds advance."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from fkc054.run import checksum
from fkc069.controls import run as controls
from fkc069.run import plan_for
from fkc069.source import ROOT,BASE,operational


def lock(pilot,controlled,not_yet_run):
    r=ROOT/'registry'; d=ROOT/'results'; q=ROOT.parent
    p=json.loads((r/'CONFIRMATORY-DRAFT.json').read_bytes()); x,b=[json.loads(y.read_bytes()) for y in (pilot,controlled)]
    pp=plan_for('pilot')
    if (x['status']!='PASSED' or not x['complete'] or x['H1_status']!='PILOT_ONLY'
            or [a['seed'] for a in x['lineages']]!=pp['seeds'] or set(pp['seeds'])&set(p['seeds'])
            or p['status']!='UNLOCKED_NO_EXECUTION' or not_yet_run.exists()
            or len(x['all_lineage_pairs'])!=1 or len(x['lineages'])!=2):
        raise ValueError('incomplete independent disjoint pilots or existing mature data')
    if b!=controls():raise ValueError('prelock procedural controls disagreed')
    if subprocess.check_output(['git','diff','--name-only',BASE,'--','.',':(exclude)fkc069'],cwd=q):
        raise ValueError('an immutable predecessor file changed')
    old=json.loads((q/'fkc068/registry/CONFIRMATORY.json').read_bytes())
    fn=set(old['code_sha256'])|{'fkc068/registry/CONFIRMATORY.json','fkc069/registry/DESIGN.md','fkc069/registry/PARENT',
                              'fkc069/registry/PILOT.json','fkc069/registry/CONFIRMATORY-DRAFT.json'}
    fn.update(str(y.relative_to(q)) for y in ROOT.rglob('*.py'))
    for case in ('pilot','confirmatory'):
        fn.update('fkc068/results/'+case+'_'+tag+'.json' for tag in ('archive_receipts','resource_and_scope','verification'))
    for f in (pilot,controlled,d/'pilot_archive_receipts.json',d/'pilot_resource_and_scope.json'):
        fn.add(str(f.resolve().relative_to(q)))
    p.update(status='PREREGISTERED_CONFIRMATORY',locked_utc=datetime.now(timezone.utc).isoformat(),
             disjoint_pilot_seeds=pp['seeds'],control_report_sha256=checksum(controlled),pilot_report_sha256=checksum(pilot),
             source_sha256={str(s):operational(p,s)[1] for s in p['seeds']},
             code_sha256={f:sha256((q/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in sorted(fn)})
    with (r/'CONFIRMATORY.json').open('x') as f:json.dump(p,f,indent=2);f.write('\n')
    plan_for('confirmatory');print('LOCKED FKC-069',p['locked_utc'],len(fn),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('pilot',type=Path);a.add_argument('controls',type=Path)
    a.add_argument('not_yet_run',type=Path);x=a.parse_args();lock(x.pilot,x.controls,x.not_yet_run)
