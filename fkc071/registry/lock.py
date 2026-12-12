"""Register the method and six old checkpoints before any mature transport is computed."""
import argparse,json,subprocess
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from fkc054.run import checksum
from fkc071.controls import run as controls
from fkc071.run import plan_for
from fkc071.source import ROOT,BASE,operational


def lock(pilot,control,not_yet_run,bank_work):
    r=ROOT/'registry';d=ROOT/'results';parent=ROOT.parent
    p=json.loads((r/'CONFIRMATORY-DRAFT.json').read_bytes());a,b=[json.loads(x.read_bytes()) for x in (pilot,control)]
    pp=plan_for('pilot'); f=d/'pilot_transport_bank.json'; q=d/'pilot_prior_certification.json';z=json.loads(q.read_bytes())
    if (a['status']!='PASSED' or not a['complete'] or a['H1_status']!='PILOT_ONLY' or [a['seed'] for a in a['lineages']]!=pp['seeds']
            or set(pp['seeds'])&set(p['seeds']) or p['status']!='UNLOCKED_NO_EXECUTION' or b!=controls()
            or z['status']!='PASSED' or z['transport_bank_sha256']!=checksum(f)
            or not all(x['detached']['transport_bank_sha256']==checksum(f) for x in a['lineages'])
            or not_yet_run.exists() or any(bank_work.glob('confirmatory-*'))
            or any((d/f'confirmatory_{s}.json').exists() for s in ('transport_bank','prior_certification'))):
        raise ValueError('unverified pilot split or held-out derivations already accessed')
    if subprocess.check_output(['git','diff','--name-only',BASE,'--','.',':(exclude)fkc071'],cwd=parent):
        raise ValueError('immutable earlier source changed')
    source={str(s):operational(p,s)[1] for s in p['seeds']}
    old=json.loads((parent/'fkc070/registry/CONFIRMATORY.json').read_bytes());nn=set(old['code_sha256'])|{
        'fkc070/registry/CONFIRMATORY.json','fkc071/registry/PARENT','fkc071/registry/DESIGN.md',
        'fkc071/registry/PILOT.json','fkc071/registry/CONFIRMATORY-DRAFT.json'}
    for k in ('confirmatory','pilot'):
        nn.update('fkc070/results/'+k+'_'+v+'.json' for v in ('verification','archive_receipts','resource_and_scope'))
    nn.update(str(x.relative_to(parent)) for x in ROOT.rglob('*.py'))
    nn.update(str(x.resolve().relative_to(parent)) for x in (f,q,pilot,control,d/'pilot_archive_receipts.json',d/'pilot_resource_and_scope.json'))
    p.update(status='PREREGISTERED_CONFIRMATORY',locked_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source,
             disjoint_pilot_seeds=pp['seeds'],pilot_independent_inequality_count=z['certificates'],
             pilot_report_sha256=checksum(pilot),controls_sha256=checksum(control),
             code_sha256={f:sha256((parent/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in sorted(nn)})
    with (r/'CONFIRMATORY.json').open('x') as f:json.dump(p,f,indent=2);f.write('\n')
    plan_for('confirmatory'); print('LOCKED FKC-071',p['locked_utc'],len(nn),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('pilot',type=Path);a.add_argument('control',type=Path)
    a.add_argument('not_yet_run',type=Path);a.add_argument('bank_work',type=Path);x=a.parse_args();lock(x.pilot,x.control,x.not_yet_run,x.bank_work)
