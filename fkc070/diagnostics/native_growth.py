"""Post-lock illustration that unchanged native proof construction continued."""
import json
from pathlib import Path
from fkc053.verify import need
from fkc069.assay import certify_local,universe
from fkc069.collect import archive
from fkc070.run import plan_for
from fkc070.source import histories,operational


def check(seed=54121):
    p=plan_for('confirmatory');z=json.loads((Path('../fkc070-confirm-review')/f'{seed}.json').read_bytes());q,=z['lineages']
    need(z['status']=='PASSED' and q['seed']==seed and q['verified_end']==p['periods'],'native independent replay incomplete')
    d=Path('../fkc070-confirm-pack'); r=json.loads((d/f'{seed}.json').read_bytes())
    a,h=operational(p,seed); logs,snaps=archive(d/r['name'],r,p,seed,q['end_state_digest']);snaps[p['boundary']]=a['final_checkpoint']
    need(h==q['initial_checkpoint_sha256'],'wrong original source for descriptive later proof')
    earlier=histories(p,seed);z,*_=universe(earlier,logs,snaps,p)
    x=z['candidate_rows']; priority=sorted(x,key=lambda k:(not x[k]['active_trajectory'][0][1],x[k]['period'],x[k]['ordinal'],k))[:12]
    a,_=certify_local(earlier,logs,snaps,p,{k:x[k] for k in priority})
    for k in priority:
        if a[k]['status']=='VERIFIED_NEW':
            return {'scope':'descriptive_actual_native_growth_not_functional_forecast','seed':seed,'first_open_native_census':z['scope'],
                    'independently_checked_example':x[k],'independent_receipt_scope':a[k]}
    return {'scope':'descriptive_actual_native_growth_not_functional_forecast','seed':seed,'first_open_native_census':z['scope'],
            'no_independently_verified_example_in_first_twelve':True}

if __name__=='__main__':print(json.dumps(check(),indent=2),flush=True)
