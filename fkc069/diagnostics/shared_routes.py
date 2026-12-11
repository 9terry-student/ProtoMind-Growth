"""Verify the descriptive shared actual proof paths, without awarding registered distinct-path credit."""
from itertools import combinations
import json
from pathlib import Path
from fkc053 import lambda_check as L
from fkc053.verify import equation,need
from fkc054.run import checksum
from fkc064.assay import verify_receipt
from fkc069.assay import certify_local,independent_key
from fkc069.collect import archive
from fkc069.run import plan_for
from fkc069.source import histories,operational


def audit():
    p=plan_for('confirmatory'); work=Path('../fkc069-confirm-review');pack=Path('../fkc069-confirm-pack');d=Path('fkc069/results')
    z=json.loads((d/'confirmatory_verification.json').read_bytes()); data={}; by={a['seed']:a for a in z['lineages']}
    need(z['status']=='PASSED' and z['complete'],'registered official result required')
    for s in p['seeds']:
        f=work/f'{s}.json';need(checksum(f)==by[s]['original_verifier_sha256'],'changed exact verified candidate catalogue')
        data[s]=json.loads(f.read_bytes())['local_catalogue']['candidates']
    found={};chosen={s:{} for s in data}; check={}
    for s,t in combinations(p['seeds'],2):
        m=sorted(data[s].keys()&data[t].keys())
        if m:found[s,t]=m
        for k in m:chosen[s][k]=data[s][k];chosen[t][k]=data[t][k]
    for s,c in chosen.items():
        if not c:continue
        o,h=operational(p,s);a=by[s];r=json.loads((pack/f'{s}.json').read_bytes());logs,snaps=archive(pack/r['name'],r,p,s,a['end_state_digest'])
        need(h==a['initial_checkpoint_sha256'],'unexpected original boundary for shared proof path')
        snaps[p['boundary']]=o['final_checkpoint'];prev=histories(p,s)
        v=snaps[p['periods']]; env=L.tool_terms(v,v['online_theory']['teids'])
        for sig,x in c.items():
            need(independent_key(x['key'],env)==sig and L.opens(equation(x['key']),env),'independent native equation truth failed')
            verify_receipt(x,lambda k:independent_key(k,env),prev,logs,snaps[p['boundary']])
            need(all(L.opens(equation(k),env) for k in x['ordered_parents']),'independent native premise truth failed')
        check[s],_=certify_local(prev,logs,snaps,p,c)
    proof=[]; links=[]
    for (s,t),members in found.items():
        for k in members:
            a,b=(data[v][k] for v in (s,t));order=a['ordered_parent_signatures']==b['ordered_parent_signatures']
            proof.append({'pair':[s,t],'signature':k,'original_forms':[a,b],'same_full_ordered_prior_premises':order,
                          'old_one_law_check':[check[v][k] for v in (s,t)],'both_independently_true':True})
            for i,root in enumerate(a['ordered_parent_signatures']):
                if order and root in members and all(data[v][root]['period']<data[v][k]['period'] for v in (s,t)):
                    need(any(q['position']==i and q['signature']==root for q in a['old_actual_roles']) and
                         any(q['position']==i and q['signature']==root for q in b['old_actual_roles']),
                         'shared earlier edge was not in both exact ordered old carried roles')
                    links.append({'pair':[s,t],'old_role_index':i,'parent_periods':[data[v][root]['period'] for v in (s,t)],
                                  'child_periods':[data[v][k]['period'] for v in (s,t)],
                                  'parent_formulas':[data[v][root]['key'] for v in (s,t)],'child_formulas':[a['key'],b['key']]})
    need(len(proof)==z['scope']['same_interpreted_expression_at_birth'],'descriptive count differs from locked result')
    return {'scope':'descriptive_same_route_cases_not_H1','observed_common_equations':proof,'observed_shared_earlier_native_proof_edges':links}

if __name__=='__main__':print(json.dumps(audit(),indent=2),flush=True)
