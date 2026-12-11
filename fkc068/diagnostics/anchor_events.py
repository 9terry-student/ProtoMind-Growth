"""Separate, post-lock partition of actual anchor-use events, never a model input."""
import gzip,json
from collections import Counter
from pathlib import Path
from fkc053.verify import kpair,need
from fkc054.run import checksum
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning,tools
from fkc063.ancestry import reviews
from fkc065.assay import prepared
from fkc065.ground import Ledger,unary
from fkc068.bank import verified_bank
from fkc068.run import plan_for
from fkc068.source import histories,operational


def audit(seed):
    p=plan_for('confirmatory'); dest=Path('../fkc068-confirm')/str(seed)
    start,_=operational(p,seed); o=start['final_checkpoint']; past=histories(p,seed)
    z=json.loads((Path('../fkc068-confirm-review')/f'{seed}.json').read_bytes())
    q,=z['lineages'];need(z['status']=='PASSED' and q['seed']==seed and q['verified_end']==p['periods'],'replay not certified')
    r=json.loads((Path('../fkc068-confirm-pack')/f'{seed}.json').read_bytes())
    snaps={p['boundary']:o}; new=[]
    for t in p['blocks']:
        a,b=(dest/f'shared-P{t:02d}.{k}.json.gz' for k in ('checkpoint','trace'))
        need(all(checksum(x)==r['members'][f'{seed}/{x.name}'] for x in (a,b)),'not the original sealed tapes')
        cp,trace=(json.loads(gzip.decompress(x.read_bytes())) for x in (a,b))
        snaps[t]=cp['final_checkpoint'];new.append(trace)
        need(cp['state_digest']==trace['state_digest'],'broken native pair')
    need(cp['state_digest']==q['end_state_digest'],'unbound independent final proof replay')
    ld=Ledger(snaps,[p['boundary'],*p['blocks']]);ks=tools(ld.core,ld.tools)
    tag=lambda x:meaning(x,ks)
    bank,_=verified_bank(p,seed,start); anchors={tag(x['law']['key']):x for x in bank['anchors']}
    known=set(); rows=[]; c=Counter(); verification=Counter()
    inventories=('carried_in_keys','expansion_input_keys','active_out_keys','dormant_out_keys')
    def remember(keys):known.update(map(tag,keys))
    def context(call):return {kpair(x) for u in ('red','bal') for x in call['context'][u]}
    for t,r,call,cy in reviews(past):
        remember(x['child'] for x in r['events'])
        if call:
            remember(call['raw']);remember(context(call))
        if cy:
            for k in inventories:remember(cy.get(k,[]))
    for lane in ('active_red','active_bal','dormant_red','dormant_bal'):
        remember(row_key(x) for x in o['online_theory'][lane])
    for t,r,call,cy in reviews(new):
        exposed=context(call);usable=exposed&set(cy['carried_in_keys']); remember(x['child'] for x in r['events'] if x['lane']=='extract');remember(exposed)
        active={tag(x) for x in cy['active_out_keys']}
        for a in call['events']:
            m=tag(a['key']);parents=[kpair(x) for x in a['evidence'].get('parent_laws',[])]
            roles=[{'position':i,'exact_key':k,'anchor_original_proof_review':anchors[tag(k)]['law']['period']} for i,k in enumerate(parents) if k in usable and tag(k) in anchors]
            if roles:
                status='previously_recorded_formula' if m in known else 'first_observed_not_active_at_birth' if m not in active else 'final_review_right_censored' if t==p['periods'] else 'first_observed_active_before_final'
                c[status]+=1
                rows.append({'review':t,'output':a['key'],'source':a['source'],'ordinal':a['ordinal'],'roles':roles,
                             'ordered_parents':parents,'primary_eligibility_partition':status,'active_at_review':m in active,
                             'independently_proved_eq':prepared(ld,{'key':a['key']},verification) is True,
                             'unary_distinct_root_shape':unary(a['key']) is not None})
            remember([a['key']])
        remember(call['raw']);remember(x['child'] for x in r['events']);
        for k in ('active_out_keys','dormant_out_keys'):remember(cy[k])
    count=sum(len(a['roles']) for a in rows)
    need(q['detached']['scope']['actual_ordered_original_anchor_incidences']==count,'detached classification changed locked incidence count')
    return {'seed':seed,'scope':'postlock_descriptive_illustration_only_not_H1','event_partition':dict(c),'roles':count,'events':rows}

if __name__=='__main__':print(json.dumps(audit(54139),indent=2),flush=True)
