"""Detached first-proof chronology and exact cross-lineage equation identity."""
from collections import Counter
from functools import lru_cache
import json

from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc047.verify import finite_key
from fkc056.counterfactual import row_key
from fkc063.ancestry import reviews
from fkc064.algebra import alias_map,expression,foundational,independent_has,match,occurs_variable
from fkc064.assay import verify_receipt
from fkc065.ground import Ledger

INVENTORY=('carried_in_keys','expansion_input_keys','active_out_keys','dormant_out_keys')


def direct_context(call):
    return {kpair(x) for k in ('red','bal') for x in call['context'][k]}


def independent_key(key,values):
    """Reparse and alpha-encode the applicative tree without its native local integers."""
    l,r=map(L.tree,L.parse_eq(key))
    def encode(x,y):
        env={}
        def rec(x):
            if type(x) is int:return 't',values[x]
            if x[0]=='V':
                i=x[1]
                if i not in env:env[i]=len(env)
                return 'v',env[i]
            return 'a',rec(x[0]),rec(x[1])
        return json.dumps([rec(x),rec(y)],separators=(',',':'))
    return min(encode(l,r),encode(r,l))


def universe(prior,logs,snapshots,p,keymaker=finite_key):
    dates=[p['boundary'],*p['blocks']]
    ld=Ledger(snapshots,dates);old=snapshots[p['boundary']]
    env=L.tool_terms(ld.core,ld.tools)
    alias=alias_map(env)
    tag=lru_cache(maxsize=None)(lambda k:keymaker(equation(k),env) if keymaker is finite_key else keymaker(k,env))
    t=lru_cache(maxsize=None)(lambda k:expression(k,alias))
    known=set();proved={};old_banks={};fresh={};active={}; counters={}
    def remember(keys):known.update(map(tag,keys))
    def event(e,period):
        return {'key':e['child'],'period':period,'lane':e['lane'],'source':e['source']}
    def mark(r):
        m=tag(r['key']);known.add(m);proved.setdefault(m,r)
    old_dates=[]
    for period,rel,call,cy in reviews(prior):
        old_dates.append(period)
        for r in rel['events']:mark(event(r,period))
        if call:
            remember(call['raw']);remember(direct_context(call))
        if cy:
            for k in INVENTORY:remember(cy.get(k,[]))
    need(old_dates==list(range(4,p['boundary']+1,4)),'noncontinuous earlier native source')
    for k in ('active_red','active_bal','dormant_red','dormant_bal'):
        remember(row_key(r) for r in old['online_theory'][k])
    total_prior_proofs=len(proved); ticks=[]
    for period,rel,call,cy in reviews(logs):
        need(call is not None and cy is not None,'missing exact proof context')
        ticks.append(period); cs=Counter();counters[str(period)]=cs
        old_banks[period]=dict(proved)
        for r in rel['events']:
            if r['lane']=='extract':
                v=event(r,period);cs['first_extractions']+=int(tag(v['key']) not in known);mark(v)
        exposed=direct_context(call);remember(exposed)
        eligible=set(cy['carried_in_keys'])&exposed
        active[period]={tag(k) for k in cy['active_out_keys']}
        old_proved=old_banks[period]
        for e in call['events']:
            k=e['key']; signature=tag(k); shape=t(k)
            if signature in known:
                cs['known_native_expansion_returns']+=1
                continue
            known.add(signature);cs['first_native_expansion_returns']+=1
            if not any(map(occurs_variable,shape)):
                cs['first_closed_expansion_returns']+=1
                continue
            if shape[0]==shape[1]:
                cs['aligned_reflexive_expansion_returns']+=1
                continue
            cs['first_nonreflexive_open_expansion_returns']+=1
            parents=[kpair(q) for q in e['evidence'].get('parent_laws',[])]
            roles=[{'position':i,'key':q,'signature':tag(q),'old_receipt':old_proved[tag(q)]}
                   for i,q in enumerate(parents) if q in eligible and tag(q) in old_proved]
            if not roles:
                cs['no_prior_actual_carried_proved_premise']+=1
                continue
            need(all(a['old_receipt']['period']<period for a in roles),'premise proof was not earlier')
            cs['first_open_with_prior_actual_proved_premise']+=1
            fresh[signature]={'key':k,'period':period,'lane':'expand','source':e['source'],'ordinal':e['ordinal'],
                              'ordered_parents':parents,'ordered_parent_signatures':[tag(q) for q in parents],
                              'old_actual_roles':roles}
        remember(call['raw'])
        for r in rel['events']:
            v=event(r,period);m=tag(v['key'])
            if r['lane']=='revision':cs['first_revision_forms']+=int(m not in known)
            mark(v)
        for k in ('active_out_keys','dormant_out_keys'):remember(cy[k])
    need(ticks==p['blocks'],'actual reviews differ from lock')
    for sig,r in fresh.items():
        r['active_trajectory']=[[period,sig in active[period]] for period in ticks if period>=r['period']]
    gross=Counter()
    for c in counters.values():gross.update(c)
    return {'candidate_rows':fresh,'review_census':counters,'scope':dict(gross),
            'hist_proof_forms':total_prior_proofs,'earlier_proofs':old_banks},env,alias,tag,t


def certify_local(prior,logs,snapshots,p,selected):
    data,env,alias,tag,t=universe(prior,logs,snapshots,p,independent_key)
    base=tuple(x['term'] for x in foundational(env,alias))
    checks={}
    prior_sets={}
    for sig,baseline in sorted(selected.items()):
        a=data['candidate_rows'].get(sig)
        need(a==baseline and sig==tag(a['key']),'independent identity or actual census disagreed')
        older=data['earlier_proofs'][a['period']]
        target=t(a['key']);basis=(*base,*(t(r['key']) for r in older.values()))
        covered=any(match(x,target) is not None for x in basis)
        need(covered==any(independent_has(x,target) for x in basis),'independent one-law exclusion disagreed')
        if covered:
            checks[sig]={'status':'OLD_DIRECT_ONE_LAW','earlier_explicit_and_foundational_schemas':len(basis)}
            continue
        try:
            proof=L.opens(equation(a['key']),env)
            anchors=[L.opens(equation(r['key']),env) and L.opens(equation(r['old_receipt']['key']),env)
                     for r in a['old_actual_roles']]
        except (AssertionError,RecursionError):
            checks[sig]={'status':'INDEPENDENT_NORMALIZATION_UNRESOLVED'}
            continue
        need(proof and all(anchors),'native proved equation failed independent mathematical equality')
        _,call,cy=verify_receipt(a,tag,prior,logs,snapshots[p['boundary']]); e,=(x for x in call['events'] if x['ordinal']==a['ordinal'])
        parents=[kpair(x) for x in e['evidence'].get('parent_laws',[])]
        use=direct_context(call)&set(cy['carried_in_keys'])
        need(parents==a['ordered_parents'] and all(parents[r['position']]==r['key'] and r['key'] in use
             and tag(r['old_receipt']['key'])==r['signature'] and r['old_receipt']['period']<a['period']
             for r in a['old_actual_roles']),'a distinct older premise was not actually carried in the cited native proof')
        checks[sig]={'status':'VERIFIED_NEW', 'earlier_explicit_and_foundational_schemas':len(basis)}
        prior_sets[a['period']]=set(older)
    return checks,prior_sets
