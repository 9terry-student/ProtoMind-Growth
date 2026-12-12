"""Independent pre-future transport proof check and passive future native observations."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,need
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning,tools
from fkc063.ancestry import reviews
from fkc065.ground import Ledger
from fkc070.bank import closed_receipt,closed_values,dependency_tree
from .bank import signature,standard,X


def substitute(context,arg):
    if type(context) is int:return context
    if V.is_var(context):return arg
    return (substitute(context[0],arg),substitute(context[1],arg))


def lower_ground(t,a,values):
    if type(t) is int:return values[t]
    if V.is_var(t):return a
    return 'A',lower_ground(t[0],a,values),lower_ground(t[1],a,values)


def verify_priors(origin,previous,p,bank):
    boundary=p['boundary'];ld=Ledger({boundary:origin},[boundary]);cut=len(ld.rows); cp=ld.core
    need(bank['inherited_application_rows']==cut and bank['inherited_application_tape_sha256']==digest(ld.rows),
         'transport was not based on the exact earlier native tape')
    values=L.tool_terms(cp,ld.tools);cl=closed_values(origin);names=tools(cp,ld.tools)
    tag=lru_cache(maxsize=None)(lambda k:meaning(k,names))
    active={row_key(z) for h in ('active_red','active_bal') for z in cp['online_theory'][h]}
    receipts={(t,z['child'],z['lane'],z['source']) for t,r,_,_ in reviews(previous) for z in r['events']}
    given=set();by=Counter()
    for c in bank['prior_transports']:
        d,e,r=(V.T(c[k]) for k in ('D','E','R')); key=c['source_native_key'];a=c['orientation']; old=c['source_native_earlier_proof']
        pair=[standard(V.T(z)) for z in equation(key)]
        need(a in (0,1) and pair[a]==substitute(d,e) and pair[1-a]==r and all(V.tvars(x)=={0} for x in (d,e,r)),
             'the asserted congruence is not the actual old equation')
        sig=signature((d,e,r),values);u,v=c['arguments']; s=(sig,tuple(sorted((u,v))))
        need(sig==c['context_signature'] and key in active and u!=v and s not in given and old['period']<=boundary
             and (old['period'],old['key'],old['lane'],old['source']) in receipts and tag(old['key'])==tag(key)
             and L.opens(equation(key),values), 'the source proof or context is not exact earlier active native knowledge')
        nd,ne,nr=(L.norm(L.lower(x,values)) for x in (d,e,r))
        need(('F',0) not in (nd,ne) and ne!=nr,'the context adds no new expression')
        by[sig]+=1;given.add(s)
        rs=[dependency_tree(ld,r,x,cl,cut) for x in (u,v)]
        need([z[0] for z in rs]==c['earlier_distinct_R_result_eids'] and [z[1] for z in rs]==c['earlier_actual_R_receipts']
             and all(z[1][0]=='application' for z in rs) and [z[1][1][0] for z in rs]==c['earlier_actual_R_root_ordinals']
             and len(set(c['earlier_actual_R_root_ordinals']))==2 and cl(rs[0][0])!=cl(rs[1][0]),
             'the earlier actual outputs were not verified and distinct')
        opts=[[dependency_tree(ld,q,x,cl,cut) for q in e] for x in (u,v)]
        roots=[[x[0] for x in a] for a in opts]; e_values=[L.norm(lower_ground(e,cl(x),values)) for x in (u,v)]
        need(roots==c['missing_actual_E_root_pairs'] and roots[0]!=roots[1] and all(tuple(a) not in ld.pairs for a in roots)
             and [[x[1] for x in a] for a in opts]==c['old_actual_E_operand_receipts'] and e_values[0]!=e_values[1]
             and [digest(a) for a in e_values]==c['independent_E_normal_form_sha256'],
             'the new inequality has incorrect source evidence or already observed E-root results')
    need(len(given)==bank['scope']['certified_pre_future_transports'] and len(by)<=p['decomposition_cap']
         and all(n<=p['pairs_per_decomposition'] for n in by.values()),'unexpected number of pre-future certificates')
    return len(given)


def assess(p,previous,logs,snapshots,bank):
    origin=snapshots[p['boundary']];n=verify_priors(origin,previous,p,bank)
    ld=Ledger(snapshots,[p['boundary'],*p['blocks']]); cut=ld.cuts[p['boundary']];close=closed_values(ld.core)
    names=tools(ld.core,ld.tools);tag=lru_cache(maxsize=None)(lambda k:meaning(k,names))
    active={t:{tag(k) for k in cy['active_out_keys']} for t,_,_,cy in reviews(logs)}
    c=Counter(independently_certified_pre_future_transports=n); observed=[]
    for q in bank['prior_transports']:
        rows=[ld.pairs.get(tuple(k)) for k in q['missing_actual_E_root_pairs']]
        present=sum(x is not None for x in rows)
        if present<2:
            c['no_future_missing_roots_seen' if present==0 else 'only_one_future_missing_root_seen']+=1;continue
        need(len({x[0] for x in rows})==2 and all(x[0]>=cut for x in rows),'missing E roots were not separate genuine future receipts')
        if any(x[1] is None for x in rows):c['future_root_native_bound_or_failure']+=1;continue
        try:
            actual=[closed_receipt(ld,x[0],close) for x in rows];v=[close(x[1]) for x in rows]
        except (AssertionError,RecursionError):
            c['future_independent_closed_verification_unresolved']+=1;continue
        need(v[0]!=v[1] and [digest(a) for a in v]==q['independent_E_normal_form_sha256'],'new native roots contradict certified old distinction')
        tick=ld.review_of(max(x[0] for x in rows));c['verified_both_new_natural_E_roots']+=1
        observed.append({'certificate':q,'actual_native_roots':actual,'reveal_review':tick,
                         'earlier_source_law_still_active_at_reveal':tag(q['source_native_key']) in active[tick]})
    c['verified_both_new_natural_E_roots']+=0
    return {'scope':dict(c),'natural_reveals':observed,'verified_cache_prefix_cuts':dict(ld.cuts),'application_tape_sha256':digest(ld.rows)}
