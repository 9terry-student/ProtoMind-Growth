"""Check precommitted acquired-law forecasts against naturally seen exact native differences."""
from collections import Counter,defaultdict
from functools import lru_cache

from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,need
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning,tools
from fkc063.ancestry import reviews
from fkc065.ground import Ledger
from .bank import closed_receipt,closed_values,dependency_tree,unary_rules


def assess(p,previous,logs,snapshots,bank):
    origin=snapshots[p['boundary']];ld=Ledger(snapshots,[p['boundary'],*p['blocks']]); cut=ld.cuts[p['boundary']]
    need(bank['application_prefix_rows']==cut and bank['application_tape_sha256']==digest(ld.rows[:cut]),'unchanged prospective application tape required')
    old=Ledger({p['boundary']:origin},[p['boundary']]); c0=closed_values(origin);cf=closed_values(ld.core)
    vals=L.tool_terms(origin,old.tools); keys=tools(ld.core,ld.tools)
    tag=lru_cache(maxsize=None)(lambda k:meaning(k,keys))
    active={t:{tag(k) for k in cy['active_out_keys']} for t,_,_,cy in reviews(logs)}
    initial_keys={row_key(q) for z in ('active_red','active_bal') for q in origin['online_theory'][z]}
    originals={(t,q['child'],q['lane'],q['source'])
               for t,rel,_,_ in reviews(previous) for q in rel['events']}
    fcounts=Counter(a for _,a,b in old.rows if b is not None)
    p0=defaultdict(dict);pt=defaultdict(dict)
    for i,(f,a,b) in enumerate(ld.rows):
        if b is None:continue
        pt[f][a]=(b,i)
        if i<cut:p0[f][a]=(b,i)
    pairs=defaultdict(list)
    for z in bank['forecasts']:
        f,g=z['tool_pair_eids'];a=z['argument']; t=(f,g)
        need(f<g and {f,g}<=set(old.tools) and min(f,g)>=2 and z['argument_prior_actual_uses']==fcounts[a]>0,
             'forecast was made for an unregistered learned-tool pair or argument')
        pairs[t].append(z)
    counted=[];seen=[];c=Counter(sealed_forecasts=len(bank['forecasts']),sealed_forecast_tool_pairs=len(pairs))
    learned=set(origin['actions'])
    for (f,g),seq in sorted(pairs.items()):
        need({f,g}<=learned and len(seq)<=p['forecast_cap_per_pair'] and len({q['argument'] for q in seq})==len(seq)
             and seq==sorted(seq,key=lambda q:(-q['argument_prior_actual_uses'],q['argument'])),'changed exact prospective pairing, order or cap')
        before=sorted(p0[f].keys()&p0[g].keys());n0=len(before)
        need(n0>=p['old_same_min'] and all(p0[f][a][0]==p0[g][a][0] for a in before),'earlier observations already separated these tools')
        both=[]
        for a in pt[f].keys()&pt[g].keys():
            af,ag=pt[f][a],pt[g][a]
            if max(af[1],ag[1])<cut or af[0]==ag[0]:continue
            both.append((max(af[1],ag[1]),a,af,ag))
        first=None
        for when,a,af,ag in sorted(both):
            try:
                if cf(af[0])==cf(ag[0]):continue
                fs=[closed_receipt(ld,v[1],cf) for v in (af,ag)]
            except (AssertionError,RecursionError):
                c['possible_earliest_distinction_unresolved']+=1
                first={'status':'UNRESOLVED','argument':a,'first_joint_ordinal':when}
                break
            first={'status':'SEPARATED','argument':a,'first_joint_ordinal':when,'actual_root_rows':fs};break
        if first is not None:
            c['pairs_first_showing_a_new_distinction']+=int(first['status']=='SEPARATED')
        for z in seq:
            a=z['argument'];need((f,a) not in old.pairs and (g,a) not in old.pairs and n0==z['earlier_joint_success_count'],'prior root or count mismatch')
            prior_witnesses=[{'argument':u,'result_eid':p0[f][u][0],
                              'actual_prior_root_rows':[closed_receipt(ld,p0[v][u][1],c0) for v in (f,g)]}
                             for u in before[:p['old_same_min']]]
            need(prior_witnesses==z['earlier_equal_joint_examples'],'old identical outcomes changed')
            expected=z['anticipated_result_eids']; expected_values=tuple(c0(r) for r in expected)
            need(expected_values[0]!=expected_values[1],'forecast values not independently different')
            for function,result,law in zip((f,g),expected,z['source_proofs'],strict=True):
                k=law['formula_key'];r=law['native_earlier_proof']; t=r['period']
                witness=(r['key'],r['lane'],r['source'])
                need(law['tool_eid']==function and law['result_eid']==result and law['result_independent_digest']==digest(c0(result))
                     and k in initial_keys and tag(k)==tag(r['key']) and (t,*witness) in originals
                     and t<=p['boundary'] and L.opens(equation(k),vals),'missing original held proof of forecast value')
                need(any(v==function and dependency_tree(old,rhs,a,c0,cut)==(result,law['rhs_receipt_tree']) for v,rhs in unary_rules(k,old.tools)),
                     'independent immutable RHS receipt proof failed')
            roots=[ld.pairs.get((root,a)) for root in (f,g)]
            present=sum(z is not None for z in roots)
            if present<2:
                c['no_forecast_root_seen' if present==0 else 'only_one_forecast_root_seen']+=1;continue
            if any(x[1] is None for x in roots):
                c['forecast_root_native_unresolved']+=1;continue
            when=max(x[0] for x in roots);tick=ld.review_of(when)
            need(min(x[0] for x in roots)>=cut and len({x[0] for x in roots})==2 and tick>p['boundary'],
                 'actual paired forecast roots are not separate newly recorded executions')
            rows=[closed_receipt(ld,x[0],cf) for x in roots]; target=tuple(cf(x[1]) for x in roots)
            if target!=expected_values:
                c['paired_forecast_values_mismatched']+=1
                seen.append({'actual_root_rows':rows,'forecast':z,'status':'MISMATCH'});continue
            c['matched_two_natural_forecast_roots']+=1
            if first is None or first['status']!='SEPARATED' or first['first_joint_ordinal']!=when or first['argument']!=a:
                c['matching_forecast_but_not_certified_first_distinction']+=1;continue
            case={'forecast':z,'actual_reveal_review':tick,'actual_root_rows':rows,'actual_first_distinction':first,
                  'both_formula_sources_active_at_reveal':all(tag(r['formula_key']) in active[tick] for r in z['source_proofs']),
                  'both_exact_result_eids_matched':expected==[x[1] for x in roots]}
            c['certified_predicted_first_functional_distinctions']+=1;counted.append(case)
        if first is not None and first['status']=='SEPARATED' and all(z['argument']!=first['argument'] for z in seq):
            c['pairs_first_distinguished_at_an_unforecast_argument']+=1
            seen.append({'tool_pair_eids':[f,g],'actual_first_distinction':first,'status':'UNFORECAST_FIRST_INPUT'})
    c['certified_predicted_first_functional_distinctions']+=0
    return {'scope':dict(c),'certificates':counted,'reveal_diagnostics':seen,
            'verified_prefix_cuts':dict(ld.cuts),'application_tape_sha256':digest(ld.rows)}
